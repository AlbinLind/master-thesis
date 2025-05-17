import marimo

__generated_with = "0.12.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import gymnasium as gym
    from typing import Literal
    from stable_baselines3.common.env_util import make_vec_env
    from job_shop_lib.reinforcement_learning import (
        ResourceTaskGraphObservationDict,
        SingleJobShopGraphEnv,
        ResourceTaskGraphObservation,
        ObservationDict,
    )
    from job_shop_lib.graphs import build_resource_task_graph
    from job_shop_lib.dispatching.feature_observers import FeatureObserverType
    from job_shop_lib.benchmarking import load_benchmark_instance
    from job_shop_lib import Operation
    import numpy as np
    from typing import TypedDict
    from torch_geometric.data import HeteroData  # type: ignore[import-untyped]
    from torch_geometric.data.storage import (  # type: ignore[import-untyped]
        BaseStorage,
        NodeStorage,
        EdgeStorage,
    )
    import torch
    import torch.nn as nn
    from stable_baselines3.common.policies import BaseFeaturesExtractor
    from stable_baselines3 import PPO
    from sb3_contrib import MaskablePPO
    import torch_geometric.nn.models as torch_geometric_models
    import torch_geometric.nn as gnn
    from job_shop_lib.dispatching import Dispatcher
    import networkx as nx

    class JobShopData(HeteroData):
        def __inc__(self, key, value, *args, **kwargs):
            if key == "valid_pairs":
                assert isinstance(value, torch.Tensor)
                dim_size = value.size(1)
                increments = torch.zeros(
                    dim_size, dtype=torch.long, device=value.device
                )

                # Set increments for each column according to respective node
                # counts
                node_types = ["operation", "machine", "job"]
                for i, node_type in enumerate(node_types):
                    if self[node_type]:
                        increments[i] = self[node_type]["x"].size(0)

                return increments

            return super().__inc__(key, value, *args, **kwargs)

    torch.serialization.add_safe_globals(
        [
            JobShopData,
            HeteroData,
            BaseStorage,
            NodeStorage,
            EdgeStorage,
        ]
    )

    class NewObservationDict(TypedDict):
        available_operations: np.ndarray
        node_features_operation: np.ndarray
        node_features_machine: np.ndarray
        operation_to_operation_edge: np.ndarray
        operation_to_machine_edge: np.ndarray
        machine_to_operation_edge: np.ndarray
        machine_to_machine_edge: np.ndarray

    class ResourceGraphDataWrapper(gym.ObservationWrapper):
        def __init__(self, env: gym.Env) -> None:
            super().__init__(env)
            n_nodes = 10
            n_features = 10
            n_edges = 10
            self.max_ops = self.unwrapped.dispatcher.instance.num_operations
            self.max_machines = self.unwrapped.dispatcher.instance.num_machines
            self.num_jobs = self.unwrapped.dispatcher.instance.num_jobs
            self.ops_per_job = self.max_ops // self.num_jobs
            self.observation_space = gym.spaces.Dict(
                {
                    "node_features_operation": gym.spaces.Box(
                        low=0, high=1, shape=(self.max_ops, 8)
                    ),
                    "node_features_machine": gym.spaces.Box(
                        low=0, high=1, shape=(self.max_machines, 4)
                    ),
                    "available_operations": gym.spaces.Box(0, 1, shape=(self.max_ops,)),
                    "operation_to_operation_edge": gym.spaces.Box(
                        0,
                        self.max_ops,
                        shape=(
                            2,
                            self.ops_per_job * (self.ops_per_job - 1) * self.num_jobs,
                        ),
                        dtype=np.int64,
                    ),
                    "operation_to_machine_edge": gym.spaces.Box(
                        0,
                        self.max_ops,
                        shape=(2, self.max_machines * self.num_jobs),
                        dtype=np.int64,
                    ),
                    "machine_to_operation_edge": gym.spaces.Box(
                        0,
                        self.max_ops,
                        shape=(2, self.max_machines * self.num_jobs),
                        dtype=np.int64,
                    ),
                    "machine_to_machine_edge": gym.spaces.Box(
                        0,
                        self.max_ops,
                        shape=(2, self.max_machines * (self.max_machines - 1)),
                        dtype=np.int64,
                    ),
                }
            )

        def _get_available_ops(self) -> np.ndarray:
            available_ops: list[Operation] = (
                self.unwrapped.dispatcher.available_operations()
            )
            available_ops_idx = [op.operation_id for op in available_ops]
            available_ops = np.zeros(self.max_ops)
            available_ops[available_ops_idx] = 1
            return available_ops

        def _get_node_features(self, features: dict[str, np.ndarray]) -> np.ndarray:
            normalized_dict = {}
            for key, feature in features.items():
                normalized_dict[key] = feature.copy()
                max_values = np.max(normalized_dict[key], axis=0)
                max_values[max_values == 0] = 1
                normalized_dict[key] /= max_values
            return normalized_dict

        def observation(self, observation: ResourceTaskGraphObservationDict):
            new_node_features = self._get_node_features(
                observation["node_features_dict"]
            )
            edge_dict = observation["edge_index_dict"]
            new_obs = {
                "available_operations": self._get_available_ops(),
                "node_features_operation": new_node_features["operation"],
                "node_features_machine": new_node_features["machine"],
                "operation_to_operation_edge": edge_dict[
                    ("operation", "to", "operation")
                ],
                "operation_to_machine_edge": edge_dict[("operation", "to", "machine")],
                "machine_to_operation_edge": edge_dict[("machine", "to", "operation")],
                "machine_to_machine_edge": edge_dict[("machine", "to", "machine")],
            }
            shapes = []
            for key in new_obs.keys():
                shapes.append(f"{key}: {new_obs[key].shape}")

            return new_obs

        @property
        def unwrapped(self):
            return self.env.unwrapped

        @property
        def dispatcher(self) -> Dispatcher:
            return self.unwrapped.dispatcher

    class DisjunctiveGraphWrapper(gym.ObservationWrapper):
        def __init__(self, env: gym.Env) -> None:
            super().__init__(env)
            self.max_ops = self.unwrapped.dispatcher.instance.num_operations
            self.max_machines = self.unwrapped.dispatcher.instance.num_machines
            self.num_jobs = self.unwrapped.dispatcher.instance.num_jobs
            self.ops_per_job = self.max_ops // self.num_jobs
            self.num_edges = self.observation_space["edge_index"].shape[1]
            self.nodes = len(self.graph.nodes)
            self.observation_space = gym.spaces.Dict(
                {
                    "node_features_operation": gym.spaces.Box(
                        low=0, high=1, shape=(self.nodes, 4)
                    ),
                    "available_operations": gym.spaces.Box(0, 1, shape=(self.max_ops,)),
                    "operation_to_operation_edge": gym.spaces.Box(
                        0,
                        self.nodes,
                        shape=(2, self.num_edges),
                        dtype=np.int64,
                    ),
                }
            )

        def _get_available_ops(self) -> np.ndarray:
            available_ops: list[Operation] = (
                self.unwrapped.dispatcher.available_operations()
            )
            available_ops_idx = [op.operation_id for op in available_ops]
            available_ops = np.zeros(self.max_ops)
            available_ops[available_ops_idx] = 1
            return available_ops

        def _get_node_features(self, observation: dict[str, np.ndarray]) -> np.ndarray:
            new_features = np.zeros((self.nodes, 4))
            features = observation["operations"]
            max_values = np.max(features, axis=0)
            max_values[max_values == 0] = 1
            features /= max_values
            new_features[: features.shape[0], :] = features
            return new_features

        def observation(self, observation: ObservationDict):
            new_node_features = self._get_node_features(observation)
            edge_dict = observation["edge_index"]
            new_obs = {
                "available_operations": self._get_available_ops(),
                "node_features_operation": new_node_features,
                "operation_to_operation_edge": edge_dict,
            }
            return new_obs

        @property
        def unwrapped(self):
            return self.env.unwrapped

        @property
        def dispatcher(self) -> Dispatcher:
            return self.unwrapped.dispatcher

        @property
        def graph(self) -> nx.DiGraph:
            return self.unwrapped.job_shop_graph.graph

    class SingleMachineWrapper(gym.ActionWrapper):
        def __init__(self, env: gym.Env) -> None:
            super().__init__(env)
            self.num_jobs = self.unwrapped.dispatcher.instance.num_jobs
            self.action_space = gym.spaces.Discrete(self.num_jobs)

        @property
        def unwrapped(self):
            return self.env.unwrapped

        @property
        def dispatcher(self) -> Dispatcher:
            return self.unwrapped.dispatcher

        def action(self, action: int) -> tuple[int, int]:
            return (action, -1)

        def action_masks(self) -> np.ndarray:
            # Mask all jobs that are not available
            mask = np.zeros(self.num_jobs, dtype=bool)
            available_jobs = self.dispatcher.available_jobs()
            mask[available_jobs] = True
            return mask

    class CustomResourceTaskGraph(ResourceTaskGraphObservation):
        @property
        def unwrapped(self):
            return self.env.unwrapped.unwrapped

    def add_wrappers(env: gym.Env) -> gym.Env:
        # env = CustomResourceTaskGraph(env)
        # env = GraphDataWrapper(env)
        env = DisjunctiveGraphWrapper(env)
        env = SingleMachineWrapper(env)
        return env

    def get_env(num_jobs=6, num_machines=6, instance=None, n_envs: int = 8):
        if instance is None:
            raise ValueError("Instance must be provided.")
        DEFAULT_FEATURE_OBSERVERS_TYPES = [
            FeatureObserverType.DURATION,
            FeatureObserverType.EARLIEST_START_TIME,
            FeatureObserverType.IS_SCHEDULED,
            FeatureObserverType.POSITION_IN_JOB,
            FeatureObserverType.REMAINING_OPERATIONS,
        ]
        instance_graph = build_resource_task_graph(instance)
        vec_env = make_vec_env(
            SingleJobShopGraphEnv,
            n_envs=n_envs,
            env_kwargs=dict(
                job_shop_graph=instance_graph,
                feature_observer_configs=DEFAULT_FEATURE_OBSERVERS_TYPES,
                use_padding=True,
            ),
            wrapper_class=add_wrappers,
        )
        return vec_env

    class CustomGNN(BaseFeaturesExtractor):
        def __init__(
            self, observation_space: gym.spaces.Space, features_dim: int = 128
        ):
            super().__init__(observation_space, features_dim)
            self.gin = gnn.GIN()

        def convert_obs_to_graph(self, obs):
            job_shop_data = JobShopData()

            job_shop_data["operation"].x = obs["node_features_operation"]
            job_shop_data["machine"].x = obs["node_features_machine"]
            job_shop_data["valid_pairs"] = torch.where(obs["available_operations"] == 1)
            job_shop_data[("operation", "to", "operation")].edge_index = obs[
                "operation_to_operation_edge"
            ].to(torch.int64)
            job_shop_data[("operation", "to", "machine")].edge_index = obs[
                "operation_to_machine_edge"
            ].to(torch.int64)
            job_shop_data[("machine", "to", "operation")].edge_index = obs[
                "machine_to_operation_edge"
            ].to(torch.int64)
            job_shop_data[("machine", "to", "machine")].edge_index = obs[
                "machine_to_machine_edge"
            ].to(torch.int64)
            return job_shop_data

        def forward(self, obs: NewObservationDict):
            x = self.convert_obs_to_graph(obs)
            return self.gnn.forward(x)

    from torch_geometric.nn import MessagePassing, global_mean_pool
    from torch_geometric.utils import to_dense_batch
    from torch_geometric.data import Batch
    from torch_geometric.nn.norm import BatchNorm
    from torch_geometric.data import Data

    class GINLayer(MessagePassing):
        def __init__(self, input_dim, output_dim, eps=0.0):
            super().__init__(aggr="add")  # Aggregation method
            self.eps = nn.Parameter(torch.tensor(eps))
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.ReLU(),
                nn.Linear(output_dim, output_dim),
            )
            self.norm = BatchNorm(output_dim)

        def forward(self, x, edge_index):
            out = self.propagate(edge_index, x=x)
            out = self.mlp((1 + self.eps) * x + out)
            return self.norm(out)

        def message(self, x_j):
            return x_j

    class GINFeatureExtractor(BaseFeaturesExtractor):
        def __init__(self, observation_space, hidden_dim=64, num_layers=3):
            super().__init__(observation_space, features_dim=hidden_dim)
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers

            self.initial_proj = nn.Linear(4, hidden_dim)  # Raw features are 4D

            self.gin_layers = nn.ModuleList()
            for _ in range(num_layers):
                self.gin_layers.append(GINLayer(hidden_dim, hidden_dim))

        def forward(self, observations):
            node_features = observations["node_features_operation"]
            edge_index = observations["operation_to_operation_edge"].to(torch.int64)
            ignore_edge_index = edge_index == -1
            edge_index = edge_index[~ignore_edge_index.any(dim=(1, 2))]
            data_list = [
                Data(
                    x=node_features[batch],
                    edge_index=edge_index[batch],
                )
                for batch in range(node_features.shape[0])
            ]
            batch = Batch.from_data_list(data_list)

            x, edge_index, batch_index = batch.x, batch.edge_index, batch.batch
            x = self.initial_proj(x)

            for layer in self.gin_layers:
                x = layer(x, edge_index)

            graph_embeddings = global_mean_pool(
                x, batch_index
            )  # (num_graphs, hidden_dim)
            return graph_embeddings

    policy_kwargs = dict(
        features_extractor_class=GINFeatureExtractor,
        share_features_extractor=True,
        net_arch=[32, 32],
    )
    # env = get_env(instance=load_benchmark_instance("ft06"))
    # model = MaskablePPO(
    #    "MultiInputPolicy",
    #    env,
    #    verbose=1,
    #    policy_kwargs=policy_kwargs,
    #    gamma=1.0,
    #    learning_rate=2e-5,
    #    device="cpu",
    # )
    # model.learn(total_timesteps=1)
    return (
        BaseFeaturesExtractor,
        BaseStorage,
        Batch,
        BatchNorm,
        CustomGNN,
        CustomResourceTaskGraph,
        Data,
        DisjunctiveGraphWrapper,
        Dispatcher,
        EdgeStorage,
        FeatureObserverType,
        GINFeatureExtractor,
        GINLayer,
        HeteroData,
        JobShopData,
        Literal,
        MaskablePPO,
        MessagePassing,
        NewObservationDict,
        NodeStorage,
        ObservationDict,
        Operation,
        PPO,
        ResourceGraphDataWrapper,
        ResourceTaskGraphObservation,
        ResourceTaskGraphObservationDict,
        SingleJobShopGraphEnv,
        SingleMachineWrapper,
        TypedDict,
        add_wrappers,
        build_resource_task_graph,
        get_env,
        global_mean_pool,
        gnn,
        gym,
        load_benchmark_instance,
        make_vec_env,
        nn,
        np,
        nx,
        policy_kwargs,
        to_dense_batch,
        torch,
        torch_geometric_models,
    )


@app.cell
def _(Dispatcher, Operation, gym, load_benchmark_instance, np, plt):
    import bisect
    import datetime
    import random

    import pandas as pd
    import plotly.figure_factory as ff
    from pathlib import Path
    from job_shop_lib.visualization.gantt import GanttChartCreator

    class JssEnv(gym.Env):
        def __init__(self, instance_name: str):
            """
            This environment model the job shop scheduling problem as a single agent problem:

            -The actions correspond to a job allocation + one action for no allocation at this time step (NOPE action)

            -We keep a time with next possible time steps

            -Each time we allocate a job, the end of the job is added to the stack of time steps

            -If we don't have a legal action (i.e. we can't allocate a job),
            we automatically go to the next time step until we have a legal action

            -
            :param env_config: Ray dictionary of config parameter
            """
            # initial values for variables used for instance
            self.jobs = 0
            self.machines = 0
            self.instance_matrix = None
            self.jobs_length = None
            self.max_time_op = 0
            self.max_time_jobs = 0
            self.nb_legal_actions = 0
            self.nb_machine_legal = 0
            # initial values for variables used for solving (to reinitialize when reset() is called)
            self.solution = None
            self.last_solution = None
            self.last_time_step = float("inf")
            self.current_time_step = float("inf")
            self.next_time_step = list()
            self.next_jobs = list()
            self.legal_actions = None
            self.time_until_available_machine = None
            self.time_until_finish_current_op_jobs = None
            self.todo_time_step_job = None
            self.total_perform_op_time_jobs = None
            self.needed_machine_jobs = None
            self.total_idle_time_jobs = None
            self.idle_time_jobs_last_op = None
            self.state = None
            self.illegal_actions = None
            self.action_illegal_no_op = None
            self.machine_legal = None
            # initial values for variables used for representation
            self.start_timestamp = datetime.datetime.now().timestamp()
            self.sum_op = 0
            self.instance = load_benchmark_instance(instance_name)
            self.dispatcher = Dispatcher(instance=self.instance)
            self.jobs = self.instance.num_jobs
            self.machines = self.instance.num_machines
            self.instance_matrix = np.zeros((self.jobs, self.machines), dtype=(int, 2))
            self.jobs_length = np.zeros(self.jobs, dtype=int)
            self.sum_op = self.instance.total_duration
            self.jobs_length = self.instance.job_durations
            self.max_time_op = self.instance.max_duration
            for machine_list in self.instance.operations_by_machine:
                for op in machine_list:
                    op: Operation
                    self.instance_matrix[op.job_id][op.position_in_job] = (
                        op.machine_id,
                        op.duration,
                    )

            self.max_time_jobs = max(self.jobs_length)
            # check the parsed data are correct
            assert self.max_time_op > 0
            assert self.max_time_jobs > 0
            assert self.jobs > 0
            assert self.machines > 1, "We need at least 2 machines"
            assert self.instance_matrix is not None
            # allocate a job + one to wait
            self.action_space = gym.spaces.Discrete(self.jobs)
            """
            matrix with the following attributes for each job:
                -Legal job
                -Left over time on the current op
                -Current operation %
                -Total left over time
                -When next machine available
                -Time since IDLE: 0 if not available, time otherwise
                -Total IDLE time in the schedule
            """
            self.observation_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.jobs, 7), dtype=float
            )

        def _get_current_state_representation(self):
            self.state[:, 0] = self.legal_actions[:-1]
            return self.state

        def get_legal_actions(self):
            return self.legal_actions[: self.jobs]

        def reset(self, seed: int = None, options: dict = None):
            self.dispatcher = Dispatcher(instance=self.instance)
            self.current_time_step = 0
            self.next_time_step = list()
            self.next_jobs = list()
            self.nb_legal_actions = self.jobs
            self.nb_machine_legal = 0
            # represent all the legal actions
            self.legal_actions = np.ones(self.jobs + 1, dtype=bool)
            self.legal_actions[self.jobs] = False
            # used to represent the solution
            self.solution = np.full((self.jobs, self.machines), -1, dtype=int)
            self.time_until_available_machine = np.zeros(self.machines, dtype=int)
            self.time_until_finish_current_op_jobs = np.zeros(self.jobs, dtype=int)
            self.todo_time_step_job = np.zeros(self.jobs, dtype=int)
            self.total_perform_op_time_jobs = np.zeros(self.jobs, dtype=int)
            self.needed_machine_jobs = np.zeros(self.jobs, dtype=int)
            self.total_idle_time_jobs = np.zeros(self.jobs, dtype=int)
            self.idle_time_jobs_last_op = np.zeros(self.jobs, dtype=int)
            self.illegal_actions = np.zeros((self.machines, self.jobs), dtype=bool)
            self.action_illegal_no_op = np.zeros(self.jobs, dtype=bool)
            self.machine_legal = np.zeros(self.machines, dtype=bool)
            for job in range(self.jobs):
                needed_machine = self.instance_matrix[job][0][0]
                self.needed_machine_jobs[job] = needed_machine
                if not self.machine_legal[needed_machine]:
                    self.machine_legal[needed_machine] = True
                    self.nb_machine_legal += 1
            self.state = np.zeros((self.jobs, 7), dtype=float)
            return self._get_current_state_representation(), {}

        def _prioritization_non_final(self):
            if self.nb_machine_legal >= 1:
                for machine in range(self.machines):
                    if self.machine_legal[machine]:
                        final_job = list()
                        non_final_job = list()
                        min_non_final = float("inf")
                        for job in range(self.jobs):
                            if (
                                self.needed_machine_jobs[job] == machine
                                and self.legal_actions[job]
                            ):
                                if self.todo_time_step_job[job] == (self.machines - 1):
                                    final_job.append(job)
                                else:
                                    current_time_step_non_final = (
                                        self.todo_time_step_job[job]
                                    )
                                    time_needed_legal = self.instance_matrix[job][
                                        current_time_step_non_final
                                    ][1]
                                    machine_needed_nextstep = self.instance_matrix[job][
                                        current_time_step_non_final + 1
                                    ][0]
                                    if (
                                        self.time_until_available_machine[
                                            machine_needed_nextstep
                                        ]
                                        == 0
                                    ):
                                        min_non_final = min(
                                            min_non_final, time_needed_legal
                                        )
                                        non_final_job.append(job)
                        if len(non_final_job) > 0:
                            for job in final_job:
                                current_time_step_final = self.todo_time_step_job[job]
                                time_needed_legal = self.instance_matrix[job][
                                    current_time_step_final
                                ][1]
                                if time_needed_legal > min_non_final:
                                    self.legal_actions[job] = False
                                    self.nb_legal_actions -= 1

        def _check_no_op(self):
            self.legal_actions[self.jobs] = False
            if (
                len(self.next_time_step) > 0
                and self.nb_machine_legal <= 3
                and self.nb_legal_actions <= 4
            ):
                machine_next = set()
                next_time_step = self.next_time_step[0]
                max_horizon = self.current_time_step
                max_horizon_machine = [
                    self.current_time_step + self.max_time_op
                    for _ in range(self.machines)
                ]
                for job in range(self.jobs):
                    if self.legal_actions[job]:
                        time_step = self.todo_time_step_job[job]
                        machine_needed = self.instance_matrix[job][time_step][0]
                        time_needed = self.instance_matrix[job][time_step][1]
                        end_job = self.current_time_step + time_needed
                        if end_job < next_time_step:
                            return
                        max_horizon_machine[machine_needed] = min(
                            max_horizon_machine[machine_needed], end_job
                        )
                        max_horizon = max(
                            max_horizon, max_horizon_machine[machine_needed]
                        )
                for job in range(self.jobs):
                    if not self.legal_actions[job]:
                        if (
                            self.time_until_finish_current_op_jobs[job] > 0
                            and self.todo_time_step_job[job] + 1 < self.machines
                        ):
                            time_step = self.todo_time_step_job[job] + 1
                            time_needed = (
                                self.current_time_step
                                + self.time_until_finish_current_op_jobs[job]
                            )
                            while (
                                time_step < self.machines - 1
                                and max_horizon > time_needed
                            ):
                                machine_needed = self.instance_matrix[job][time_step][0]
                                if (
                                    max_horizon_machine[machine_needed] > time_needed
                                    and self.machine_legal[machine_needed]
                                ):
                                    machine_next.add(machine_needed)
                                    if len(machine_next) == self.nb_machine_legal:
                                        self.legal_actions[self.jobs] = True
                                        return
                                time_needed += self.instance_matrix[job][time_step][1]
                                time_step += 1
                        elif (
                            not self.action_illegal_no_op[job]
                            and self.todo_time_step_job[job] < self.machines
                        ):
                            time_step = self.todo_time_step_job[job]
                            machine_needed = self.instance_matrix[job][time_step][0]
                            time_needed = (
                                self.current_time_step
                                + self.time_until_available_machine[machine_needed]
                            )
                            while (
                                time_step < self.machines - 1
                                and max_horizon > time_needed
                            ):
                                machine_needed = self.instance_matrix[job][time_step][0]
                                if (
                                    max_horizon_machine[machine_needed] > time_needed
                                    and self.machine_legal[machine_needed]
                                ):
                                    machine_next.add(machine_needed)
                                    if len(machine_next) == self.nb_machine_legal:
                                        self.legal_actions[self.jobs] = True
                                        return
                                time_needed += self.instance_matrix[job][time_step][1]
                                time_step += 1

        def step(self, action: int):
            reward = 0.0
            next_op = self.dispatcher.next_operation(action)
            self.dispatcher.dispatch(next_op)
            current_time_step_job = self.todo_time_step_job[action]
            machine_needed = self.needed_machine_jobs[action]
            time_needed = self.instance_matrix[action][current_time_step_job][1]
            reward += time_needed
            self.time_until_available_machine[machine_needed] = time_needed
            self.time_until_finish_current_op_jobs[action] = time_needed
            self.state[action][1] = time_needed / self.max_time_op
            to_add_time_step = self.current_time_step + time_needed
            if to_add_time_step not in self.next_time_step:
                index = bisect.bisect_left(self.next_time_step, to_add_time_step)
                self.next_time_step.insert(index, to_add_time_step)
                self.next_jobs.insert(index, action)
            self.solution[action][current_time_step_job] = self.current_time_step
            for job in range(self.jobs):
                if (
                    self.needed_machine_jobs[job] == machine_needed
                    and self.legal_actions[job]
                ):
                    self.legal_actions[job] = False
                    self.nb_legal_actions -= 1
            self.nb_machine_legal -= 1
            self.machine_legal[machine_needed] = False
            for job in range(self.jobs):
                if self.illegal_actions[machine_needed][job]:
                    self.action_illegal_no_op[job] = False
                    self.illegal_actions[machine_needed][job] = False
            # if we can't allocate new job in the current timestep, we pass to the next one
            while self.nb_machine_legal == 0 and len(self.next_time_step) > 0:
                reward -= self.increase_time_step()
            self._prioritization_non_final()
            self._check_no_op()
            # we then need to scale the reward
            scaled_reward = self._reward_scaler(reward)
            return (
                self._get_current_state_representation(),
                scaled_reward,
                self._is_done(),
                False,
                {},
            )

        def _reward_scaler(self, reward):
            return reward / self.max_time_op

        def increase_time_step(self):
            """
            The heart of the logic his here, we need to increase every counter when we have a nope action called
            and return the time elapsed
            :return: time elapsed
            """
            hole_planning = 0
            next_time_step_to_pick = self.next_time_step.pop(0)
            self.next_jobs.pop(0)
            difference = next_time_step_to_pick - self.current_time_step
            self.current_time_step = next_time_step_to_pick
            for job in range(self.jobs):
                was_left_time = self.time_until_finish_current_op_jobs[job]
                if was_left_time > 0:
                    performed_op_job = min(difference, was_left_time)
                    self.time_until_finish_current_op_jobs[job] = max(
                        0, self.time_until_finish_current_op_jobs[job] - difference
                    )
                    self.state[job][1] = (
                        self.time_until_finish_current_op_jobs[job] / self.max_time_op
                    )
                    self.total_perform_op_time_jobs[job] += performed_op_job
                    self.state[job][3] = (
                        self.total_perform_op_time_jobs[job] / self.max_time_jobs
                    )
                    if self.time_until_finish_current_op_jobs[job] == 0:
                        self.total_idle_time_jobs[job] += difference - was_left_time
                        self.state[job][6] = (
                            self.total_idle_time_jobs[job] / self.sum_op
                        )
                        self.idle_time_jobs_last_op[job] = difference - was_left_time
                        self.state[job][5] = (
                            self.idle_time_jobs_last_op[job] / self.sum_op
                        )
                        self.todo_time_step_job[job] += 1
                        self.state[job][2] = (
                            self.todo_time_step_job[job] / self.machines
                        )
                        if self.todo_time_step_job[job] < self.machines:
                            self.needed_machine_jobs[job] = self.instance_matrix[job][
                                self.todo_time_step_job[job]
                            ][0]
                            self.state[job][4] = (
                                max(
                                    0,
                                    self.time_until_available_machine[
                                        self.needed_machine_jobs[job]
                                    ]
                                    - difference,
                                )
                                / self.max_time_op
                            )
                        else:
                            self.needed_machine_jobs[job] = -1
                            # this allow to have 1 is job is over (not 0 because, 0 strongly indicate that the job is a
                            # good candidate)
                            self.state[job][4] = 1.0
                            if self.legal_actions[job]:
                                self.legal_actions[job] = False
                                self.nb_legal_actions -= 1
                elif self.todo_time_step_job[job] < self.machines:
                    self.total_idle_time_jobs[job] += difference
                    self.idle_time_jobs_last_op[job] += difference
                    self.state[job][5] = self.idle_time_jobs_last_op[job] / self.sum_op
                    self.state[job][6] = self.total_idle_time_jobs[job] / self.sum_op
            for machine in range(self.machines):
                if self.time_until_available_machine[machine] < difference:
                    empty = difference - self.time_until_available_machine[machine]
                    hole_planning += empty
                self.time_until_available_machine[machine] = max(
                    0, self.time_until_available_machine[machine] - difference
                )
                if self.time_until_available_machine[machine] == 0:
                    for job in range(self.jobs):
                        if (
                            self.needed_machine_jobs[job] == machine
                            and not self.legal_actions[job]
                            and not self.illegal_actions[machine][job]
                        ):
                            self.legal_actions[job] = True
                            self.nb_legal_actions += 1
                            if not self.machine_legal[machine]:
                                self.machine_legal[machine] = True
                                self.nb_machine_legal += 1
            return hole_planning

        def _is_done(self):
            if self.nb_legal_actions == 0:
                self.last_time_step = self.current_time_step
                self.last_solution = self.solution

                return True
            return False

        def render(self, render_mode: str | None = None) -> plt.Figure | None:
            """Renders the environment.

            The rendering mode is set by the `render_mode` attribute:

            - human: Renders the current Gannt chart.
            - save_video: Saves a video of the Gantt chart. Used only if the
                schedule is completed.
            - save_gif: Saves a GIF of the Gantt chart. Used only if the schedule
                is completed.
            """
            self.gantt_chart_creator = GanttChartCreator(self.dispatcher)
            if render_mode is None:
                render_mode = self.render_mode
            if render_mode == "human":
                self.gantt_chart_creator.plot_gantt_chart()
                plt.show(block=False)
            elif render_mode == "save_video":
                self.gantt_chart_creator.create_video()
            elif render_mode == "save_gif":
                self.gantt_chart_creator.create_gif()
            elif render_mode == "figure":
                return self.gantt_chart_creator.plot_gantt_chart()

        def action_masks(self):
            return self.get_legal_actions()

    gym.register("tassel/jssenv-v0", entry_point=JssEnv)
    return GanttChartCreator, JssEnv, Path, bisect, datetime, ff, pd, random


@app.cell
def _(MaskablePPO, make_vec_env):
    _policy_kwargs = dict(net_arch=[319, 319])
    new_model = MaskablePPO(
        "MlpPolicy",
        make_vec_env(
            "tassel/jssenv-v0", env_kwargs=dict(instance_name="ft06"), n_envs=8
        ),
        verbose=1,
        policy_kwargs=_policy_kwargs,
        gamma=1.0,
        learning_rate=2e-5,
        n_epochs=12,
        clip_range=0.541,
        clip_range_vf=0.541,
    )
    new_model.learn(total_timesteps=100_000)
    return (new_model,)


@app.cell
def _(Operation, ScheduledOperation, np):
    from job_shop_lib import Schedule

    def get_free_slack(
        schedule: Schedule, divide_with_duration: bool = False
    ) -> list[float]:
        """Returns the total float time (or slack time) of each operation in the schedule."""
        slack_times = [0.0 for _ in range(schedule.num_scheduled_operations)]
        for machine_seq in schedule.schedule:
            for idx, op in enumerate(machine_seq):
                op: ScheduledOperation
                min_slack = np.inf
                job_ops = schedule.instance.jobs[op.job_id]
                if op.position_in_job < len(job_ops) - 1:
                    next_op = job_ops[op.position_in_job + 1]
                    next_scheduled_op = next(
                        filter(
                            lambda x: x.operation.job_id == op.job_id,
                            schedule.schedule[next_op.machine_id],
                        )
                    )
                    min_slack = next_scheduled_op.start_time - op.end_time
                if idx < len(machine_seq) - 1:
                    next_op = machine_seq[idx + 1]
                    slack_time = next_op.start_time - op.end_time
                    min_slack = min(slack_time, min_slack)
                if min_slack == np.inf:
                    min_slack = schedule.makespan() - op.end_time
                if divide_with_duration:
                    min_slack /= op.operation.duration
                slack_times[op.operation.operation_id] = min_slack

        return slack_times

    def average_free_slack(schedule: Schedule) -> float:
        slack_times = get_free_slack(schedule)
        return np.mean(slack_times)

    def average_ratio(schedule: Schedule) -> float:
        slack_times = get_free_slack(schedule, divide_with_duration=True)
        return np.mean(slack_times)

    def get_average_float_index(schedule: Schedule) -> float:
        slack_times = get_free_slack(schedule)
        float_index = []
        makespan = schedule.makespan()
        for job_list in schedule.instance.jobs:
            for op in job_list:
                op: Operation
                fi = (
                    0.5 * (1 - op.duration / makespan)
                    + 0.5 * slack_times[op.operation_id] / op.duration
                )
                float_index.append(fi)
        return np.mean(float_index)

    return (
        Schedule,
        average_free_slack,
        average_ratio,
        get_average_float_index,
        get_free_slack,
    )


@app.cell
def _(get_average_float_index, schedule):
    get_average_float_index(schedule)
    return


@app.cell
def _(nx):
    from job_shop_lib.graphs import NodeType

    def compute_total_float(G: nx.DiGraph) -> float:
        # Step 1: Forward pass - earliest start time
        earliest_start = {}
        for node in nx.topological_sort(G):
            if G.nodes[node]["node"].node_type == "source":
                earliest_start[node] = 0
            else:
                preds = list(
                    filter(
                        lambda x: G.nodes[x]["node"].node_type
                        not in {NodeType.SINK, NodeType.SOURCE},
                        G.predecessors(node),
                    )
                )
                if preds:
                    max_pred_end = max(
                        earliest_start[p] + G.nodes[p]["node"].operation.duration
                        for p in preds
                    )
                else:
                    max_pred_end = 0
                earliest_start[node] = max_pred_end

        # Step 2: Backward pass - latest start time
        latest_start = {}
        reversed_nodes = list(nx.topological_sort(G))[::-1]
        for node in reversed_nodes:
            if G.nodes[node]["node"].node_type in [NodeType.SINK, NodeType.SOURCE]:
                latest_start[node] = earliest_start[node]
            else:
                succs = list(
                    filter(
                        lambda x: G.nodes[x]["node"].node_type
                        not in {NodeType.SINK, NodeType.SOURCE},
                        G.successors(node),
                    )
                )
                if succs:
                    min_succ_start = min(
                        latest_start[s] - G.nodes[node]["node"].operation.duration
                        for s in succs
                    )
                else:
                    # If no successors, treat as sink (e.g., disconnected sink)
                    min_succ_start = earliest_start[node]
                latest_start[node] = min_succ_start

        # Step 3: Compute total float (excluding source/sink nodes)
        total_float = 0
        for node in G.nodes:
            node_data = G.nodes[node]["node"]
            if node_data.node_type not in {NodeType.SOURCE, NodeType.SINK}:
                est = earliest_start[node]
                lst = latest_start[node]
                total_float += lst - est

        return total_float

    return NodeType, compute_total_float


@app.cell
def _(
    average_free_slack,
    average_ratio,
    compute_total_float,
    get_average_float_index,
    gym,
    new_model,
    nx,
):
    from job_shop_lib.graphs import build_solved_disjunctive_graph
    from job_shop_lib.visualization.graphs import plot_disjunctive_graph

    _env = gym.make("tassel/jssenv-v0", instance_name="ft06")
    obs, _ = _env.reset()
    done = False
    while not done:
        action, _ = new_model.predict(
            obs, deterministic=True, action_masks=_env.unwrapped.action_masks()
        )
        obs, reward, done, _, _ = _env.step(action)
    _env.unwrapped.render(render_mode="human")
    dispatcher = _env.unwrapped.dispatcher
    schedule = dispatcher.schedule
    solved_disjunctive = build_solved_disjunctive_graph(schedule).graph
    longest_path = nx.dag_longest_path(solved_disjunctive, weight="duration")[1:-1]
    (
        compute_total_float(solved_disjunctive),
        average_free_slack(schedule),
        average_ratio(schedule),
        get_average_float_index(schedule),
    )
    return (
        action,
        build_solved_disjunctive_graph,
        dispatcher,
        done,
        longest_path,
        obs,
        plot_disjunctive_graph,
        reward,
        schedule,
        solved_disjunctive,
    )


@app.cell(hide_code=True)
def _():
    import matplotlib.pyplot as plt
    from collections import defaultdict
    from job_shop_lib.dispatching import (
        create_composite_operation_filter,
        ReadyOperationsFilterType,
    )
    from typing import Callable
    from job_shop_lib.dispatching.feature_observers import (
        FeatureType,
        FeatureObserver,
        FeatureObserverConfig,
        CompositeFeatureObserver,
    )
    from job_shop_lib.dispatching import DispatcherObserverConfig, DispatcherObserver
    from job_shop_lib import ScheduledOperation

    return (
        Callable,
        CompositeFeatureObserver,
        DispatcherObserver,
        DispatcherObserverConfig,
        FeatureObserver,
        FeatureObserverConfig,
        FeatureType,
        ReadyOperationsFilterType,
        ScheduledOperation,
        create_composite_operation_filter,
        defaultdict,
        plt,
    )


@app.cell(hide_code=True)
def _(FeatureObserver, FeatureType, ScheduledOperation, np):
    class IdleTimeObserver(FeatureObserver):
        def initialize_features(self):
            mapping = {FeatureType.JOBS: self._initialize_job_idle_time}
            for feature_type in self.features:
                mapping[feature_type]()

        def update(self, scheduled_operation: ScheduledOperation):
            mapping = {FeatureType.JOBS: self._update_job_idle_time}
            for feature_type in self.features:
                mapping[feature_type](scheduled_operation)

        def _initialize_job_idle_time(self):
            idle_times = np.zeros((self.dispatcher.instance.num_jobs, 1))
            self.features[FeatureType.JOBS] = idle_times
            self.last_job_finish_time = {
                i: 0.0 for i in range(self.dispatcher.instance.num_jobs)
            }

        def _update_job_idle_time(self, scheduled_operation: ScheduledOperation):
            job_id = scheduled_operation.operation.job_id
            operation_id = scheduled_operation.operation.operation_id
            self.features[FeatureType.JOBS][job_id, 0] += (
                scheduled_operation.start_time - self.last_job_finish_time[job_id]
            )
            self.last_job_finish_time[job_id] = scheduled_operation.end_time

    class FinishTimeObserver(FeatureObserver):
        def initialize_features(self):
            mapping = {FeatureType.JOBS: self._initialize_job_finish_time}
            for feature_type in self.features:
                mapping[feature_type]()

        def update(self, scheduled_operation: ScheduledOperation):
            mapping = {FeatureType.JOBS: self._update_job_finish_time}
            for feature_type in self.features:
                mapping[feature_type](scheduled_operation)

        def _initialize_job_finish_time(self):
            idle_times = np.zeros((self.dispatcher.instance.num_jobs, 1))
            self.features[FeatureType.JOBS] = idle_times

        def _update_job_finish_time(self, scheduled_operation: ScheduledOperation):
            job_id = scheduled_operation.operation.job_id
            self.features[FeatureType.JOBS][job_id, 0] = scheduled_operation.end_time

    return FinishTimeObserver, IdleTimeObserver


@app.cell(disabled=True, hide_code=True)
def _(
    Callable,
    CompositeFeatureObserver,
    Dispatcher,
    DispatcherObserverConfig,
    FeatureObserverType,
    FeatureType,
    FinishTimeObserver,
    GanttChartCreator,
    IdleTimeObserver,
    Operation,
    ReadyOperationsFilterType,
    create_composite_operation_filter,
    defaultdict,
    gym,
    load_benchmark_instance,
    np,
    plt,
):
    class ModernJssEnv(gym.Env):
        def __init__(self, instance_name: str):
            """
            This environment model the job shop scheduling problem as a single agent problem:

            -The actions correspond to a job allocation + one action for no allocation at this time step (NOPE action)

            -We keep a time with next possible time steps

            -Each time we allocate a job, the end of the job is added to the stack of time steps

            -If we don't have a legal action (i.e. we can't allocate a job),
            we automatically go to the next time step until we have a legal action

            -
            :param env_config: Ray dictionary of config parameter
            """
            self.instance = load_benchmark_instance(instance_name)
            self.dispatcher = Dispatcher(
                instance=self.instance,
                ready_operations_filter=self.get_ready_operations(),
            )
            self.composite_observer = self._get_composite_observer()
            self.jobs = self.instance.num_jobs
            self.machines = self.instance.num_machines
            self.sum_op = self.instance.total_duration
            self.jobs_length = self.instance.job_durations
            self.max_time_op = self.instance.max_duration
            self.max_time_jobs = max(self.jobs_length)
            self.action_space = gym.spaces.Discrete(self.jobs)
            """
            matrix with the following attributes for each job:
                -Legal job
                -Left over time on the current op
                -Current operation %
                -Total left over time
                -When next machine available
                -Time since IDLE: 0 if not available, time otherwise
                -Total IDLE time in the schedule
            """
            self.observation_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.jobs, 7), dtype=float
            )

        def _get_current_state_representation(self):
            # Boolean indicating if the action is legal
            self.state[:, 0] = self.get_legal_actions()
            return self.state

        def get_legal_actions(self):
            legal_actions = np.zeros(self.jobs, dtype=bool)
            available_actions = self.dispatcher.available_operations()
            for op in available_actions:
                legal_actions[op.job_id] = True
            return legal_actions

        def reset(self, seed: int = None, options: dict = None):
            self.dispatcher = Dispatcher(
                instance=self.instance,
                ready_operations_filter=self.get_ready_operations(),
            )
            self.state = np.zeros((self.jobs, 7), dtype=float)
            return self._get_current_state_representation(), {}

        @staticmethod
        def filter_operations(
            dispatcher: Dispatcher, operations: list[Operation]
        ) -> list[Operation]:
            ops_per_machine = defaultdict(list)
            new_ops = list()
            for op in operations:
                ops_per_machine[op.machine_id].append(op)
                if op.position_in_job != dispatcher.instance.num_machines - 1:
                    new_ops.append(op)

            add_all = len(new_ops) == 0
            for op in operations:
                if add_all:
                    new_ops.append(op)
                    continue
                ops_on_same_machine = ops_per_machine[op.machine_id]
                if len(ops_on_same_machine) == 1:
                    new_ops.append(op)
                    continue
                if (
                    len(ops_on_same_machine) > 1
                    and op.position_in_job == dispatcher.instance.num_machines - 1
                ):
                    add = True
                    for op2 in ops_on_same_machine:
                        if op2.position_in_job < op.position_in_job:
                            add = False
                    if add:
                        new_ops.append(op)
            return new_ops

        def get_ready_operations(
            self,
        ) -> Callable[[Dispatcher, list[Operation]], list[Operation]]:
            ready_filter = create_composite_operation_filter(
                [
                    ReadyOperationsFilterType.DOMINATED_OPERATIONS,
                    ReadyOperationsFilterType.NON_IDLE_MACHINES,
                    ReadyOperationsFilterType.NON_IMMEDIATE_MACHINES,
                    ReadyOperationsFilterType.NON_IMMEDIATE_OPERATIONS,
                    self.filter_operations,
                ]
            )
            return ready_filter

        def get_percentage_completed(self, op: Operation) -> float:
            num_ops = len(self.instance.jobs[op.job_id])
            current_op = op.position_in_job
            return (current_op + 1) / num_ops

        def get_time_left(self, op: Operation) -> float:
            return (
                sum(self.instance.durations_matrix[op.job_id][op.position_in_job :])
                / self.max_time_jobs
            )

        def get_machine_next_available(self, op: Operation) -> float:
            if op.position_in_job == self.instance.num_machines - 1:
                return 1.0
            else:
                next_machine = self.instance.jobs[op.job_id][
                    op.position_in_job + 1
                ].machine_id
                machine_available = self.dispatcher.machine_next_available_time[
                    next_machine
                ]
                return machine_available / self.max_time_op

        def update_state(self, choosen_op: Operation, time_shift: float):
            # Update existing data
            self.state[:, 1] -= time_shift / self.max_time_op
            self.state[:, 3] -= time_shift / self.max_time_jobs
            self.state[:, 4] -= time_shift / self.max_time_op
            self.state[:, 5] += time_shift / self.sum_op
            self.state[:, 6] += time_shift / self.sum_op

            # Update with new data
            self.state[choosen_op.job_id][1] = choosen_op.duration / self.max_time_op
            self.state[choosen_op.job_id][2] = self.get_percentage_completed(choosen_op)
            self.state[choosen_op.job_id][3] = self.get_time_left(choosen_op)
            self.state[choosen_op.job_id][4] = self.get_machine_next_available(
                choosen_op
            )
            self.state[choosen_op.job_id][6] += self.state[choosen_op.job_id][5]
            self.state[choosen_op.job_id][5] = 0.0

        def step(self, action: int):
            reward = 0.0
            last_time = self.dispatcher.current_time()
            next_op = self.dispatcher.next_operation(action)
            new_time = self.dispatcher.current_time()
            self.dispatcher.dispatch(next_op)
            time_needed = next_op.duration
            time_shift = new_time - last_time
            self.update_state(next_op, time_shift)
            reward += time_needed
            reward -= time_shift
            # we then need to scale the reward
            scaled_reward = self._reward_scaler(reward)
            return (
                self._get_current_state_representation(),
                scaled_reward,
                self._is_done(),
                False,
                {},
            )

        def _reward_scaler(self, reward):
            return reward / self.max_time_op

        def _is_done(self):
            if self.dispatcher.schedule.is_complete():
                return True
            return False

        def render(self, render_mode: str | None = None) -> plt.Figure | None:
            """Renders the environment.

            The rendering mode is set by the `render_mode` attribute:

            - human: Renders the current Gannt chart.
            - save_video: Saves a video of the Gantt chart. Used only if the
                schedule is completed.
            - save_gif: Saves a GIF of the Gantt chart. Used only if the schedule
                is completed.
            """
            self.gantt_chart_creator = GanttChartCreator(self.dispatcher)
            if render_mode is None:
                render_mode = self.render_mode
            if render_mode == "human":
                self.gantt_chart_creator.plot_gantt_chart()
                plt.show(block=False)
            elif render_mode == "save_video":
                self.gantt_chart_creator.create_video()
            elif render_mode == "save_gif":
                self.gantt_chart_creator.create_gif()
            elif render_mode == "figure":
                return self.gantt_chart_creator.plot_gantt_chart()

        def action_masks(self):
            return self.get_legal_actions()

        def _get_composite_observer(self) -> CompositeFeatureObserver:
            feature_observer_config = [
                DispatcherObserverConfig(
                    FeatureObserverType.IS_COMPLETED,
                    kwargs=dict(feature_types=[FeatureType.JOBS]),
                ),
                DispatcherObserverConfig(
                    FeatureObserverType.DURATION,
                    kwargs=dict(
                        feature_types=[FeatureType.OPERATIONS, FeatureType.JOBS]
                    ),
                ),
                DispatcherObserverConfig(
                    FeatureObserverType.REMAINING_OPERATIONS,
                    kwargs=dict(feature_types=[FeatureType.JOBS]),
                ),
                DispatcherObserverConfig(
                    FeatureObserverType.EARLIEST_START_TIME,
                    kwargs=dict(feature_types=[FeatureType.MACHINES]),
                ),
                DispatcherObserverConfig(
                    IdleTimeObserver, kwargs=dict(feature_types=[FeatureType.JOBS])
                ),
                DispatcherObserverConfig(
                    FinishTimeObserver, kwargs=dict(feature_types=[FeatureType.JOBS])
                ),
            ]

            return CompositeFeatureObserver.from_feature_observer_configs(
                dispatcher=self.dispatcher,
                feature_observer_configs=feature_observer_config,
            )

    gym.register("master/jssp-v0", entry_point=ModernJssEnv)
    return (ModernJssEnv,)


@app.cell(disabled=True, hide_code=True)
def working(
    Callable,
    Dispatcher,
    GanttChartCreator,
    Operation,
    ReadyOperationsFilterType,
    bisect,
    create_composite_operation_filter,
    datetime,
    defaultdict,
    gym,
    load_benchmark_instance,
    np,
    plt,
):
    class ModernJssEnv(gym.Env):
        def __init__(self, instance_name: str):
            """
            This environment model the job shop scheduling problem as a single agent problem:

            -The actions correspond to a job allocation + one action for no allocation at this time step (NOPE action)

            -We keep a time with next possible time steps

            -Each time we allocate a job, the end of the job is added to the stack of time steps

            -If we don't have a legal action (i.e. we can't allocate a job),
            we automatically go to the next time step until we have a legal action

            -
            :param env_config: Ray dictionary of config parameter
            """
            # initial values for variables used for instance
            self.jobs = 0
            self.machines = 0
            self.instance_matrix = None
            self.jobs_length = None
            self.max_time_op = 0
            self.max_time_jobs = 0
            self.nb_machine_legal = 0
            # initial values for variables used for solving (to reinitialize when reset() is called)
            self.last_time_step = float("inf")
            self.current_time_step = float("inf")
            self.next_time_step = list()
            self.next_jobs = list()
            self.legal_actions = None
            self.time_until_available_machine = None
            self.time_until_finish_current_op_jobs = None
            self.todo_time_step_job = None
            self.total_perform_op_time_jobs = None
            self.needed_machine_jobs = None
            self.total_idle_time_jobs = None
            self.idle_time_jobs_last_op = None
            self.state = None
            self.illegal_actions = None
            self.action_illegal_no_op = None
            self.machine_legal = None
            # initial values for variables used for representation
            self.start_timestamp = datetime.datetime.now().timestamp()
            self.sum_op = 0
            self.instance = load_benchmark_instance(instance_name)
            self.dispatcher = Dispatcher(
                instance=self.instance,
                ready_operations_filter=self.get_ready_operations(),
            )
            self.jobs = self.instance.num_jobs
            self.machines = self.instance.num_machines
            self.instance_matrix = np.zeros((self.jobs, self.machines), dtype=(int, 2))
            self.jobs_length = np.zeros(self.jobs, dtype=int)
            self.sum_op = self.instance.total_duration
            self.jobs_length = self.instance.job_durations
            self.max_time_op = self.instance.max_duration
            for machine_list in self.instance.operations_by_machine:
                for op in machine_list:
                    op: Operation
                    self.instance_matrix[op.job_id][op.position_in_job] = (
                        op.machine_id,
                        op.duration,
                    )

            self.max_time_jobs = max(self.jobs_length)
            # check the parsed data are correct
            assert self.max_time_op > 0
            assert self.max_time_jobs > 0
            assert self.jobs > 0
            assert self.machines > 1, "We need at least 2 machines"
            assert self.instance_matrix is not None
            # allocate a job + one to wait
            self.action_space = gym.spaces.Discrete(self.jobs)
            """
            matrix with the following attributes for each job:
                -Legal job
                -Left over time on the current op
                -Current operation %
                -Total left over time
                -When next machine available
                -Time since IDLE: 0 if not available, time otherwise
                -Total IDLE time in the schedule
            """
            self.observation_space = gym.spaces.Box(
                low=0.0, high=1.0, shape=(self.jobs, 7), dtype=float
            )

        def _get_current_state_representation(self):
            # Boolean indicating if the action is legal
            self.state[:, 0] = self.legal_actions
            return self.state

        def get_legal_actions(self):
            legal_actions = np.zeros(self.jobs, dtype=bool)
            available_actions = self.dispatcher.available_operations()
            for op in available_actions:
                legal_actions[op.job_id] = True
            return legal_actions

        def reset(self, seed: int = None, options: dict = None):
            self.dispatcher = Dispatcher(
                instance=self.instance,
                ready_operations_filter=self.get_ready_operations(),
            )
            self.current_time_step = 0
            self.next_time_step = list()
            self.next_jobs = list()
            self.nb_machine_legal = 0
            # represent all the legal actions
            self.legal_actions = np.ones(self.jobs, dtype=bool)
            self.time_until_available_machine = np.zeros(self.machines, dtype=int)
            self.time_until_finish_current_op_jobs = np.zeros(self.jobs, dtype=int)
            self.todo_time_step_job = np.zeros(self.jobs, dtype=int)
            self.total_perform_op_time_jobs = np.zeros(self.jobs, dtype=int)
            self.needed_machine_jobs = np.zeros(self.jobs, dtype=int)
            self.total_idle_time_jobs = np.zeros(self.jobs, dtype=int)
            self.idle_time_jobs_last_op = np.zeros(self.jobs, dtype=int)
            self.illegal_actions = np.zeros((self.machines, self.jobs), dtype=bool)
            self.action_illegal_no_op = np.zeros(self.jobs, dtype=bool)
            self.machine_legal = np.zeros(self.machines, dtype=bool)
            for job in range(self.jobs):
                needed_machine = self.instance_matrix[job][0][0]
                self.needed_machine_jobs[job] = needed_machine
                if not self.machine_legal[needed_machine]:
                    self.machine_legal[needed_machine] = True
                    self.nb_machine_legal += 1
            self.state = np.zeros((self.jobs, 7), dtype=float)
            return self._get_current_state_representation(), {}

        @staticmethod
        def filter_operations(
            dispatcher: Dispatcher, operations: list[Operation]
        ) -> list[Operation]:
            ops_per_machine = defaultdict(list)
            new_ops = list()
            for op in operations:
                ops_per_machine[op.machine_id].append(op)
                if op.position_in_job != dispatcher.instance.num_machines - 1:
                    new_ops.append(op)

            add_all = len(new_ops) == 0
            for op in operations:
                if add_all:
                    new_ops.append(op)
                    continue
                ops_on_same_machine = ops_per_machine[op.machine_id]
                if len(ops_on_same_machine) == 1:
                    new_ops.append(op)
                    continue
                if (
                    len(ops_on_same_machine) > 1
                    and op.position_in_job == dispatcher.instance.num_machines - 1
                ):
                    add = True
                    for op2 in ops_on_same_machine:
                        if op2.position_in_job < op.position_in_job:
                            add = False
                    if add:
                        new_ops.append(op)
            return new_ops

        def get_ready_operations(
            self,
        ) -> Callable[[Dispatcher, list[Operation]], list[Operation]]:
            ready_filter = create_composite_operation_filter(
                [
                    ReadyOperationsFilterType.DOMINATED_OPERATIONS,
                    ReadyOperationsFilterType.NON_IDLE_MACHINES,
                    ReadyOperationsFilterType.NON_IMMEDIATE_MACHINES,
                    ReadyOperationsFilterType.NON_IMMEDIATE_OPERATIONS,
                    self.filter_operations,
                ]
            )
            return ready_filter

        def step(self, action: int):
            reward = 0.0
            next_op = self.dispatcher.next_operation(action)
            self.dispatcher.dispatch(next_op)
            machine_needed = next_op.machine_id
            time_needed = next_op.duration
            reward += time_needed
            self.time_until_available_machine[machine_needed] = time_needed
            self.time_until_finish_current_op_jobs[action] = time_needed
            self.state[action][1] = time_needed / self.max_time_op
            to_add_time_step = self.current_time_step + time_needed
            if to_add_time_step not in self.next_time_step:
                index = bisect.bisect_left(self.next_time_step, to_add_time_step)
                self.next_time_step.insert(index, to_add_time_step)
                self.next_jobs.insert(index, action)
            for job in range(self.jobs):
                if (
                    self.needed_machine_jobs[job] == machine_needed
                    and self.legal_actions[job]
                ):
                    self.legal_actions[job] = False
            self.nb_machine_legal -= 1
            self.machine_legal[machine_needed] = False
            for job in range(self.jobs):
                if self.illegal_actions[machine_needed][job]:
                    self.action_illegal_no_op[job] = False
                    self.illegal_actions[machine_needed][job] = False
            # if we can't allocate new job in the current timestep, we pass to the next one
            while self.nb_machine_legal == 0 and len(self.next_time_step) > 0:
                reward -= self.increase_time_step()
            # we then need to scale the reward
            scaled_reward = self._reward_scaler(reward)
            return (
                self._get_current_state_representation(),
                scaled_reward,
                self._is_done(),
                False,
                {},
            )

        def _reward_scaler(self, reward):
            return reward / self.max_time_op

        def increase_time_step(self):
            """
            The heart of the logic his here, we need to increase every counter when we have a nope action called
            and return the time elapsed
            :return: time elapsed
            """
            hole_planning = 0
            next_time_step_to_pick = self.next_time_step.pop(0)
            print(next_time_step_to_pick, self.dispatcher.current_time())
            self.next_jobs.pop(0)
            difference = next_time_step_to_pick - self.current_time_step
            self.current_time_step = next_time_step_to_pick
            for job in range(self.jobs):
                was_left_time = self.time_until_finish_current_op_jobs[job]
                if was_left_time > 0:
                    performed_op_job = min(difference, was_left_time)
                    self.time_until_finish_current_op_jobs[job] = max(
                        0, self.time_until_finish_current_op_jobs[job] - difference
                    )
                    self.state[job][1] = (
                        self.time_until_finish_current_op_jobs[job] / self.max_time_op
                    )
                    self.total_perform_op_time_jobs[job] += performed_op_job
                    self.state[job][3] = (
                        self.total_perform_op_time_jobs[job] / self.max_time_jobs
                    )
                    if self.time_until_finish_current_op_jobs[job] == 0:
                        self.total_idle_time_jobs[job] += difference - was_left_time
                        self.state[job][6] = (
                            self.total_idle_time_jobs[job] / self.sum_op
                        )
                        self.idle_time_jobs_last_op[job] = difference - was_left_time
                        self.state[job][5] = (
                            self.idle_time_jobs_last_op[job] / self.sum_op
                        )
                        self.todo_time_step_job[job] += 1
                        self.state[job][2] = (
                            self.todo_time_step_job[job] / self.machines
                        )
                        if self.todo_time_step_job[job] < self.machines:
                            self.needed_machine_jobs[job] = self.instance_matrix[job][
                                self.todo_time_step_job[job]
                            ][0]
                            self.state[job][4] = (
                                max(
                                    0,
                                    self.time_until_available_machine[
                                        self.needed_machine_jobs[job]
                                    ]
                                    - difference,
                                )
                                / self.max_time_op
                            )
                        else:
                            self.needed_machine_jobs[job] = -1
                            # this allow to have 1 is job is over (not 0 because, 0 strongly indicate that the job is a
                            # good candidate)
                            self.state[job][4] = 1.0
                            if self.legal_actions[job]:
                                self.legal_actions[job] = False
                elif self.todo_time_step_job[job] < self.machines:
                    self.total_idle_time_jobs[job] += difference
                    self.idle_time_jobs_last_op[job] += difference
                    self.state[job][5] = self.idle_time_jobs_last_op[job] / self.sum_op
                    self.state[job][6] = self.total_idle_time_jobs[job] / self.sum_op
            for machine in range(self.machines):
                if self.time_until_available_machine[machine] < difference:
                    empty = difference - self.time_until_available_machine[machine]
                    hole_planning += empty
                self.time_until_available_machine[machine] = max(
                    0, self.time_until_available_machine[machine] - difference
                )
                if self.time_until_available_machine[machine] == 0:
                    for job in range(self.jobs):
                        if (
                            self.needed_machine_jobs[job] == machine
                            and not self.legal_actions[job]
                            and not self.illegal_actions[machine][job]
                        ):
                            self.legal_actions[job] = True
                            if not self.machine_legal[machine]:
                                self.machine_legal[machine] = True
                                self.nb_machine_legal += 1
            return hole_planning

        def _is_done(self):
            if self.dispatcher.schedule.is_complete():
                self.last_time_step = self.current_time_step
                return True
            return False

        def render(self, render_mode: str | None = None) -> plt.Figure | None:
            """Renders the environment.

            The rendering mode is set by the `render_mode` attribute:

            - human: Renders the current Gannt chart.
            - save_video: Saves a video of the Gantt chart. Used only if the
                schedule is completed.
            - save_gif: Saves a GIF of the Gantt chart. Used only if the schedule
                is completed.
            """
            self.gantt_chart_creator = GanttChartCreator(self.dispatcher)
            if render_mode is None:
                render_mode = self.render_mode
            if render_mode == "human":
                self.gantt_chart_creator.plot_gantt_chart()
                plt.show(block=False)
            elif render_mode == "save_video":
                self.gantt_chart_creator.create_video()
            elif render_mode == "save_gif":
                self.gantt_chart_creator.create_gif()
            elif render_mode == "figure":
                return self.gantt_chart_creator.plot_gantt_chart()

        def action_masks(self):
            return self.get_legal_actions()

    return (ModernJssEnv,)


if __name__ == "__main__":
    app.run()
