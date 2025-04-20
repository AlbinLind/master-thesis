from typing import Any, Callable, Generic, Sequence, override
from job_shop_lib.reinforcement_learning import ResourceTaskGraphObservationDict, jk
from job_shop_lib.graphs import build_disjunctive_graph, build_resource_task_graph
import torch.nn.functional as F
import math
from job_shop_lib.benchmarking import load_benchmark_instance
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn
from job_shop_lib.visualization.gantt import GanttChartCreator
import matplotlib.pyplot as plt
from job_shop_lib.dispatching import Dispatcher, DispatcherObserverConfig
from job_shop_lib.generation import GeneralInstanceGenerator, InstanceGenerator
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import Figure
from sb3_contrib import MaskablePPO
import gymnasium as gym
from job_shop_lib.reinforcement_learning import (
    MakespanReward,
    ObservationDict,
    ResourceTaskGraphObservation,
    SingleJobShopGraphEnv,
)
from job_shop_lib.dispatching.feature_observers import (
    CompositeFeatureObserver,
    FeatureObserver,
    FeatureObserverType,
    FeatureType,
)
from job_shop_lib import JobShopInstance, ScheduledOperation, Operation
import numpy as np

from torch_geometric.data import HeteroData  # type: ignore[import-untyped]
from torch_geometric.data.storage import (  # type: ignore[import-untyped]
    BaseStorage,
    NodeStorage,
    EdgeStorage,
)


class JobShopData(HeteroData):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "valid_pairs":
            assert isinstance(value, torch.Tensor)
            dim_size = value.size(1)
            increments = torch.zeros(dim_size, dtype=torch.long, device=value.device)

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
        idle_times = np.zeros((self.dispatcher.instance.num_jobs, 1), dtype=float)
        self.features[FeatureType.JOBS] = idle_times
        self.last_job_finish_time = {
            i: 0.0 for i in range(self.dispatcher.instance.num_jobs)
        }

    def _update_job_idle_time(self, scheduled_operation: ScheduledOperation):
        job_id = scheduled_operation.operation.job_id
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
        idle_times = np.zeros((self.dispatcher.instance.num_jobs, 1), dtype=float)
        self.features[FeatureType.JOBS] = idle_times

    def _update_job_finish_time(self, scheduled_operation: ScheduledOperation):
        job_id = scheduled_operation.operation.job_id
        self.features[FeatureType.JOBS][job_id, 0] = scheduled_operation.end_time


class JobShopEnv(gym.Env):
    def __init__(
        self,
        generator: InstanceGenerator,
        override_instance: JobShopInstance | None = None,
    ) -> None:
        super().__init__()
        self._generator = generator
        self.max_jobs = self._generator.max_num_jobs
        self.override_instance = override_instance

        # self.action_space = gym.spaces.Discrete(n=len(DispatchingRule))
        self.action_space = gym.spaces.Discrete(n=self.max_jobs)
        self.observation_space = self._get_observation_space()

        self._reset()

    def _get_composite_observer(self) -> CompositeFeatureObserver:
        feature_observer_config = [
            DispatcherObserverConfig(
                FeatureObserverType.IS_COMPLETED,
                kwargs=dict(feature_types=[FeatureType.JOBS]),
            ),
            DispatcherObserverConfig(
                FeatureObserverType.DURATION,
                kwargs=dict(feature_types=[FeatureType.OPERATIONS, FeatureType.JOBS]),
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
            dispatcher=self.dispatcher, feature_observer_configs=feature_observer_config
        )

    @property
    def instance(self) -> JobShopInstance:
        return self.dispatcher.instance

    @property
    def dispatcher(self) -> Dispatcher:
        return self._dispatcher

    def _get_max_job_duration(self) -> float:
        return max(self.instance.job_durations)

    def _get_operations_per_job(self) -> np.ndarray:
        return self.composite_observer.features[FeatureType.JOBS][:, 2].copy()

    def _get_total_duration(self) -> float:
        return sum(self.instance.job_durations)

    def get_observation(self) -> np.ndarray:
        # Obeservation is a job x 7 matrix
        obs = np.zeros((self.max_jobs, 7))
        local_max_jobs = len(self.composite_observer.features[FeatureType.JOBS])
        # 0 (IsCompletedObserver) Boolean to say if a job is completed
        obs[:local_max_jobs, 0] = self.composite_observer.features[FeatureType.JOBS][
            :, 0
        ]
        # 1 (duration_observer) Left over time of the currently scheduled operation (scaled by largest duration)
        for operation in self.dispatcher.ongoing_operations():
            obs[operation.job_id, 1] = (
                self.composite_observer.features[FeatureType.OPERATIONS][
                    operation.operation.operation_id, 0
                ]
                / self.max_job_duration
            )
        # 2 (position_in_job_observer) Percentage of operations finsihed for a job
        obs[:local_max_jobs, 2] = (
            self.composite_observer.features[FeatureType.JOBS][:, 2]
            / self.operations_per_job
        )
        # 3 (duration_observer) Left over time of total completion time for job (scaled by longest total job duration)
        obs[:local_max_jobs, 3] = (
            self.composite_observer.features[FeatureType.JOBS][:, 1]
            / self.max_job_duration
        )
        # 4 (earliest_start_time) Time until machine of next operation is completed (scaled by the total duration)
        machine_times = np.maximum(
            self.composite_observer.features[FeatureType.MACHINES][:, 0]
            - self.dispatcher.current_time(),
            0,
        )
        for operation in self.dispatcher.available_operations():
            obs[operation.job_id, 4] = (
                machine_times[operation.machine_id] / self.total_duration
            )
        # 5 Idle time since last job's performed action (scaled by sum of all durations)
        obs[:local_max_jobs, 5] = (
            np.maximum(
                self.dispatcher.current_time()
                - self.composite_observer.features[FeatureType.JOBS][:, 4],
                0,
            )
            / self.total_duration
        )

        # 6 Jobs sum of idle times
        obs[:local_max_jobs, 6] = (
            self.composite_observer.features[FeatureType.JOBS][:, 3]
            / self.total_duration
        )

        return obs

    def _get_observation_space(self) -> gym.spaces.Box:
        return gym.spaces.Box(
            low=0.0, high=1.0, shape=(self.max_jobs, 7), dtype=np.float32
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.action_space.contains(action), f"Invalid action {action}"
        operation = self.dispatcher.next_operation(action)
        self.dispatcher.dispatch(operation=operation)
        obs = self.get_observation()
        reward = self.get_reward(operation=operation)
        done = self.dispatcher.schedule.is_complete()
        truncated = False
        info = {}
        return obs, reward, done, truncated, info

    def get_reward(self, operation: Operation) -> float:
        # reward = self.reward_function.last_reward
        # reward = self.machine_utalization()
        new_time = self.dispatcher.current_time()
        reward = (
            operation.duration - (new_time - self.last_time)
        ) / self.instance.max_duration
        self.last_time = new_time
        return reward

    def _reset(self, instance: JobShopInstance | None = None):
        if instance is None and self.override_instance is None:
            next_instance = self._generator.generate()
        elif instance is not None:
            next_instance = instance
        elif self.override_instance is not None:
            next_instance = self.override_instance
        else:
            raise ValueError("No instance provided and no override instance set.")
        self._dispatcher = Dispatcher(instance=next_instance)
        self.composite_observer = self._get_composite_observer()
        self.max_job_duration = self._get_max_job_duration()
        self.operations_per_job = self._get_operations_per_job()
        self.total_duration = self._get_total_duration()
        self.reward_function = MakespanReward(dispatcher=self.dispatcher)
        self.gantt_chart_creator = GanttChartCreator(dispatcher=self.dispatcher)
        self.last_time = 0.0

    def reset(
        self,
        seed: int | None = None,
        options: Any = None,
        instance: JobShopInstance | None = None,
    ) -> Any:
        self._reset(instance=instance)
        return self.get_observation(), {}

    def machine_utalization(self):
        total_time = max(1, self.dispatcher.schedule.makespan())
        machine_busy_time = np.zeros(self.instance.num_machines)

        for m_id, m_scheduled in enumerate(self.dispatcher.schedule.schedule):
            machine_busy_time[m_id] = sum(op.operation.duration for op in m_scheduled)
        return np.mean(machine_busy_time / total_time)

    def makespan(self) -> float:
        return self.dispatcher.schedule.makespan()

    def action_masks(self) -> np.ndarray:
        # Mask all jobs that are not available
        mask = np.zeros(self.max_jobs, dtype=bool)
        available_jobs = self.dispatcher.available_jobs()
        mask[available_jobs] = True
        return mask

    def render(self, render_mode: str | None = None) -> Any | None:
        """Renders the environment.

        The rendering mode is set by the `render_mode` attribute:

        - human: Renders the current Gannt chart.
        - save_video: Saves a video of the Gantt chart. Used only if the
            schedule is completed.
        - save_gif: Saves a GIF of the Gantt chart. Used only if the schedule
            is completed.
        """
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


def get_generator(num_jobs: int = 6, num_machines: int = 6):
    return GeneralInstanceGenerator(
        num_jobs=num_jobs,
        num_machines=num_machines,
        allow_less_jobs_than_machines=True,
        machines_per_operation=1,
    )



class GraphDataWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
    def observation(self, observation: ResourceTaskGraphObservationDict):





def add_wrappers(env: gym.Env) -> gym.Env:
    env = ResourceTaskGraphObservation(env)
    env = GraphDataWrapper(env)
    return env



def get_env(num_jobs=6, num_machines=6, instance=None, n_envs: int = 8):
    ins = get_generator(num_jobs=num_jobs, num_machines=num_machines)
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
            feature_observer_config=DEFAULT_FEATURE_OBSERVERS_TYPES,
        ),
        wrapper_class=add_wrappers
    )
    return vec_env


class TensorBoardEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env: gym.Env,
        eval_freq: int = 1000,
        deterministic: bool = True,
        render: bool = True,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.deterministic = deterministic
        self.render = render

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            try:
                env = self.eval_env
                done = False
                obs, _ = env.reset()
                while not done:
                    action, _ = self.model.predict(
                        obs, deterministic=True, action_masks=env.action_masks()
                    )
                    obs, reward, done, *_ = env.step(action)
                # Get the makespan
                makespan = env.makespan()

                # Log makespan to TensorBoard
                self.logger.record("eval/makespan", makespan)
                self.eval_env.render_mode = "figure"
                fig = self.eval_env.render("figure")
                self.logger.record(
                    "eval/env_figure",
                    Figure(fig, close=True),
                    exclude=("stdout", "log", "json", "csv"),
                )
            except Exception as e:
                print(f"Failed to log figure or makespan: {e}")
        return result


def linear_scheduler(initial_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value

    return func


def normalize_features(
    node_features_dict: dict[str, np.ndarray],
    indices_to_normalize: dict[str, Sequence[int]] | None = None,
):
    """
    Normalize node features by dividing by the maximum values.

    Args:
        node_features_dict:
            Dictionary of node features
        indices_to_normalize:
            Dictionary specifying which indices to normalize for each node type

    Returns:
        Dictionary of normalized node features
    """
    if indices_to_normalize is None:
        indices_to_normalize = {
            "operation": list(range(8)),
            "machine": list(range(4)),
        }

    # Create a deep copy to avoid modifying the original
    normalized_dict = {}
    for key, features in node_features_dict.items():
        normalized_dict[key] = features.copy()

        if key in indices_to_normalize:
            # Divide by the maximum value checking for division by zero
            max_values = np.max(normalized_dict[key], axis=0)
            max_values[max_values == 0] = 1
            normalized_dict[key][:, indices_to_normalize[key]] /= max_values[
                indices_to_normalize[key]
            ]

    return normalized_dict


def create_job_shop_data(
    normalized_obs, edge_index_dict, available_ops, device: str = "cuda"
):
    """
    Create a JobShopData instance from observations for model input.

    Args:
        normalized_obs: Normalized node features dictionary
        edge_index_dict: Edge indices dictionary from observation
        available_ops: Available operations with their IDs
        device: The device to put tensors on

    Returns:
        JobShopData: Formatted data for model input
    """
    job_shop_data = JobShopData()

    # Add node features
    for node_type, features in normalized_obs.items():
        job_shop_data[node_type].x = torch.from_numpy(features).to(device)

    # Add edge indices
    for edge_type, indices in edge_index_dict.items():
        # Convert to torch.int64 (long) explicitly
        job_shop_data[edge_type].edge_index = torch.tensor(
            indices, device=device, dtype=torch.int64
        )
    # Add valid pairs
    job_shop_data["valid_pairs"] = torch.tensor(
        available_ops, device=device, dtype=torch.int64
    )

    return job_shop_data


# wrapped_env, obs, info = setup_environment(
#     job_shop_instance,
#     allow_operation_reservation=allow_operation_reservation,
# )
# device = next(model.parameters()).device
# done = False
# while not done:
#     available_ops = info["available_operations_with_ids"]
#     if not available_ops:
#         break
#     normalized_obs = normalize_features(obs["node_features_dict"])
#     job_shop_data = create_job_shop_data(
#         normalized_obs, obs["edge_index_dict"], available_ops, device
#     )
#     if len(available_ops) == 1:
#         best_action_idx = 0
#     else:
#         if neighborhood_sampling:
#             temp_dataset = [job_shop_data]
#             sampler = NeighborLoader(
#                 temp_dataset,
#                 [neighborhood_sampling] * model.num_layers,
#             )
#             job_shop_data = next(iter(sampler))
#         best_action_idx, _ = predict_best_action(model, job_shop_data)
#     best_action_tuple = job_shop_data["valid_pairs"][
#         best_action_idx
#     ].tolist()
#     action = map_to_original_action(
#         best_action_tuple, obs["original_ids_dict"]
#     )
#     next_obs, _, done, _, info = wrapped_env.step(action)
#     obs = next_obs
#
# schedule = wrapped_env.unwrapped.dispatcher.schedule


class CustomGCNExtractor(BaseFeaturesExtractor):
    def __init__(
        self, observation_space: ResourceTaskGraphObservationDict, features_dim: int = 0
    ) -> None:
        super().__init__(observation_space, features_dim)


if __name__ == "__main__":
    policy_kwargs = dict(
        # features_extractor_class=CustomAttentionExtractor,
        share_features_extractor=True,
    )
    n_jobs = 10  # (5, 15)
    n_machines = 5  # (5, 15)

    eval_callback = TensorBoardEvalCallback(
        eval_env=get_env(
            num_jobs=n_jobs,
            num_machines=n_machines,
            instance=load_benchmark_instance("la01"),
            n_envs=1,
        )
        .envs[0]
        .unwrapped,
        deterministic=True,
        eval_freq=max(1, 15_000 // 8),  # adjusted for 8 vecs
    )

    model = MaskablePPO(
        "MlpPolicy",
        get_env(
            num_jobs=n_jobs,
            num_machines=n_machines,
        ),
        verbose=1,
        policy_kwargs=policy_kwargs,
        ent_coef=0.133,
        clip_range=0.186,
        clip_range_vf=0.186,
        vf_coef=0.220,
        gamma=0.9943,
        # gamma=1.0,
        tensorboard_log="overfitting",
        gae_lambda=0.98,
        learning_rate=linear_scheduler(1e-3),
    )
    model.learn(total_timesteps=500_000, callback=eval_callback)
