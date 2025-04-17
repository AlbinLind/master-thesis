import marimo

__generated_with = "0.12.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from job_shop_lib.benchmarking import load_benchmark_instance
    from job_shop_lib.generation import InstanceGenerator, GeneralInstanceGenerator
    from job_shop_lib.reinforcement_learning import (
        SingleJobShopGraphEnv,
        MultiJobShopGraphEnv,
        MakespanReward,
        RewardObserver,
        RenderConfig,
    )
    from job_shop_lib.graphs import JobShopGraph, build_disjunctive_graph
    from job_shop_lib.graphs.graph_updaters import ResidualGraphUpdater, GraphUpdater
    import gymnasium as gym
    from typing import Sequence, Callable, override
    from job_shop_lib.dispatching import (
        Dispatcher,
        DispatcherObserverConfig,
        filter_dominated_operations,
    )
    from job_shop_lib.dispatching.feature_observers import (
        FeatureObserverType,
        FeatureType,
        FeatureObserver,
        FeatureObserverConfig,
    )
    import job_shop_lib.dispatching.feature_observers as jssp_features
    from job_shop_lib import Operation
    from enum import IntEnum
    import matplotlib.pyplot as plt
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, CombinedExtractor
    import torch.nn as nn
    import torch
    import numpy as np
    return (
        BaseFeaturesExtractor,
        Callable,
        CombinedExtractor,
        Dispatcher,
        DispatcherObserverConfig,
        FeatureObserver,
        FeatureObserverConfig,
        FeatureObserverType,
        FeatureType,
        GeneralInstanceGenerator,
        GraphUpdater,
        InstanceGenerator,
        IntEnum,
        JobShopGraph,
        MakespanReward,
        MultiJobShopGraphEnv,
        Operation,
        PPO,
        RenderConfig,
        ResidualGraphUpdater,
        RewardObserver,
        Sequence,
        SingleJobShopGraphEnv,
        build_disjunctive_graph,
        filter_dominated_operations,
        gym,
        jssp_features,
        load_benchmark_instance,
        make_vec_env,
        nn,
        np,
        override,
        plt,
        torch,
    )


@app.cell
def _(Dispatcher, IntEnum, Operation, np):
    class DispatchingRule(IntEnum):
        SHORTEST_PROCESSING_TIME = 0
        LONGEST_PROCESSING_TIME = 1
        MOST_WORK_IN_QUEUE = 2
        LEAST_WORK_IN_QUEUE = 3
        EARLIEST_OPERATION = 4
        LATEST_OPERATION = 5
        FIRST_IN_FIRST_OUT = 6
        LAST_IN_FIRST_OUT = 7
        MOST_TOTAL_WORK = 8
        LEAST_TOTAL_WORK = 9
        SMALLEST_PROCESSING_TO_TOTAL_RATIO = 10
        GREATEST_PROCESSING_TO_TOTAL_RATIO = 11
        # RANDOM = 5


    def random(dispatcher: Dispatcher) -> Operation:
        available_operations = dispatcher.available_operations()
        idx = np.random.randint(0, len(available_operations))
        return available_operations[idx]


    def processing_time(dispatcher: Dispatcher, take_max: bool = True) -> Operation:
        available_operations = dispatcher.available_operations()
        func_to_use = max if take_max else min
        return func_to_use(available_operations, key=lambda op: op.duration)


    def work_in_queue(dispatcher: Dispatcher, take_max: bool = True) -> Operation:
        """Return the operation which has the max (or least) work left in its queue."""
        # Select the job with the smallest sum of processing time of
        # the remaining jobs. (Deep reinforcement learning for dynamic scheduling
        # of a flexible job shop, 2022)
        job_remaing_work = [0] * dispatcher.instance.num_jobs
        for operation in dispatcher.uncompleted_operations():
            job_remaing_work[operation.job_id] += operation.duration
        func_to_use = max if take_max else min
        return func_to_use(
            dispatcher.available_operations(), key=lambda op: job_remaing_work[operation.job_id]
        )


    def operation_position(dispatcher: Dispatcher, take_max: bool = False) -> Operation:
        """Return the operation that is earliest in the job order. Ties are broken arbitrarly."""
        func_to_use = max if take_max else min
        return func_to_use(dispatcher.available_operations(), key=lambda op: op.position_in_job)


    def release_time(dispatcher: Dispatcher, take_max: bool = False) -> Operation:
        """Return the next operation based on the previously finished one."""
        func_to_use = max if take_max else min
        return func_to_use(
            dispatcher.available_operations(),
            key=lambda op: dispatcher.job_next_available_time[op.job_id],
        )


    def total_work(dispatcher: Dispatcher, take_max: bool = False) -> Operation:
        """Returns the operation whose job has the least or most work in total."""
        job_time = dispatcher.instance.job_durations
        func_to_use = max if take_max else min
        return func_to_use(dispatcher.available_operations(), key=lambda op: job_time[op.job_id])


    def ratio_processing_to_total_work(dispatcher: Dispatcher, take_max: bool = False) -> Operation:
        """Returns the operation with the smallest ratio between total work and processing time of that operation."""
        job_times = dispatcher.instance.job_durations
        func_to_use = max if take_max else min
        return func_to_use(
            dispatcher.available_operations(), key=lambda op: op.duration / job_times[op.job_id]
        )
    return (
        DispatchingRule,
        operation_position,
        processing_time,
        random,
        ratio_processing_to_total_work,
        release_time,
        total_work,
        work_in_queue,
    )


@app.cell
def _(
    Callable,
    Dispatcher,
    DispatcherObserverConfig,
    DispatchingRule,
    FeatureObserver,
    FeatureObserverConfig,
    FeatureObserverType,
    FeatureType,
    GraphUpdater,
    JobShopGraph,
    MakespanReward,
    Operation,
    RenderConfig,
    ResidualGraphUpdater,
    RewardObserver,
    Sequence,
    SingleJobShopGraphEnv,
    build_disjunctive_graph,
    filter_dominated_operations,
    gym,
    jssp_features,
    load_benchmark_instance,
    operation_position,
    override,
    processing_time,
    ratio_processing_to_total_work,
    release_time,
    total_work,
    work_in_queue,
):
    ft06 = load_benchmark_instance("ft06")
    ft06_graph = build_disjunctive_graph(ft06)


    class JobShopEnv(SingleJobShopGraphEnv):
        def __init__(
            self,
            job_shop_graph: JobShopGraph,
            feature_observer_configs: Sequence[
                str | FeatureObserverType | type[FeatureObserver] | FeatureObserverConfig
            ],
            reward_function_config: DispatcherObserverConfig[
                type[RewardObserver]
            ] = DispatcherObserverConfig(class_type=MakespanReward),
            graph_updater_config: DispatcherObserverConfig[
                type[GraphUpdater]
            ] = DispatcherObserverConfig(class_type=ResidualGraphUpdater),
            ready_operations_filter: Callable[[Dispatcher, list[Operation]], list[Operation]]
            | None = filter_dominated_operations,
            render_mode: str | None = None,
            render_config: RenderConfig | None = None,
            use_padding: bool = True,
        ) -> None:
            super().__init__(
                job_shop_graph=job_shop_graph,
                feature_observer_configs=feature_observer_configs,
                reward_function_config=reward_function_config,
                graph_updater_config=graph_updater_config,
                ready_operations_filter=ready_operations_filter,
                render_mode=render_mode,
                render_config=render_config,
                use_padding=use_padding,
            )
            self.action_space = gym.spaces.Discrete(len(DispatchingRule))
            self.feature_observer_configs = feature_observer_configs

        @override
        def step(self, action: DispatchingRule) -> tuple[dict, float, bool, bool, dict]:
            match action:
                # case DispatchingRule.RANDOM:
                # operation = _random(self.dispatcher)
                case DispatchingRule.SHORTEST_PROCESSING_TIME:
                    operation = processing_time(self.dispatcher, take_max=False)
                case DispatchingRule.LONGEST_PROCESSING_TIME:
                    operation = processing_time(self.dispatcher, take_max=True)
                case DispatchingRule.LEAST_WORK_IN_QUEUE:
                    operation = work_in_queue(self.dispatcher, take_max=False)
                case DispatchingRule.MOST_WORK_IN_QUEUE:
                    operation = work_in_queue(self.dispatcher, take_max=True)
                case DispatchingRule.EARLIEST_OPERATION:
                    operation = operation_position(self.dispatcher, take_max=False)
                case DispatchingRule.LATEST_OPERATION:
                    operation = operation_position(self.dispatcher, take_max=True)
                case DispatchingRule.FIRST_IN_FIRST_OUT:
                    operation = release_time(self.dispatcher, take_max=True)
                case DispatchingRule.LAST_IN_FIRST_OUT:
                    operation = release_time(self.dispatcher, take_max=False)
                case DispatchingRule.MOST_TOTAL_WORK:
                    operation = total_work(self.dispatcher, take_max=True)
                case DispatchingRule.LEAST_TOTAL_WORK:
                    operation = total_work(self.dispatcher, take_max=False)
                case DispatchingRule.SMALLEST_PROCESSING_TO_TOTAL_RATIO:
                    operation = ratio_processing_to_total_work(self.dispatcher, take_max=False)
                case DispatchingRule.GREATEST_PROCESSING_TO_TOTAL_RATIO:
                    operation = ratio_processing_to_total_work(self.dispatcher, take_max=True)
                case _:
                    msg = f"Invalid action {action}"
                    raise ValueError(msg)

            self.dispatcher.dispatch(operation=operation)
            obs = self.get_observation()
            reward = self.reward_function.last_reward
            done = self.dispatcher.schedule.is_complete()
            truncated = False
            info = {
                "feature_names": self.composite_observer.column_names,
                "available_operations_with_ids": (self.get_available_actions_with_ids()),
            }
            return obs, reward, done, truncated, info

        @override
        def _get_observation(self):
            return super()._get_observation()
            return self._get_edge_index()

        @override
        def _get_observation_space(self) -> gym.spaces.Dict:
            obs_space = super()._get_observation_space()
            obs_space["edge_index"] = gym.spaces.Box(
                low=-1,
                high=len(self.job_shop_graph.nodes) + 1,
                shape=(2, self.job_shop_graph.num_edges),
            )
            return obs_space


    feature_observer_configs = [
        DispatcherObserverConfig(
            jssp_features.FeatureObserverType.IS_READY, kwargs={"feature_types": [FeatureType.JOBS]}
        ),
        DispatcherObserverConfig(
            jssp_features.FeatureObserverType.REMAINING_OPERATIONS,
            kwargs={"feature_types": [FeatureType.JOBS]},
        ),
    ]
    env = JobShopEnv(job_shop_graph=ft06_graph, feature_observer_configs=feature_observer_configs)
    env.observation_space
    return JobShopEnv, env, feature_observer_configs, ft06, ft06_graph


@app.cell
def _(
    Callable,
    Dispatcher,
    DispatcherObserverConfig,
    FeatureObserverConfig,
    GraphUpdater,
    InstanceGenerator,
    JobShopEnv,
    JobShopGraph,
    MakespanReward,
    MultiJobShopGraphEnv,
    Operation,
    RenderConfig,
    ResidualGraphUpdater,
    RewardObserver,
    Sequence,
    filter_dominated_operations,
    gym,
):
    from copy import deepcopy
    from job_shop_lib.graphs import build_resource_task_graph
    from job_shop_lib import JobShopInstance
    from job_shop_lib.reinforcement_learning import ObservationDict
    from typing import Any


    class MultiJobShopEnv(MultiJobShopGraphEnv):
        def __init__(
            self,
            instance_generator: InstanceGenerator,
            feature_observer_configs: Sequence[FeatureObserverConfig],
            graph_initializer: Callable[[JobShopInstance], JobShopGraph] = build_resource_task_graph,
            graph_updater_config: DispatcherObserverConfig[
                type[GraphUpdater]
            ] = DispatcherObserverConfig(class_type=ResidualGraphUpdater),
            ready_operations_filter: Callable[
                [Dispatcher, list[Operation]], list[Operation]
            ] = filter_dominated_operations,
            reward_function_config: DispatcherObserverConfig[
                type[RewardObserver]
            ] = DispatcherObserverConfig(class_type=MakespanReward),
            render_mode: str | None = None,
            render_config: RenderConfig | None = None,
            use_padding: bool = True,
        ) -> None:
            super().__init__(
                instance_generator=instance_generator,
                feature_observer_configs=feature_observer_configs,
                graph_initializer=graph_initializer,
                graph_updater_config=graph_updater_config,
                ready_operations_filter=ready_operations_filter,
                reward_function_config=reward_function_config,
                render_mode=render_mode,
                render_config=render_config,
                use_padding=use_padding,
            )

            # Create an instance with the maximum size
            instance_with_max_size = instance_generator.generate(
                num_jobs=instance_generator.max_num_jobs,
                num_machines=instance_generator.max_num_machines,
            )
            graph = graph_initializer(instance_with_max_size)

            self.single_job_shop_graph_env = JobShopEnv(
                job_shop_graph=graph,
                feature_observer_configs=feature_observer_configs,
                reward_function_config=reward_function_config,
                graph_updater_config=graph_updater_config,
                ready_operations_filter=ready_operations_filter,
                render_mode=render_mode,
                render_config=render_config,
                use_padding=use_padding,
            )
            self.instance_generator = instance_generator
            self.graph_initializer = graph_initializer
            self.render_mode = render_mode
            self.render_config = render_config
            self.feature_observer_configs = feature_observer_configs
            self.reward_function_config = reward_function_config
            self.graph_updater_config = graph_updater_config

            self.action_space = deepcopy(self.single_job_shop_graph_env.action_space)
            self.observation_space: gym.spaces.Dict = deepcopy(
                self.single_job_shop_graph_env.observation_space
            )

        def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[ObservationDict, dict[str, Any]]:
            """Resets the environment and returns the initial observation.

            Args:
                seed: Random seed for reproducibility.
                options: Additional options for reset (currently unused).

            Returns:
                A tuple containing:
                - ObservationDict: The initial observation of the environment.
                - dict: An info dictionary containing additional information about
                  the reset state. This may include details about the generated
                  instance or initial graph structure.
            """
            instance = self.instance_generator.generate()
            graph = self.graph_initializer(instance)
            self.single_job_shop_graph_env = JobShopEnv(
                job_shop_graph=graph,
                feature_observer_configs=self.feature_observer_configs,
                reward_function_config=self.reward_function_config,
                ready_operations_filter=self.ready_operations_filter,
                render_mode=self.render_mode,
                render_config=self.render_config,
                use_padding=self.single_job_shop_graph_env.use_padding,
            )
            obs, info = self.single_job_shop_graph_env.reset(seed=seed, options=options)
            if self.use_padding:
                obs = self._add_padding_to_observation(obs)

            return obs, info
    return (
        Any,
        JobShopInstance,
        MultiJobShopEnv,
        ObservationDict,
        build_resource_task_graph,
        deepcopy,
    )


@app.cell
def _(env):
    _done = False
    _obs, _ = env.reset()
    print(env.observation_space)
    print(_)
    # while not _done:
    for i in range(36):
        _action = env.action_space.sample()
        _obs, _reward, _done, *_ = env.step(_action)

    env.render_mode = "human"
    env.render()
    return (i,)


@app.cell
def _(
    BaseFeaturesExtractor,
    GeneralInstanceGenerator,
    MultiJobShopEnv,
    PPO,
    feature_observer_configs,
    gym,
    make_vec_env,
    nn,
    torch,
):
    from torch_geometric.nn import GATConv


    class JSSPFeatureExtractor(BaseFeaturesExtractor):
        def __init__(self, observation_space: gym.spaces.Dict):
            # We do not know features-dim here before going over all the items,
            # so put something dummy for now. PyTorch requires calling
            # nn.Module.__init__ before adding modules
            super().__init__(observation_space, features_dim=1)

            print(observation_space)
            extractors = {}

            total_concat_size = 0
            # We need to know size of the output of this extractor,
            # so go over all the spaces and compute output feature sizes
            for key, subspace in observation_space.spaces.items():
                if key == "jobs":
                    extractors[key] = nn.Sequential(
                        nn.Flatten(), nn.Linear(subspace.shape[0] * subspace.shape[1], 8), nn.ReLU()
                    )
                    total_concat_size += 8
                elif key == "removed_nodes":
                    extractors[key] = nn.Sequential(nn.Linear(subspace.shape[0], 32), nn.ReLU())
                elif key == "edge_index":
                    pass

            self.extractors = nn.ModuleDict(extractors)

            # Update the features dim manually
            self._features_dim = total_concat_size

        def forward(self, observations: dict) -> torch.Tensor:
            encoded_tensor_list = []

            # self.extractors contain nn.Modules that do all the processing.

            for key, extractor in self.extractors.items():
                print(f"{key=},{observations[key].shape=}")
                print(extractor)
                encoded_tensor_list.append(extractor(observations[key]))

            # Return a (B, self._features_dim) PyTorch tensor, where B is batch dimension.
            print(torch.cat(encoded_tensor_list, dim=1).shape)
            return torch.cat(encoded_tensor_list, dim=1)


    ins = GeneralInstanceGenerator(
        num_jobs=(5, 15),
        num_machines=(5, 15),
        allow_less_jobs_than_machines=True,
        machines_per_operation=1,
    )
    vec_env = make_vec_env(
        MultiJobShopEnv,
        n_envs=8,
        env_kwargs=dict(
            instance_generator=ins, feature_observer_configs=feature_observer_configs, use_padding=True
        ),
    )

    policy_kwargs = dict(
        normalize_images=False, features_extractor_class=JSSPFeatureExtractor, net_arch=[40, 32]
    )

    model = PPO("MultiInputPolicy", vec_env, verbose=1, policy_kwargs=policy_kwargs, seed=7823)
    # model.learn(total_timesteps=200_000)
    # model.save("multi_random_5_15_5_15")
    return GATConv, JSSPFeatureExtractor, ins, model, policy_kwargs, vec_env


@app.cell
def _(GeneralInstanceGenerator, deepcopy):
    class DummyGenerator(GeneralInstanceGenerator):
        def set_instance(self, instance):
            self.dummy_instance = instance

        def generate(self, *args, **kwargs):
            return deepcopy(self.dummy_instance)
    return (DummyGenerator,)


@app.cell
def _(ins, load_benchmark_instance):
    def dummy_generate(num_jobs=None, num_machines=None):
        if num_jobs is not None and num_machines is not None:
            return ins.generate(num_jobs=num_jobs, num_machines=num_machines)
        return load_benchmark_instance("la05")
    return (dummy_generate,)


@app.cell
def _(
    MultiJobShopEnv,
    deepcopy,
    dummy_generate,
    feature_observer_configs,
    ins,
    make_vec_env,
    model,
):
    # Finetune
    fine_tune_model = model.load("multi_random_5_15_5_15")
    _ins = deepcopy(ins)
    _ins.generate = dummy_generate
    _vec_env = make_vec_env(
        MultiJobShopEnv,
        n_envs=8,
        env_kwargs=dict(instance_generator=_ins, feature_observer_configs=feature_observer_configs),
    )
    # fine_tune_model.set_env(_vec_env)
    # fine_tune_model.learn(100_000)
    return (fine_tune_model,)


@app.cell
def _(
    DispatchingRule,
    DummyGenerator,
    JobShopEnv,
    MultiJobShopEnv,
    build_disjunctive_graph,
    feature_observer_configs,
    fine_tune_model,
    ins,
    load_benchmark_instance,
    plt,
):
    from collections import Counter

    to_do = load_benchmark_instance("la10")
    to_do_graph = build_disjunctive_graph(to_do)
    dummy_ft06 = DummyGenerator()
    dummy_ft06.set_instance(to_do)
    _env = MultiJobShopEnv(ins, feature_observer_configs)
    _env.instance_generator = dummy_ft06
    _actual_env = JobShopEnv(to_do_graph, feature_observer_configs)
    _done = False
    _obs, _ = _env.reset()
    _actual_env.reset()
    _taken_actions = []
    while not _done:
        #_new_obs, _ = fine_tune_model.policy.obs_to_tensor(_obs)
        #prob = fine_tune_model.policy.get_distribution(_new_obs)
        #print(prob.distribution.logits[0]/prob.distribution.logits[0].sum()) 
        _action = fine_tune_model.predict(_obs, deterministic=False)[0]
        _taken_actions.append(int(_action))
        _obs, _reward, _done, *_ = _env.step(_action)
        _actual_env.step(_action)

    _action_dist = Counter(_taken_actions)
    plt.figure(figsize=(16, 7))
    plt.xticks(fontsize=8, rotation=45, rotation_mode="anchor", ha="right")
    for key in range(len(DispatchingRule)):
        plt.bar(DispatchingRule(key).name, _action_dist[key])

    _actual_env.render_mode = "human"
    _actual_env.render()
    return Counter, dummy_ft06, key, to_do, to_do_graph


if __name__ == "__main__":
    app.run()
