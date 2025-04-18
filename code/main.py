from copy import deepcopy
from enum import IntEnum
from typing import Any, Callable, Sequence, override

import gymnasium as gym
from job_shop_lib.benchmarking import load_benchmark_instance
import job_shop_lib.dispatching.feature_observers as jssp_features
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.callbacks import EvalCallback
import torch
import torch.nn as nn
import torch_geometric.nn as gnn
from job_shop_lib import JobShopInstance, Operation
from job_shop_lib.dispatching import (
    Dispatcher,
    DispatcherObserverConfig,
    filter_dominated_operations,
)
from job_shop_lib.dispatching.feature_observers import (
    FeatureObserver,
    FeatureObserverConfig,
    FeatureObserverType,
    FeatureType,
)
from job_shop_lib.generation import GeneralInstanceGenerator, InstanceGenerator
from job_shop_lib.graphs import (
    JobShopGraph,
    build_resource_task_graph,
)
from job_shop_lib.graphs.graph_updaters import GraphUpdater, ResidualGraphUpdater
from job_shop_lib.reinforcement_learning import (
    MakespanReward,
    MultiJobShopGraphEnv,
    ObservationDict,
    RenderConfig,
    RewardObserver,
    SingleJobShopGraphEnv,
)
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
)
from torch_geometric.data import Batch, Data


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
        dispatcher.available_operations(),
        key=lambda op: job_remaing_work[operation.job_id],
    )


def operation_position(dispatcher: Dispatcher, take_max: bool = False) -> Operation:
    """Return the operation that is earliest in the job order. Ties are broken arbitrarly."""
    func_to_use = max if take_max else min
    return func_to_use(
        dispatcher.available_operations(), key=lambda op: op.position_in_job
    )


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
    return func_to_use(
        dispatcher.available_operations(), key=lambda op: job_time[op.job_id]
    )


def ratio_processing_to_total_work(
    dispatcher: Dispatcher, take_max: bool = False
) -> Operation:
    """Returns the operation with the smallest ratio between total work and processing time of that operation."""
    job_times = dispatcher.instance.job_durations
    func_to_use = max if take_max else min
    return func_to_use(
        dispatcher.available_operations(),
        key=lambda op: op.duration / job_times[op.job_id],
    )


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
        ready_operations_filter: Callable[
            [Dispatcher, list[Operation]], list[Operation]
        ]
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
                operation = ratio_processing_to_total_work(
                    self.dispatcher, take_max=False
                )
            case DispatchingRule.GREATEST_PROCESSING_TO_TOTAL_RATIO:
                operation = ratio_processing_to_total_work(
                    self.dispatcher, take_max=True
                )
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


class MultiJobShopEnv(MultiJobShopGraphEnv):
    def __init__(
        self,
        instance_generator: InstanceGenerator,
        feature_observer_configs: Sequence[FeatureObserverConfig],
        graph_initializer: Callable[
            [JobShopInstance], JobShopGraph
        ] = build_resource_task_graph,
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


def get_feature_extractor(
    hidden_channels_gin: int,
    num_layers_gin: int,
    dropout_gin: float,
    gnn_pooling: str,
    num_layers_jobs_mlp: int,
    num_features_jobs_mlp: int,
):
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
                    flattened_size = subspace.shape[0] * subspace.shape[1]
                    layers = [
                        nn.Linear(flattened_size, num_features_jobs_mlp),
                        nn.ReLU(),
                    ]
                    for _ in range(num_layers_jobs_mlp - 1):
                        layers.append(
                            nn.Linear(num_features_jobs_mlp, num_features_jobs_mlp)
                        )
                        layers.append(nn.ReLU())

                    extractors[key] = nn.Sequential(nn.Flatten(), *layers)
                    total_concat_size += num_features_jobs_mlp
                elif key == "removed_nodes":
                    extractors[key] = gnn.GIN(
                        in_channels=1,
                        hidden_channels=hidden_channels_gin,
                        num_layers=num_layers_gin,
                        dropout=dropout_gin,
                    )

                    total_concat_size += hidden_channels_gin
                # elif key == "edge_index":
                #     extractors[key] = nn.Sequential(
                #
                #     )

            self.extractors = nn.ModuleDict(extractors)

            # Update the features dim manually
            self._features_dim = total_concat_size

        def forward(self, observations: dict) -> torch.Tensor:
            encoded_tensor_list = []

            # self.extractors contain nn.Modules that do all the processing.

            for key, extractor in self.extractors.items():
                if key == "removed_nodes":
                    edge_index: torch.Tensor = observations["edge_index"].to(torch.long)
                    data_list = list()
                    for i in range(edge_index.shape[0]):
                        edge_index_i = edge_index[i]
                        edge_index_i = edge_index_i.relu()
                        x = observations[key][i].reshape(-1, 1)
                        data_list.append(
                            Data(
                                x=x,
                                edge_index=edge_index_i,
                            )
                        )

                    data = Batch.from_data_list(data_list)
                    res = extractor.forward(data.x, data.edge_index)

                    if gnn_pooling == "mean":
                        res = gnn.global_mean_pool(res, data.batch)
                    elif gnn_pooling == "max":
                        res = gnn.global_max_pool(res, data.batch)
                    elif gnn_pooling == "add":
                        res = gnn.global_add_pool(res, data.batch)
                    else:
                        raise ValueError(f"Unknown pooling method: {gnn_pooling}")
                    encoded_tensor_list.append(res)
                else:
                    encoded_tensor_list.append(extractor(observations[key]))

            # Return a (B, self._features_dim) PyTorch tensor, where B is batch dimension.
            return torch.cat(encoded_tensor_list, dim=1)

    return JSSPFeatureExtractor


class TrialEvalCallback(EvalCallback):
    def __init__(
        self,
        eval_env: gym.Env,
        callback_on_new_best: Any = None,
        callback_after_eval: Any = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: str | None = None,
        best_model_save_path: str | None = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
        trial: optuna.Trial | None = None,
    ):
        super().__init__(
            eval_env,
            callback_on_new_best,
            callback_after_eval,
            n_eval_episodes,
            eval_freq,
            log_path,
            best_model_save_path,
            deterministic,
            render,
            verbose,
            warn,
        )
        if trial is None:
            raise ValueError("Trial cannot be None")
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            super()._on_step()
            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return True


def get_dummy_generator(
    ins: InstanceGenerator, benchmark: str = "ft06"
) -> Callable[[int | None, int | None], JobShopInstance]:
    def dummy_generate(num_jobs=None, num_machines=None):
        if num_jobs is not None and num_machines is not None:
            return ins.generate(num_jobs=num_jobs, num_machines=num_machines)
        return load_benchmark_instance(benchmark)

    return dummy_generate


def objective_function(trial: optuna.Trial) -> float:
    hidden_channels_gin = trial.suggest_int("hidden_channels_gin", 8, 64)
    num_layers_gin = trial.suggest_int("num_layers_gin", 1, 5)
    dropout_gin = trial.suggest_float("dropout_gin", 0.0, 0.5)
    gnn_pooling = trial.suggest_categorical("gnn_pooling", ["mean", "max", "add"])
    num_layers_jobs_mlp = trial.suggest_int("num_layers_jobs_mlp", 1, 5)
    num_features_jobs_mlp = trial.suggest_int("num_features_jobs_mlp", 8, 64)

    clip_range = trial.suggest_float("clip_range", 0.1, 0.3)

    feature_observer_configs = [
        DispatcherObserverConfig(
            jssp_features.FeatureObserverType.IS_READY,
            kwargs={"feature_types": [FeatureType.JOBS]},
        ),
        DispatcherObserverConfig(
            jssp_features.FeatureObserverType.REMAINING_OPERATIONS,
            kwargs={"feature_types": [FeatureType.JOBS]},
        ),
    ]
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
            instance_generator=ins,
            feature_observer_configs=feature_observer_configs,
            use_padding=True,
        ),
    )

    FeatureExtractor = get_feature_extractor(
        hidden_channels_gin=hidden_channels_gin,
        num_layers_gin=num_layers_gin,
        dropout_gin=dropout_gin,
        gnn_pooling=gnn_pooling,
        num_layers_jobs_mlp=num_layers_jobs_mlp,
        num_features_jobs_mlp=num_features_jobs_mlp,
    )

    policy_kwargs = dict(
        normalize_images=False,
        features_extractor_class=FeatureExtractor,
    )
    model = PPO(
        "MultiInputPolicy",
        vec_env,
        verbose=0,
        policy_kwargs=policy_kwargs,
        gamma=1.0,
        clip_range=clip_range,
    )
    eval_ins = deepcopy(ins)
    eval_ins.generate = get_dummy_generator(ins, benchmark="la16")  # type: ignore
    eval_env = Monitor(
        MultiJobShopEnv(
            instance_generator=eval_ins,
            feature_observer_configs=feature_observer_configs,
        )
    )
    eval_callback = TrialEvalCallback(
        eval_env=eval_env,
        trial=trial,
        n_eval_episodes=5,
        eval_freq=20_000,
        deterministic=True,
    )

    nan_encountered = False
    try:
        model.learn(
            total_timesteps=100_000,
            callback=eval_callback,
        )
    except AssertionError as e:
        print(f"Trial {trial.number} failed: {e}")
        nan_encountered = True
    finally:
        model.env.close()
        eval_env.close()

    if nan_encountered:
        return float("nan")

    if eval_callback.is_pruned:
        raise optuna.TrialPruned()

    return eval_callback.last_mean_reward


if __name__ == "__main__":
    torch.set_num_threads(1)

    sampler = TPESampler()
    pruner = MedianPruner()

    study = optuna.create_study(
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        study_name="gnn_jssp",
        storage="sqlite:///db.sqlite3",
    )
    try:
        study.optimize(
            objective_function,
            n_trials=100,
            timeout=600,
            show_progress_bar=True,
            n_jobs=7,
        )
    except KeyboardInterrupt:
        print("Optimization interrupted. Exiting...")

    print("Number of finished trials:", len(study.trials))
    print("Best trial:")
    best_trial = study.best_trial
    print("  Value: ", best_trial.value)
    print("  Params: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")
    print("  User attrs: ")
    for key, value in best_trial.user_attrs.items():
        print(f"    {key}: {value}")

    # feature_observer_configs = [
    #     DispatcherObserverConfig(
    #         jssp_features.FeatureObserverType.IS_READY,
    #         kwargs={"feature_types": [FeatureType.JOBS]},
    #     ),
    #     DispatcherObserverConfig(
    #         jssp_features.FeatureObserverType.REMAINING_OPERATIONS,
    #         kwargs={"feature_types": [FeatureType.JOBS]},
    #     ),
    # ]
    # ins = GeneralInstanceGenerator(
    #     num_jobs=(5, 15),
    #     num_machines=(5, 15),
    #     allow_less_jobs_than_machines=True,
    #     machines_per_operation=1,
    # )
    # vec_env = make_vec_env(
    #     MultiJobShopEnv,
    #     n_envs=8,
    #     env_kwargs=dict(
    #         instance_generator=ins,
    #         feature_observer_configs=feature_observer_configs,
    #         use_padding=True,
    #     ),
    # )
    #
    # policy_kwargs = dict(
    #     normalize_images=False,
    #     features_extractor_class=get_feature_extractor(
    #         hidden_channels_gin=8,
    #         num_layers_gin=8,
    #         dropout_gin=0.25,
    #         gnn_pooling="add",
    #         num_layers_jobs_mlp=1,
    #         num_features_jobs_mlp=8,
    #     ),
    # )
    #
    # model = PPO(
    #     "MultiInputPolicy",
    #     vec_env,
    #     verbose=1,
    #     policy_kwargs=policy_kwargs,
    #     seed=7823,
    #     gamma=1.0,
    #     tensorboard_log="tensorboard_logs",
    # )
    # model.learn(total_timesteps=500_000, progress_bar=True)
    # model.save("multi_random_5_15_5_15")
