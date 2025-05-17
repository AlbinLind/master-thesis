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
        CompositeFeatureObserver,
    )
    import job_shop_lib.dispatching.feature_observers as jssp_features
    from job_shop_lib import Operation, ScheduledOperation
    from enum import IntEnum
    import matplotlib.pyplot as plt
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.torch_layers import (
        BaseFeaturesExtractor,
        CombinedExtractor,
    )
    import torch.nn as nn
    import torch
    import numpy as np
    from copy import deepcopy
    from job_shop_lib.graphs import build_resource_task_graph
    from job_shop_lib import JobShopInstance
    from job_shop_lib.reinforcement_learning import ObservationDict
    from job_shop_lib.visualization.gantt import GanttChartCreator
    from typing import Any
    import optuna
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler

    return (
        Any,
        BaseFeaturesExtractor,
        Callable,
        CombinedExtractor,
        CompositeFeatureObserver,
        Dispatcher,
        DispatcherObserverConfig,
        EvalCallback,
        FeatureObserver,
        FeatureObserverConfig,
        FeatureObserverType,
        FeatureType,
        GanttChartCreator,
        GeneralInstanceGenerator,
        GraphUpdater,
        InstanceGenerator,
        IntEnum,
        JobShopGraph,
        JobShopInstance,
        MakespanReward,
        MedianPruner,
        Monitor,
        MultiJobShopGraphEnv,
        ObservationDict,
        Operation,
        PPO,
        RenderConfig,
        ResidualGraphUpdater,
        RewardObserver,
        ScheduledOperation,
        Sequence,
        SingleJobShopGraphEnv,
        TPESampler,
        build_disjunctive_graph,
        build_resource_task_graph,
        deepcopy,
        filter_dominated_operations,
        gym,
        jssp_features,
        load_benchmark_instance,
        make_vec_env,
        nn,
        np,
        optuna,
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
    Any,
    CompositeFeatureObserver,
    Dispatcher,
    DispatcherObserverConfig,
    DispatchingRule,
    FeatureObserver,
    FeatureObserverType,
    FeatureType,
    GanttChartCreator,
    GeneralInstanceGenerator,
    InstanceGenerator,
    JobShopInstance,
    MakespanReward,
    Operation,
    ScheduledOperation,
    build_disjunctive_graph,
    gym,
    load_benchmark_instance,
    np,
    operation_position,
    plt,
    processing_time,
    ratio_processing_to_total_work,
    release_time,
    total_work,
    work_in_queue,
):
    ft06 = load_benchmark_instance("ft06")
    ft06_graph = build_disjunctive_graph(ft06)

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

            self.action_space = gym.spaces.Discrete(n=len(DispatchingRule))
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
            obs[:local_max_jobs, 0] = self.composite_observer.features[
                FeatureType.JOBS
            ][:, 0]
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
                self.operations_per_job
                - self.composite_observer.features[FeatureType.JOBS][:, 2]
            ) / self.operations_per_job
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
                low=0.0, high=1.0, shape=(self.max_jobs, 7), dtype=float
            )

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
            else:
                next_instance = self.override_instance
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
                machine_busy_time[m_id] = sum(
                    op.operation.duration for op in m_scheduled
                )
            return np.mean(machine_busy_time / total_time)

        def makespan(self) -> float:
            return self.dispatcher.schedule.makespan()

        def render(self, render_mode: str | None = None) -> plt.Figure | None:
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

    env = JobShopEnv(
        GeneralInstanceGenerator(num_jobs=6, num_machines=6),
        override_instance=load_benchmark_instance("ft06"),
    )
    env.observation_space
    env.reset()[0]
    env.step(5)
    return (
        FinishTimeObserver,
        IdleTimeObserver,
        JobShopEnv,
        env,
        ft06,
        ft06_graph,
    )


@app.cell
def _(env, ft06):
    _done = False
    _obs, _ = env.reset(instance=ft06)
    print(env.observation_space)
    # while not _done:
    for i in range(36):
        _action = env.action_space.sample()
        _obs, _reward, _done, *_ = env.step(_action)

    env.render("human")
    return (i,)


@app.cell
def _(GeneralInstanceGenerator, JobShopEnv, make_vec_env):
    def get_generator(num_jobs: int = 6, num_machines: int = 6):
        return GeneralInstanceGenerator(
            num_jobs=num_jobs,
            num_machines=num_machines,
            allow_less_jobs_than_machines=True,
            machines_per_operation=1,
        )

    def get_env(num_jobs=6, num_machines=6, instance=None, n_envs: int = 8):
        ins = get_generator(num_jobs=num_jobs, num_machines=num_machines)
        vec_env = make_vec_env(
            JobShopEnv,
            n_envs=n_envs,
            env_kwargs=dict(generator=ins, override_instance=instance),
        )
        return vec_env

    return get_env, get_generator


@app.cell
def _(Any, EvalCallback, gym, optuna):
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

    return (TrialEvalCallback,)


@app.cell
def _(
    JobShopEnv,
    LSTMFeatureExtractor,
    Monitor,
    PPO,
    TrialEvalCallback,
    get_env,
    get_generator,
    load_benchmark_instance,
    n_jobs,
    n_machines,
    optuna,
):
    def objective(trial: optuna.Trial) -> float:
        # Policy Structure
        num_hidden_layers = trial.suggest_int("hidden_layers", 1, 4)
        num_channels = trial.suggest_int("channels", 32, 512)
        # Extractor Structure
        features_dim = trial.suggest_int("features_extractor_out_dim", 8, 128)
        hidden_dim = trial.suggest_int("hidden_dim", 8, 128)
        # PPO Parameters
        batch_size = trial.suggest_int("batch_size", 16, 128)
        gamma = trial.suggest_float("gamma", 0.9, 1.0)
        ent_coef = trial.suggest_float("entropy_coefficent", 0.0, 0.3)
        vf_coef = trial.suggest_float("value_function_coefficent", 0.2, 0.8)
        clip_range = trial.suggest_float("clip_range", 0.1, 0.5)
        clip_range_vf = trial.suggest_float("clip_range_value_function", 0.1, 0.5)
        gae_lambda = trial.suggest_float("gae_lambda", 0.8, 1.0)

        vec_env = get_env(num_jobs=n_jobs, num_machines=n_machines, n_envs=2)
        net_arch = [num_channels for _ in range(num_hidden_layers)]
        policy_kwargs = dict(
            net_arch=net_arch,
            ortho_init=False,
            features_extractor_class=LSTMFeatureExtractor,
            features_extractor_kwargs=dict(
                features_dim=features_dim,
                hidden_dim=hidden_dim,
            ),
        )
        model = PPO(
            "MlpPolicy",
            vec_env,
            clip_range_vf=clip_range_vf,
            clip_range=clip_range,
            vf_coef=vf_coef,
            ent_coef=ent_coef,
            gae_lambda=gae_lambda,
            gamma=gamma,
            policy_kwargs=policy_kwargs,
        )
        eval_env = Monitor(
            JobShopEnv(
                get_generator(num_jobs=n_jobs, num_machines=n_machines),
                override_instance=load_benchmark_instance("la01"),
            )
        )
        eval_callback = TrialEvalCallback(
            eval_env=eval_env, trial=trial, deterministic=True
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

    return (objective,)


@app.cell
def _(MedianPruner, TPESampler, objective, optuna, torch):
    torch.set_num_threads(1)

    sampler = TPESampler()
    pruner = MedianPruner()

    study = optuna.create_study(
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        study_name="transformer_jssp",
        storage="sqlite:///db.sqlite3",
    )
    try:
        study.optimize(
            objective,
            n_trials=100,
            show_progress_bar=True,
            n_jobs=3,
        )
    except KeyboardInterrupt:
        print("Optimization interrupted. Exiting...")

    print("Number of finished trials:", len(study.trials))
    print("Best trial:")
    best_trial = study.best_trial
    print("  Value: ", best_trial.value)
    print("  Params: ")
    for _key, _value in best_trial.params.items():
        print(f"    {_key}: {_value}")
    print("  User attrs: ")
    for _key, _value in best_trial.user_attrs.items():
        print(f"    {_key}: {_value}")
    return best_trial, pruner, sampler, study


@app.cell
def _(gym):
    from stable_baselines3.common.logger import Figure
    from stable_baselines3.common.callbacks import BaseCallback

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
                        action, _ = self.model.predict(obs, deterministic=True)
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

    return BaseCallback, Figure, TensorBoardEvalCallback


@app.cell
def _(
    BaseFeaturesExtractor,
    Callable,
    PPO,
    TensorBoardEvalCallback,
    get_env,
    gym,
    load_benchmark_instance,
    nn,
):
    from stable_baselines3.common.torch_layers import FlattenExtractor
    from stable_baselines3.dqn import DQN

    class DeepSetFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: gym.spaces.Box,
            features_dim: int = 64,
            hidden_dim: int = 64,
        ):
            # observation_space: (n, 7)
            super().__init__(observation_space, features_dim)
            input_dim = observation_space.shape[-1]

            self.phi = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.rho = nn.Sequential(nn.Linear(hidden_dim, features_dim), nn.ReLU())

        def forward(self, x):
            # x: (batch_size, n, 7)
            mask = (x.abs().sum(dim=-1, keepdim=True) != 0).float()  # mask padded rows
            phi_x = self.phi(x) * mask  # (batch, n, hidden_dim)
            pooled = phi_x.sum(dim=1)  # (batch, hidden_dim)
            return self.rho(pooled)

    policy_kwargs = dict(
        # net_arch=[94],
        features_extractor_class=DeepSetFeatureExtractor,
        # features_extractor_kwargs=dict(features_dim=32)
        share_features_extractor=False,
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

    def linear_scheduler(initial_value: float) -> Callable[[float], float]:
        def func(progress_remaining: float) -> float:
            return progress_remaining * initial_value

        return func

    model = PPO(
        "MlpPolicy",
        get_env(
            num_jobs=n_jobs,
            num_machines=n_machines,
            instance=load_benchmark_instance("la01"),
        ),
        verbose=1,
        policy_kwargs=policy_kwargs,
        batch_size=256,
        ent_coef=1.0,
        clip_range=10000.0,
        clip_range_vf=0.186,
        vf_coef=0.220,
        # gamma=0.9943,
        gamma=1.0,
        tensorboard_log="overfitting",
        gae_lambda=0.98,
        learning_rate=linear_scheduler(1e-3),
    )
    model.learn(total_timesteps=500_000, callback=eval_callback)
    # model.save("transformer_5_15_5_15")
    return (
        DQN,
        DeepSetFeatureExtractor,
        FlattenExtractor,
        eval_callback,
        linear_scheduler,
        model,
        n_jobs,
        n_machines,
        policy_kwargs,
    )


@app.cell(disabled=True)
def _(get_env, load_benchmark_instance, model, n_jobs, n_machines):
    fine_tuned_model = model
    _vec_env = get_env(
        num_jobs=n_jobs,
        num_machines=n_machines,
        instance=load_benchmark_instance("la01"),
    )
    fine_tuned_model.set_env(_vec_env)
    fine_tuned_model.learn(100_000)
    return (fine_tuned_model,)


@app.cell
def _(
    DispatchingRule,
    JobShopEnv,
    get_generator,
    load_benchmark_instance,
    model,
    n_jobs,
    n_machines,
    np,
    plt,
    torch,
):
    from collections import Counter

    _model = model
    to_do = load_benchmark_instance("la01")
    _env = JobShopEnv(
        get_generator(num_jobs=n_jobs, num_machines=n_machines), override_instance=to_do
    )
    _done = False
    _obs, _ = _env.reset(instance=to_do)
    _taken_actions = []
    while not _done:
        _new_obs, _ = _model.policy.obs_to_tensor(_obs)
        prob = _model.policy.get_distribution(_new_obs)
        prob = prob.distribution.logits[0] / prob.distribution.logits[0].sum()
        print(np.round(prob.cpu().detach().numpy(), 3))
        # Calculate entropy
        print(-torch.sum(prob * prob.log()))
        _action = _model.predict(_obs, deterministic=True)[0]
        _taken_actions.append(int(_action))
        _obs, _reward, _done, *_ = _env.step(_action)

    _action_dist = Counter(_taken_actions)
    plt.figure(figsize=(16, 7))
    plt.xticks(fontsize=8, rotation=45, rotation_mode="anchor", ha="right")
    for key in range(len(DispatchingRule)):
        plt.bar(DispatchingRule(key).name, _action_dist[key])

    _env.render_mode = "human"
    _env.render()
    return Counter, key, prob, to_do


if __name__ == "__main__":
    app.run()
