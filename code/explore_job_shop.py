import marimo

__generated_with = "0.11.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from job_shop_lib.benchmarking import load_benchmark_instance
    import json

    ft06 = load_benchmark_instance("ft06")

    ft06
    return ft06, json, load_benchmark_instance


@app.cell
def _(__file__, json):
    import gymnasium as gym
    from job_shop_lib import JobShopInstance, Operation, Schedule
    from job_shop_lib.dispatching import Dispatcher, UnscheduledOperationsObserver
    from enum import StrEnum, IntEnum
    from job_shop_lib.visualization.gantt import plot_gantt_chart
    from typing import Any, Iterable

    import numpy as np
    import uuid
    from pathlib import Path


    class RewardEnum(StrEnum):
        MAKESPAN = "makespan"


    class DispatchingRule(IntEnum):
        RANDOM = 0
        SHORTEST_PROCESSING_TIME = 1
        MOST_WORK_IN_QUEUE = 2
        LEAST_WORK_IN_QUEUE = 3
        EARLIEST_OPERATION = 4


    def _random(dispatcher: Dispatcher) -> Operation:
        available_operations = dispatcher.available_operations()
        idx = np.random.randint(0, len(available_operations))
        return available_operations[idx]


    def _shortest_processing_time(dispatcher: Dispatcher) -> Operation:
        available_operations = dispatcher.available_operations()
        return min(available_operations, key=lambda op: op.duration)

    def _work_in_queue(dispatcher: Dispatcher, take_max: bool = True) -> Operation:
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
            key=lambda op: job_remaing_work[operation.job_id]
        )

    def _earliest_operation(dispatcher: Dispatcher) -> Operation:
        """Return the operation that is earliest in the job order. Ties are broken arbitrarly."""
        return min(
            dispatcher.available_operations(),
            key=lambda op: op.position_in_job
        )
    


    class JobShopRL(gym.Env):
        def __init__(self, jssp_instance: JobShopInstance, reward_type: RewardEnum):
            self.instance = jssp_instance
            self.reward_type = reward_type

            self.dispatcher = Dispatcher(jssp_instance)

            self.observation_space = gym.spaces.Box(0, 1e3, shape=(2,))

            self.action_space = gym.spaces.Discrete(len(DispatchingRule))
            self._path = None

        @property
        def observer(self) -> UnscheduledOperationsObserver:
            return self.dispatcher.create_or_get_observer(UnscheduledOperationsObserver)

        def _get_obs(self) -> dict[str, float]:
            return np.array(
                [self.dispatcher.current_time(), len(self.dispatcher.uncompleted_operations())],
                dtype=np.float32,
            )

        def _do_action(self, action: int) -> None:
            assert action in range(len(DispatchingRule))
            match action:
                case DispatchingRule.RANDOM:
                    operation = _random(self.dispatcher)
                case DispatchingRule.SHORTEST_PROCESSING_TIME:
                    operation = _shortest_processing_time(self.dispatcher)
                case DispatchingRule.LEAST_WORK_IN_QUEUE:
                    operation = _work_in_queue(self.dispatcher, take_max=False)
                case DispatchingRule.MOST_WORK_IN_QUEUE:
                    operation = _work_in_queue(self.dispatcher, take_max=True)
                case DispatchingRule.EARLIEST_OPERATION:
                    operation = _earliest_operation(self.dispatcher)

            self.dispatcher.dispatch(operation=operation)

        def _get_reward(self) -> float:
            match self.reward_type:
                case RewardEnum.MAKESPAN:
                    return self.dispatcher.schedule.makespan()

        def _is_done(self) -> bool:
            return self.observer.num_unscheduled_operations == 0

        def _get_info(self) -> dict[str, Any]:
            return {}

        def reset(self, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            self.dispatcher.reset()

            obs = self._get_obs()
            print(obs)
            return obs, self._get_info()

        def step(self, action: int):
            # Do action
            self._do_action(action)

            # Get the reward
            reward = self._get_reward()

            terminated = self._is_done()

            # Get the next observation
            obs = self._get_obs()

            return obs, reward, terminated, False, self._get_info()

        def render(self):
            return plot_gantt_chart(self.dispatcher.schedule)

        @property
        def path_to_save_to(self) -> Path:
            if self._path is None:
                self._path = Path(__file__).parent / self.instance.name
                self._path.mkdir(exist_ok=True, parents=True)
            return self._path

        def save_schedule(self):
            path = self.path_to_save_to / (str(uuid.uuid4()) + ".json")
            path = self.path_to_save_to / "debug.json"
            path.write_text(json.dumps(self.dispatcher.schedule.to_dict()))


    gym.register(id="master_thesis/JSSP-v0", entry_point=JobShopRL)
    return (
        Any,
        Dispatcher,
        DispatchingRule,
        IntEnum,
        Iterable,
        JobShopInstance,
        JobShopRL,
        Operation,
        Path,
        RewardEnum,
        Schedule,
        StrEnum,
        UnscheduledOperationsObserver,
        gym,
        np,
        plot_gantt_chart,
        uuid,
    )


@app.cell
def _(JobShopRL, RewardEnum, ft06, gym, np):
    import matplotlib.pyplot as plt

    env: JobShopRL = gym.make(
        "master_thesis/JSSP-v0", reward_type=RewardEnum.MAKESPAN, jssp_instance=ft06
    )
    obs, info = env.reset()
    is_done = False
    while not is_done:
        action = np.random.randint(4)
        obs, reward, is_done, _, info = env.step(action)

    fig, _ = env.render()
    plt.show()
    return action, env, fig, info, is_done, obs, plt, reward


@app.cell
def _(env):
    env.unwrapped.save_schedule()
    return


@app.cell
def _(Path, Schedule, json, np, plot_gantt_chart, plt):
    def simulate(file: Path, lower_duration: np.typing.NDArray, upper_duration: np.typing.NDArray):
        assert lower_duration.shape == upper_duration.shape
        rng = np.random.default_rng()
        schedule_dict = json.loads(file.read_text())
        duration_matrix = np.array(schedule_dict["instance"]["duration_matrix"], dtype=int)
        assert duration_matrix.shape == lower_duration.shape
        random_durations = rng.integers(lower_duration, upper_duration + 1)
        duration_matrix += random_durations
        schedule_dict["instance"]["duration_matrix"] = duration_matrix

        schedule = Schedule.from_dict(**schedule_dict)
        print(schedule.makespan())
        plot_gantt_chart(schedule)
        plt.show()
    return (simulate,)


@app.cell
def _(Path, __file__, ft06, simulate):
    path = Path(__file__).parent / "ft06" / "debug.json"

    duration_matrix = ft06.durations_matrix_array

    alpha = 0.05

    lower = -duration_matrix * alpha
    upper = duration_matrix * alpha

    simulate(path, lower, upper)
    return alpha, duration_matrix, lower, path, upper


if __name__ == "__main__":
    app.run()
