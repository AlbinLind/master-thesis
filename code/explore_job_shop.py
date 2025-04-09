import marimo

__generated_with = "0.11.16"
app = marimo.App(width="medium")


@app.cell
def _():
    from job_shop_lib.benchmarking import load_benchmark_instance

    ft06 = load_benchmark_instance("ft06")

    ft06
    return ft06, load_benchmark_instance


@app.cell
def _():
    import gymnasium as gym
    from job_shop_lib import JobShopInstance, Operation
    from job_shop_lib.dispatching import Dispatcher, UnscheduledOperationsObserver
    from enum import StrEnum, IntEnum
    from job_shop_lib.visualization.gantt import plot_gantt_chart
    from typing import Any, Iterable

    import numpy as np


    class RewardEnum(StrEnum):
        MAKESPAN = "makespan"


    class DispatchingRule(IntEnum):
        RANDOM = 0
        SHORTEST_PROCESSING_TIME = 1


    def _random(dispatcher: Dispatcher) -> Operation:
        available_operations = dispatcher.available_operations()
        idx = np.random.randint(0, len(available_operations))
        return available_operations[idx]


    def _shortest_processing_time(dispatcher: Dispatcher):
        available_operations = dispatcher.available_operations()
        return min(available_operations, key=lambda op: op.duration)


    class JobShopRL(gym.Env):
        def __init__(self, jssp_instance: JobShopInstance, reward_type: RewardEnum):
            self.instance = jssp_instance
            self.reward_type = reward_type

            self.dispatcher = Dispatcher(jssp_instance)

            self.observation_space = gym.spaces.Box(0, 1e3, shape=(2,))

            self.action_space = gym.spaces.Discrete(len(DispatchingRule))

        @property
        def observer(self) -> UnscheduledOperationsObserver:
            return self.dispatcher.create_or_get_observer(UnscheduledOperationsObserver)

        def _get_obs(self) -> dict[str, float]:
            return np.array(
                [
                    self.dispatcher.current_time(),
                    len(self.dispatcher.uncompleted_operations())
                ],
                dtype=np.float32
            )

        def _do_action(self, action: int) -> None:
            match action:
                case DispatchingRule.RANDOM:
                    operation = _random(self.dispatcher)
                case DispatchingRule.SHORTEST_PROCESSING_TIME:
                    operation = _shortest_processing_time(self.dispatcher)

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
        RewardEnum,
        StrEnum,
        UnscheduledOperationsObserver,
        gym,
        np,
        plot_gantt_chart,
    )


@app.cell
def _(RewardEnum, ft06, gym):
    import matplotlib.pyplot as plt

    env = gym.make("master_thesis/JSSP-v0", reward_type=RewardEnum.MAKESPAN, jssp_instance=ft06)
    obs, info = env.reset()
    is_done = False
    while not is_done:
        action = 1
        obs, reward, is_done, _, info = env.step(action)

    fig, _ = env.render()
    plt.show()
    return action, env, fig, info, is_done, obs, plt, reward


if __name__ == "__main__":
    app.run()
