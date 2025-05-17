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
    from job_shop_lib.generation import GeneralInstanceGenerator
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
        SHORTEST_PROCESSING_TIME = 0
        LONGEST_PROCESSING_TIME = 1
        MOST_WORK_IN_QUEUE = 2
        LEAST_WORK_IN_QUEUE = 3
        EARLIEST_OPERATION = 4
        # RANDOM = 5

    def _random(dispatcher: Dispatcher) -> Operation:
        available_operations = dispatcher.available_operations()
        idx = np.random.randint(0, len(available_operations))
        return available_operations[idx]

    def _processing_time(dispatcher: Dispatcher, take_max: bool = True) -> Operation:
        available_operations = dispatcher.available_operations()
        func_to_use = max if take_max else min
        return func_to_use(available_operations, key=lambda op: op.duration)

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
            key=lambda op: job_remaing_work[operation.job_id],
        )

    def _earliest_operation(dispatcher: Dispatcher) -> Operation:
        """Return the operation that is earliest in the job order. Ties are broken arbitrarly."""
        return min(dispatcher.available_operations(), key=lambda op: op.position_in_job)

    class JobShopRL(gym.Env):
        def __init__(
            self, jssp_instance: JobShopInstance | None, reward_type: RewardEnum
        ):
            if jssp_instance is None:
                self.instance = GeneralInstanceGenerator(
                    num_jobs=(6, 6), num_machines=6
                ).generate()
            else:
                self.instance = jssp_instance
            self.reward_type = reward_type

            self.dispatcher = Dispatcher(self.instance)

            self.n_jobs = self.instance.num_jobs
            self.n_operations = max([len(j) for j in self.instance.jobs])
            self.max_duration = max(
                [op.duration for jobs in self.instance.jobs for op in jobs]
            )

            self.shape = (self.n_jobs, self.n_operations)
            low = np.zeros((3, *self.shape))
            high = np.ones((3, *self.shape))
            high[0, :, :] = self.max_duration

            self.observation_space = gym.spaces.Box(
                low,
                high,
                shape=(3, self.n_jobs, self.n_operations),
            )

            self.action_space = gym.spaces.Discrete(len(DispatchingRule))
            self._path = None

        @property
        def observer(self) -> UnscheduledOperationsObserver:
            return self.dispatcher.create_or_get_observer(UnscheduledOperationsObserver)

        def _get_obs(self) -> dict[str, float]:
            # Processing time matrix
            # Boolean matrix of assigned job
            # Boolean matrix of completed jobs

            assigned_jobs = np.zeros(shape=self.shape)
            completed_jobs = np.zeros(shape=self.shape)
            current_time = self.dispatcher.current_time()
            for scheduled_op in self.dispatcher.scheduled_operations():
                job_id = scheduled_op.job_id
                op_id = scheduled_op.position_in_job
                assigned_jobs[job_id, op_id] = 1
                if scheduled_op.end_time <= current_time:
                    completed_jobs[job_id, op_id] = 1

            obs = np.array(
                [
                    self.dispatcher.instance.durations_matrix_array,
                    assigned_jobs,
                    completed_jobs,
                ],
                dtype=np.float32,
            )
            return obs

        def _do_action(self, action: int) -> None:
            match action:
                case DispatchingRule.RANDOM:
                    operation = _random(self.dispatcher)
                case DispatchingRule.SHORTEST_PROCESSING_TIME:
                    operation = _processing_time(self.dispatcher, take_max=False)
                case DispatchingRule.LONGEST_PROCESSING_TIME:
                    operation = _processing_time(self.dispatcher, take_max=True)
                case DispatchingRule.LEAST_WORK_IN_QUEUE:
                    operation = _work_in_queue(self.dispatcher, take_max=False)
                case DispatchingRule.MOST_WORK_IN_QUEUE:
                    operation = _work_in_queue(self.dispatcher, take_max=True)
                case DispatchingRule.EARLIEST_OPERATION:
                    operation = _earliest_operation(self.dispatcher)
                case _:
                    msg = f"Invalid action {action}"
                    raise ValueError(msg)

            self.dispatcher.dispatch(operation=operation)

        def _get_reward(self) -> float:
            # A higher score is better
            match self.reward_type:
                case RewardEnum.MAKESPAN:
                    if self._is_done():
                        return -(self.dispatcher.schedule.makespan() - 55.0) / 55.0
                    """Returns utilization percentage for each machine."""
                    total_time = max(
                        1, self.dispatcher.schedule.makespan()
                    )  # Avoid division by zero
                    machine_busy_time = np.zeros(self.instance.num_machines)

                    for m_id, m_schedule in enumerate(
                        self.dispatcher.schedule.schedule
                    ):
                        machine_busy_time[m_id] = sum(
                            op.operation.duration for op in m_schedule
                        )

                    return np.sum(machine_busy_time / total_time)
                    # else:
                    #    return 0.0

        def _is_done(self) -> bool:
            is_done = self.observer.num_unscheduled_operations == 0
            if is_done:
                self.save_schedule()
            return is_done

        def _get_info(self) -> dict[str, Any]:
            return {}

        def reset(self, seed: int | None = None, options: dict | None = None):
            super().reset(seed=seed)
            self.dispatcher.reset()

            obs = self._get_obs()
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
        GeneralInstanceGenerator,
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
def _(JobShopRL, RewardEnum, gym):
    import matplotlib.pyplot as plt

    env: JobShopRL = gym.make(
        "master_thesis/JSSP-v0", reward_type=RewardEnum.MAKESPAN, jssp_instance=None
    )
    obs_, info_ = env.reset()
    is_done_ = False
    while not is_done_:
        # action = np.random.randint(1,5)
        action_ = 4
        obs_, reward_, is_done_, _, info_ = env.step(action_)

    fig, _ = env.render()
    plt.show()
    return action_, env, fig, info_, is_done_, obs_, plt, reward_


@app.cell
def _(RewardEnum, nn, plt, torch):
    from stable_baselines3 import A2C
    from stable_baselines3.common.env_util import make_vec_env

    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class CustomCNN(BaseFeaturesExtractor):
        def __init__(self, observation_space, features_dim: int = 256):
            super().__init__(observation_space, features_dim)
            n_input_channels = observation_space.shape[0]
            self.cnn = nn.Sequential(
                nn.Conv2d(n_input_channels, 16, kernel_size=1), nn.ReLU(), nn.Flatten()
            )

            with torch.no_grad():
                n_flatten = self.cnn(
                    torch.as_tensor(observation_space.sample()[None]).float()
                ).shape[1]
            self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

        def forward(self, x):
            return self.linear(self.cnn(x))

    policy_kwargs = dict(normalize_images=False, features_extractor_class=CustomCNN)

    vec_env = make_vec_env(
        "master_thesis/JSSP-v0",
        n_envs=8,
        env_kwargs=dict(jssp_instance=None, reward_type=RewardEnum.MAKESPAN),
    )
    model = A2C(
        "CnnPolicy", vec_env, verbose=1, policy_kwargs=policy_kwargs, seed=14234
    )
    model.learn(total_timesteps=100_000)
    vec_env = model.get_env()
    obs = vec_env.reset()
    done = False
    for _ in range(35):
        action, _state = model.predict(obs, deterministic=True)
        print(action)
        obs, reward, done, info = vec_env.step(action)
    vec_env.render_mode = "human"
    vec_env.render()
    plt.show()
    return (
        A2C,
        BaseFeaturesExtractor,
        CustomCNN,
        action,
        done,
        info,
        make_vec_env,
        model,
        obs,
        policy_kwargs,
        reward,
        vec_env,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""# Simulation""")
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(Path, Schedule, json, np):
    def simulate(
        file: Path, lower_duration: np.typing.NDArray, upper_duration: np.typing.NDArray
    ) -> tuple[np.typing.NDArray, float]:
        assert lower_duration.shape == upper_duration.shape
        rng = np.random.default_rng()
        makespans = []
        schedule_dict = json.loads(file.read_text())
        duration_matrix = np.array(
            schedule_dict["instance"]["duration_matrix"], dtype=float
        )
        assert duration_matrix.shape == lower_duration.shape
        initial_makespan = Schedule.from_dict(**schedule_dict).makespan()
        print(f"{initial_makespan=}")
        for _ in range(400):
            new_duration_matrix = duration_matrix.copy()
            random_durations = rng.uniform(lower_duration, upper_duration + 1)
            new_duration_matrix += random_durations
            schedule_dict["instance"]["duration_matrix"] = new_duration_matrix

            schedule = Schedule.from_dict(**schedule_dict)
            makespans.append(schedule.makespan())
        print(
            f"average={np.mean(makespans)}, min={np.min(makespans)}, max={np.max(makespans)}"
        )
        return np.array(makespans), initial_makespan

    def robustness_measure(
        makespans: np.typing.NDArray, initial_makespan, alpha: float = 0.95
    ) -> float:
        return np.quantile((makespans - initial_makespan) / initial_makespan, alpha)

    return robustness_measure, simulate


@app.cell
def _(Path, __file__, ft06, robustness_measure, simulate):
    path = Path(__file__).parent / "ft06" / "debug.json"

    duration_matrix = ft06.durations_matrix_array

    alpha = 0.3

    lower = -duration_matrix * alpha
    upper = duration_matrix * alpha

    sim_makespans, initial_makespan = simulate(path, lower, upper)
    robustness = robustness_measure(sim_makespans, initial_makespan, alpha=0.95)
    print(f"{robustness=}")
    return (
        alpha,
        duration_matrix,
        initial_makespan,
        lower,
        path,
        robustness,
        sim_makespans,
        upper,
    )


@app.cell
def _():
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from itertools import count
    import math
    import random

    return F, count, math, nn, optim, random, torch


@app.cell
def _(
    DispatchingRule,
    F,
    Transition,
    deque,
    env,
    nn,
    np,
    optim,
    plt,
    random,
    torch,
):
    def _():
        def select_action(state, policy_net, epsilon, n_actions):
            if random.random() < epsilon:
                return torch.tensor([[random.randrange(n_actions)]], dtype=torch.long)
            with torch.no_grad():
                return policy_net(state).argmax(dim=1, keepdim=True)

        def optimize_model(
            policy_net: nn.Module, target_net, memory, optimizer, batch_size, gamma
        ):
            if len(memory) < batch_size:
                return
            transitions = memory.sample(batch_size)
            batch = Transition(*zip(*transitions))

            state_batch = torch.cat(batch.state)
            action_batch = torch.cat(batch.action)
            reward_batch = torch.cat(batch.reward)
            next_state_batch = torch.cat(batch.next_state)

            q_values = policy_net(state_batch).gather(1, action_batch)

            next_q_values = target_net(next_state_batch).max(1)[0].detach()

            expected_q_values = reward_batch.squeeze() + gamma * next_q_values

            loss = F.mse_loss(q_values.squeeze(), expected_q_values)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        class ReplayMemory(object):
            def __init__(self, capacity):
                self.memory = deque([], maxlen=capacity)

            def push(self, *args):
                """Save a transition"""
                self.memory.append(Transition(*args))

            def sample(self, batch_size):
                return random.sample(self.memory, batch_size)

            def __len__(self):
                return len(self.memory)

        class DQN(nn.Module):
            def __init__(self, input_channels, input_height, input_width, n_actions):
                super(DQN, self).__init__()
                self.conv = nn.Conv2d(
                    in_channels=input_channels, out_channels=8, kernel_size=(1, 1)
                )
                self.flattened_size = 8 * input_height * input_width

                self.fc = nn.Linear(self.flattened_size, 100)
                self.out = nn.Linear(100, n_actions)

            # Called with either one element to determine next action, or a batch
            # during optimization. Returns tensor([[left0exp,right0exp]...]).
            def forward(self, x):
                x = self.conv(x)
                x = F.relu(x)
                x = x.view(x.size(0), -1)  # Flatten
                x = self.fc(x)
                x = F.relu(x)
                x = self.out(x)
                return x

        n_actions = len(DispatchingRule)
        obs_shape = env.observation_space.shape
        input_channels, input_height, input_width = obs_shape
        device = torch.device("cpu")

        policy_net = DQN(input_channels, input_height, input_width, n_actions).to(
            device
        )
        target_net = DQN(input_channels, input_height, input_width, n_actions).to(
            device
        )
        target_net.load_state_dict(policy_net.state_dict())
        target_net.eval()

        optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
        memory = ReplayMemory(10000)

        num_episodes = 500
        num_epochs = 5
        batch_size = 64
        gamma = 0.99
        epsilon_start = 1.0
        epsilon_end = 0.05
        epsilon_decay = 500

        for epoch in range(num_epochs):
            print("=" * 20, f"Epoch {epoch:2}", "=" * 20)
            for episode in range(num_episodes):
                obs, _ = env.reset()
                state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(
                    0
                )  # Add batch and channel dims

                epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(
                    -1.0 * episode / epsilon_decay
                )

                total_reward = 0
                done = False

                while not done:
                    action = select_action(state, policy_net, epsilon, n_actions)
                    next_obs, reward, terminated, truncated, _ = env.step(action.item())
                    done = terminated or truncated

                    next_state = torch.tensor(
                        next_obs, dtype=torch.float32, device=device
                    ).unsqueeze(0)

                    reward_tensor = torch.tensor(
                        [[reward]], dtype=torch.float32, device=device
                    )
                    memory.push(state, action, next_state, reward_tensor)
                    state = next_state
                    total_reward += reward

                    optimize_model(
                        policy_net, target_net, memory, optimizer, batch_size, gamma
                    )

                if episode % 10 == 0:
                    target_net.load_state_dict(policy_net.state_dict())
                    print(
                        f"Episode {episode}, Total Reward: {total_reward}, Makespan: {reward}"
                    )
        s, _ = env.reset()
        s = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(
            0
        )  # Add batch and channel dims

        completed = False

        while not completed:
            a = select_action(s, policy_net, 0.0, n_actions)
            print(DispatchingRule(int(a[0][0])).name)
            next_s, r, t, _, _ = env.step(a.item())
            completed = t

            next_s = torch.tensor(next_s, dtype=torch.float32, device=device).unsqueeze(
                0
            )

            r_tensor = torch.tensor([[r]], dtype=torch.float32, device=device)
            memory.push(r, a, next_s, r_tensor)
            s = next_s

        env.render()
        plt.show()

    return


if __name__ == "__main__":
    app.run()
