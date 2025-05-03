import bisect
import datetime
import json
import pickle
import uuid
from pathlib import Path
from typing import Any, override

import gymnasium as gym
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from job_shop_lib import Operation, Schedule, ScheduledOperation
from job_shop_lib.benchmarking import load_benchmark_instance
from job_shop_lib.dispatching import (
    Dispatcher,
)
from job_shop_lib.graphs import (
    NodeType,
    build_solved_disjunctive_graph,
)
from job_shop_lib.visualization.gantt import GanttChartCreator
from sb3_contrib import MaskablePPO
from sklearn.pipeline import Pipeline
from stable_baselines3.common.env_util import make_vec_env

import warnings


def get_free_slack(
    schedule: Schedule, divide_with_duration: bool = False
) -> list[float]:
    """Returns the total float time (or slack time) of each operation in the schedule."""
    slack_times = [0.0 for _ in range(schedule.instance.num_operations)]
    for machine_seq in schedule.schedule:
        for idx, op in enumerate(machine_seq):
            op: ScheduledOperation
            min_slack = np.inf
            job_ops = schedule.instance.jobs[op.job_id]
            if op.position_in_job < len(job_ops) - 1:
                next_op = job_ops[op.position_in_job + 1]
                filtered_ops = [
                    j_op
                    for j_op in schedule.schedule[next_op.machine_id]
                    if j_op.operation.job_id == op.job_id
                ]
                if len(filtered_ops) == 0:
                    continue
                next_scheduled_op = filtered_ops[0]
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


def average_free_slack(schedule: Schedule) -> np.float64:
    slack_times = get_free_slack(schedule)
    return np.mean(slack_times)


def average_ratio(schedule: Schedule) -> np.float64:
    slack_times = get_free_slack(schedule, divide_with_duration=True)
    return np.mean(slack_times)


def get_average_float_index(schedule: Schedule) -> np.float64:
    slack_times = get_free_slack(schedule)
    float_index = []
    makespan = schedule.makespan()
    for job_list in schedule.instance.jobs:
        for op in job_list:
            if op.operation_id not in slack_times:
                continue
            op: Operation
            fi = (
                0.5 * (1 - op.duration / makespan)
                + 0.5 * slack_times[op.operation_id] / op.duration
            )
            float_index.append(fi)
    return np.mean(float_index)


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


class RobustJssEnv(gym.Env):
    save_path_base = Path(__file__).parent.parent.parent / "saved_schedules"

    def __init__(self, instance_name: str, save_finished_schedules: bool = False, base_path: Path | None = None):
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
        if base_path is not None:
            RobustJssEnv.save_path_base = base_path / "saved_schedules"
        self.jobs = 0
        self.machines = 0
        self.max_time_op = 0
        self.max_time_jobs = 0
        self.nb_legal_actions = 0
        self.nb_machine_legal = 0
        # initial values for variables used for solving (to reinitialize when reset() is called)
        self.solution = np.zeros((self.jobs, self.machines), dtype=int)
        self.last_solution = np.zeros((self.jobs, self.machines), dtype=int)
        self.last_time_step = float("inf")
        self.current_time_step = float("inf")
        self.next_time_step = list()
        self.next_jobs = list()
        self.legal_actions = np.zeros(self.jobs, dtype=bool)
        self.time_until_available_machine = np.zeros(self.machines, dtype=int)
        self.time_until_finish_current_op_jobs = np.zeros(self.jobs, dtype=int)
        self.todo_time_step_job = np.zeros(self.jobs, dtype=int)
        self.total_perform_op_time_jobs = np.zeros(self.jobs, dtype=int)
        self.needed_machine_jobs = np.zeros(self.jobs, dtype=int)
        self.total_idle_time_jobs = np.zeros(self.jobs, dtype=int)
        self.idle_time_jobs_last_op = np.zeros(self.jobs, dtype=int)
        self.state = np.zeros((self.jobs, 7), dtype=float)
        self.illegal_actions = np.zeros((self.machines, self.jobs), dtype=bool)
        self.action_illegal_no_op = np.zeros(self.jobs, dtype=bool)
        self.machine_legal = np.zeros(self.machines, dtype=bool)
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
            low=0.0, high=1.0, shape=(self.jobs, 7), dtype=np.float64
        )
        self.last_pred = 0

    def _get_current_state_representation(self):
        self.state[:, 0] = self.legal_actions[:-1]
        return self.state

    def get_legal_actions(self):
        return self.legal_actions[: self.jobs]

    @override
    def reset(self, seed: int | None = None, options: dict | None = None):  # type: ignore[override]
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
                                current_time_step_non_final = self.todo_time_step_job[
                                    job
                                ]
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
                self.current_time_step + self.max_time_op for _ in range(self.machines)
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
                    max_horizon = max(max_horizon, max_horizon_machine[machine_needed])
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
                            time_step < self.machines - 1 and max_horizon > time_needed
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
                            time_step < self.machines - 1 and max_horizon > time_needed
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

        surrogate_measures = np.array(
            list(self._get_surrogate_measures().values())
        ).reshape(1, -1)
        warnings.filterwarnings("ignore", category=UserWarning)
        pred = self.reward_model.predict(surrogate_measures)
        scaled_pred = pred[0] / 100.0
        # scaled_pred = np.clip(pred[0] / 100.0, 0.0, 1.0)
        diff = scaled_pred - self.last_pred
        # if self.last_pred > 0:
        #     diff /= self.last_pred
        # self.last_pred = scaled_pred

        # we then need to scale the reward
        # scaled_reward = self._reward_scaler(reward)
        scaled_reward = -diff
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
                    self.state[job][6] = self.total_idle_time_jobs[job] / self.sum_op
                    self.idle_time_jobs_last_op[job] = difference - was_left_time
                    self.state[job][5] = self.idle_time_jobs_last_op[job] / self.sum_op
                    self.todo_time_step_job[job] += 1
                    self.state[job][2] = self.todo_time_step_job[job] / self.machines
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

    def _get_surrogate_measures(self) -> dict[str, float]:
        graph = build_solved_disjunctive_graph(self.dispatcher.schedule).graph
        avg_total_slack = (
            compute_total_float(graph) / self.dispatcher.instance.num_operations
        )
        avg_free_slack = average_free_slack(self.dispatcher.schedule)
        avg_ratio = average_ratio(self.dispatcher.schedule)
        avg_fi = get_average_float_index(self.dispatcher.schedule)
        return {
            "avg_total_slack": avg_total_slack,
            "avg_free_slack": float(avg_free_slack),
            "avg_ratio": float(avg_ratio),
            "avg_fi": float(avg_fi),
        }

    @property
    def reward_model(self) -> Pipeline:
        if not hasattr(self, "_reward_model"):
            with open(self.save_path_base.parent / f"models/lr_model_{self.instance.name}.pkl", "rb") as f:
                self._reward_model = pickle.load(f)
        return self._reward_model

    def _add_surrogate_measures(self):
        graph = build_solved_disjunctive_graph(self.dispatcher.schedule).graph
        avg_total_slack = (
            compute_total_float(graph) / self.dispatcher.instance.num_operations
        )
        avg_free_slack = average_free_slack(self.dispatcher.schedule)
        avg_ratio = average_ratio(self.dispatcher.schedule)
        avg_fi = get_average_float_index(self.dispatcher.schedule)

        self.dispatcher.schedule.metadata["avg_total_slack"] = avg_total_slack
        self.dispatcher.schedule.metadata["avg_free_slack"] = avg_free_slack
        self.dispatcher.schedule.metadata["avg_ratio"] = avg_ratio
        self.dispatcher.schedule.metadata["avg_fi"] = avg_fi

    def _is_done(self):
        if self.nb_legal_actions == 0:
            self.last_time_step = self.current_time_step
            self.last_solution = self.solution
            self._add_surrogate_measures()
            to_save = self.dispatcher.schedule.to_dict()
            RobustJssEnv.save_path_base.mkdir(parents=True, exist_ok=True)
            save_name = str(uuid.uuid4()) + ".json"
            save_path = (
                RobustJssEnv.save_path_base
                / self.dispatcher.instance.name
                / save_name[:2]
                / save_name[2:]
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(to_save, f, indent=4)
            return True
        return False

    def render(self, render_mode: str | None = None) -> Any:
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
        elif render_mode == "save_video":
            self.gantt_chart_creator.create_video()
        elif render_mode == "save_gif":
            self.gantt_chart_creator.create_gif()
        elif render_mode == "figure":
            return self.gantt_chart_creator.plot_gantt_chart()

    def action_masks(self):
        return self.get_legal_actions()


if __name__ == "__main__":
    gym.register("master_thesis/JssEnvRobust-v1", entry_point=RobustJssEnv)
    eval = "la01"
    policy_kwargs = dict(net_arch=[319, 319])
    new_model = MaskablePPO(
        "MlpPolicy",
        make_vec_env(
            "master_thesis/JssEnvRobust-v1",
            env_kwargs=dict(instance_name=eval),
            n_envs=8,
        ),
        verbose=1,
        policy_kwargs=policy_kwargs,
        gamma=1.0,
        learning_rate=2e-5,
        n_epochs=12,
        clip_range=0.541,
        clip_range_vf=0.541,
    )
    new_model.learn(total_timesteps=150_000)
    new_model.save(f"models/{eval}_robust_model")
    new_model = MaskablePPO.load(
        f"models/{eval}_robust_model",
        env=make_vec_env(
            "master_thesis/JssEnvRobust-v1",
            env_kwargs=dict(instance_name=eval),
            n_envs=8,
        ),
    )
    env = gym.make("master_thesis/JssEnvRobust-v1", instance_name=eval)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = new_model.predict(
            obs, deterministic=True, action_masks=env.unwrapped.action_masks()
        )
        obs, reward, done, _, _ = env.step(action)
    env.unwrapped.render("human")
    with open(f"robust_schedule_{eval}.json", "w") as f:
        json.dump(env.unwrapped.dispatcher.schedule.to_dict(), f)
    plt.show()
