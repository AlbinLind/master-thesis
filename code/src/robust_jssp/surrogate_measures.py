import networkx as nx
from job_shop_lib.graphs import NodeType
import numpy as np
from job_shop_lib import Operation, Schedule, ScheduledOperation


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
