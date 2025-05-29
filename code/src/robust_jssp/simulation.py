from collections import deque
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import override

from job_shop_lib.dispatching import Dispatcher
from job_shop_lib.exceptions import ValidationError
import matplotlib.pyplot as plt
import numpy as np
from job_shop_lib import JobShopInstance, Operation, Schedule, ScheduledOperation
from tqdm import tqdm

from robust_jssp.file_helpers import find_saved_schedules, load_schedule


def get_job_sequences(schedule: Schedule) -> list[list[int]]:
    """Get the job sequences from the schedule."""
    job_sequences = []
    for machine_schedule in schedule.schedule:
        job_sequences.append([operation.job_id for operation in machine_schedule])
    return job_sequences


class CustomDispatcher(Dispatcher):
    """Custom dispatcher to handle job sequences."""

    def __init__(
        self,
        instance: JobShopInstance,
        ready_operations_filter: None = None,
        start_times: dict[int, int] | None = None,
    ):
        super().__init__(
            instance=instance, ready_operations_filter=ready_operations_filter
        )
        assert start_times is not None
        self.start_times = start_times

    @override
    def dispatch(self, operation: Operation, machine_id: int | None = None) -> None:
        if not self.is_operation_ready(operation):
            raise ValueError(f"Operation {operation} is not ready to be dispatched.")
        if machine_id is None:
            machine_id = operation.machine_id

        start_time = self.start_time(operation, machine_id)
        start_time = max(
            start_time, self.start_times[operation.operation_id]
        )
        scheduled_operation = ScheduledOperation(
            operation=operation,
            start_time=start_time,
            machine_id=machine_id,
        )
        self.schedule.add(scheduled_operation=scheduled_operation)
        self._update_tracking_attributes(scheduled_operation)


class CustomSchedule(Schedule):
    @staticmethod
    @override
    def from_job_sequences(
        instance: JobShopInstance,
        job_sequences: list[list[int]],
        start_times: dict[int, int],
    ) -> Schedule:
        dispatcher = CustomDispatcher(instance, start_times=start_times)
        dispatcher.reset()
        raw_solution_deques = [deque(job_ids) for job_ids in job_sequences]

        while any(job_seq for job_seq in raw_solution_deques):
            at_least_one_operation_scheduled = False
            for machine_id, job_ids in enumerate(raw_solution_deques):
                if not job_ids:
                    continue
                job_id = job_ids[0]
                operation_index = dispatcher.job_next_operation_index[job_id]
                operation = instance.jobs[job_id][operation_index]
                is_ready = dispatcher.is_operation_ready(operation)
                if is_ready and machine_id in operation.machines:
                    dispatcher.dispatch(operation, machine_id)
                    job_ids.popleft()
                    at_least_one_operation_scheduled = True

            if not at_least_one_operation_scheduled:
                raise ValidationError(
                    "Invalid job sequences. No valid operation to schedule."
                )
        return dispatcher.schedule


def simulate(
    schedule: Schedule,
    lower_duration: np.ndarray,
    upper_duration: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    n_simulations: int = 1_000,
    cut_off: float = 0.1,
) -> tuple[np.ndarray, float]:
    """Simulate the schedule with random durations."""
    if rng is None:
        rng = np.random.default_rng()
    assert lower_duration.shape == upper_duration.shape
    durations_matrix = schedule.instance.durations_matrix_array
    assert lower_duration.shape == durations_matrix.shape

    makespans = []
    initial_makespan = schedule.metadata["makespan"]

    instance_dict = schedule.instance.to_dict()
    job_sequences = get_job_sequences(schedule)

    duration_matrices = rng.uniform(
        lower_duration,
        upper_duration,
        size=(n_simulations, *durations_matrix.shape),
    )
    duration_matrices[:, :, -1:] = 0
    job_matrices = (
        rng.uniform(0, 1, size=(n_simulations, *durations_matrix.shape)) < cut_off
    ).astype(bool)
    iterator = range(n_simulations)
    if n_simulations >= 5_000:
        iterator = tqdm(iterator, leave=False, position=1)

    schedule_class_to_use = Schedule
    kwargs = {}

    start_times = schedule.metadata.get("start_times")
    if start_times is not None:
        start_times = {int(k): int(v) for k, v in start_times.items()}
        schedule_class_to_use = CustomSchedule
        kwargs["start_times"] = start_times

    for i in iterator:
        new_durations_matrix = durations_matrix.copy()
        new_durations_matrix += duration_matrices[i] * job_matrices[i]
        instance_dict["duration_matrix"] = new_durations_matrix.astype(int)
        new_instance = JobShopInstance.from_matrices(**instance_dict)
        new_schedule = schedule_class_to_use.from_job_sequences(
            instance=new_instance, job_sequences=job_sequences, **kwargs
        )
        makespans.append(new_schedule.makespan())

    plt.show()
    return np.array(makespans), initial_makespan


def robustness_measure(
    makespans: np.ndarray, initial_makespan: float, *, alpha: float = 0.95
) -> float:
    """Calculate the robustness measure of the schedule."""
    makespans_diff = makespans - initial_makespan
    makespans_ratio = makespans_diff / initial_makespan
    return np.quantile(makespans_ratio, alpha).astype(float)


def process_sub_folder(
    folder: Path,
    position: int,
    *,
    rho_lower: float,
    rho_upper: float,
    alpha: float,
    limit: int,
    n_simulations: int,
    cut_off: float,
):
    """Process the sub-folder and gather robustness scores."""
    assert folder.exists()
    instance_schedule_paths = find_saved_schedules(
        folder,
        limit=limit,
        iter_over_dir=False,
    )
    assert len(instance_schedule_paths) > 0
    assert len(instance_schedule_paths) <= limit

    _first_schedule = load_schedule(instance_schedule_paths[0])
    lower_duration = deepcopy(
        _first_schedule.instance.durations_matrix_array * rho_lower
    )
    upper_duration = deepcopy(
        _first_schedule.instance.durations_matrix_array * rho_upper
    )

    for schedule_path in tqdm(
        instance_schedule_paths,
        position=position % 8 + 1,
        desc=f"Processing {folder.name}",
        leave=False,
    ):
        # for schedule_path in instance_schedule_paths:
        schedule = load_schedule(schedule_path)
        if schedule.metadata.get("robustness_score") is not None:
            continue
        robustness_score = robustness_measure(
            *simulate(
                schedule,
                lower_duration,
                upper_duration,
                n_simulations=n_simulations,
                cut_off=cut_off,
            ),
            alpha=alpha,
        )
        schedule.metadata["robustness_score"] = robustness_score
        with schedule_path.open("w") as f:
            json.dump(schedule.to_dict(), f, indent=4)


def process_parallel(
    instance: str,
    base_path: Path,
    rho_lower: float,
    rho_upper: float,
    alpha: float,
    limit: int,
    n_simulations: int,
    cut_off: float,
):
    schedule_base_path = base_path / f"saved_schedules/{instance}/"
    assert schedule_base_path.exists()
    subfolders = [f for f in schedule_base_path.iterdir() if f.is_dir()]
    with ProcessPoolExecutor() as executor:
        # list(executor.map(process_sub_folder, subfolders, range(len(subfolders))))
        funct_to_run = partial(
            process_sub_folder,
            rho_upper=rho_upper,
            rho_lower=rho_lower,
            alpha=alpha,
            limit=limit,
            n_simulations=n_simulations,
            cut_off=cut_off,
        )
        list(
            tqdm(
                executor.map(funct_to_run, subfolders, range(len(subfolders))),
                total=len(subfolders),
                desc="Processing folders",
                position=0,
                leave=True,
            )
        )


if __name__ == "__main__":
    instance = "ft10"
    # gather_robustness_scores(instance, limit=100000)
    # process_parallel(instance)
    with open(f"robust_schedule_{instance}.json", "r") as f:
        schedule_dict = json.load(f)
    schedule = Schedule.from_dict(**schedule_dict)
    lower_duration = schedule.instance.durations_matrix_array * -0.1
    upper_duration = schedule.instance.durations_matrix_array * 2.0

    makespans, initial_makespan = simulate(
        schedule,
        lower_duration,
        upper_duration,
        n_simulations=100_000,
    )
    robustness_score = robustness_measure(makespans, initial_makespan)
    print(f"Robustness score: {robustness_score}")
