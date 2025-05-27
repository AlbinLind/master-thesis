import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from job_shop_lib import JobShopInstance, Schedule
from job_shop_lib.visualization.gantt import plot_gantt_chart
from tqdm import tqdm

from robust_jssp.file_helpers import find_saved_schedules, load_schedule


def get_job_sequences(schedule: Schedule) -> list[list[int]]:
    """Get the job sequences from the schedule."""
    job_sequences = []
    for machine_schedule in schedule.schedule:
        job_sequences.append([operation.job_id for operation in machine_schedule])
    return job_sequences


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
    initial_makespan = schedule.makespan()

    instance_dict = schedule.instance.to_dict()
    job_sequences = get_job_sequences(schedule)

    duration_matrices = rng.uniform(
        lower_duration,
        upper_duration,
        size=(n_simulations, *durations_matrix.shape),
    )
    duration_matrices[:,:,-1:] = 0
    job_matrices = (
        rng.uniform(0, 1, size=(n_simulations, *durations_matrix.shape)) < cut_off
    ).astype(bool)
    iterator = range(n_simulations)
    if n_simulations >= 5_000:
        iterator = tqdm(iterator, leave=False, position=1)

    for i in iterator:
        new_durations_matrix = durations_matrix.copy()
        new_durations_matrix += duration_matrices[i] * job_matrices[i]
        instance_dict["duration_matrix"] = new_durations_matrix.astype(int)
        new_instance = JobShopInstance.from_matrices(**instance_dict)
        new_schedule = Schedule.from_job_sequences(
            instance=new_instance, job_sequences=job_sequences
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
