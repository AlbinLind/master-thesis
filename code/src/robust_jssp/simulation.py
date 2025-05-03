import itertools
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Generator

import numpy as np
from job_shop_lib import JobShopInstance, Schedule
from tqdm import tqdm


def load_schedule(path: Path) -> Schedule:
    """Load the schedule from a file."""
    assert path.suffix == ".json"
    with path.open("r") as f:
        data = json.load(f)
    schedule = Schedule.from_dict(**data)
    return schedule


def find_saved_schedules(
    instance_saved_schedule_path: Path, *, limit: int = 10, iter_over_dir: bool = True
) -> list[Path]:
    """Find all saved schedules in the given directory.

    The path should be the base path of the saved schedule
    """
    if not instance_saved_schedule_path.exists():
        return []
    schedule_paths = []
    for folder in instance_saved_schedule_path.iterdir():
        if len(schedule_paths) >= limit:
            break
        if not folder.is_dir() and iter_over_dir:
            continue
        if not iter_over_dir:
            folder = instance_saved_schedule_path
        files: Generator[Path, None, None] = folder.glob("*.json")
        schedule_paths.extend(
            itertools.takewhile(lambda x: len(schedule_paths) < limit, files)
        )

    return schedule_paths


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
        upper_duration + 1,
        size=(n_simulations, *durations_matrix.shape),
    )
    iterator = range(n_simulations)
    if n_simulations >= 5_000:
        iterator = tqdm(iterator, leave=False, position=1)

    for i in iterator:
        new_durations_matrix = durations_matrix.copy()
        new_durations_matrix += duration_matrices[i]
        instance_dict["duration_matrix"] = new_durations_matrix
        new_instance = JobShopInstance.from_matrices(**instance_dict)
        new_schedule = Schedule.from_job_sequences(
            instance=new_instance, job_sequences=job_sequences
        )
        makespans.append(new_schedule.makespan())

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
    rho: float = 0.3,
    alpha: float = 0.95,
    limit: int = 5_000,
    n_simulations: int = 1_000,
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
    lower_duration = deepcopy(-_first_schedule.instance.durations_matrix_array * rho)
    upper_duration = deepcopy(_first_schedule.instance.durations_matrix_array * rho)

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
            ),
            alpha=alpha,
        )
        schedule.metadata["robustness_score"] = robustness_score
        with schedule_path.open("w") as f:
            json.dump(schedule.to_dict(), f, indent=4)


def process_parallel(
    instance: str,
    base_path: Path,
):
    schedule_base_path = base_path / f"saved_schedules/{instance}/"
    assert schedule_base_path.exists()
    subfolders = [f for f in schedule_base_path.iterdir() if f.is_dir()]
    with ProcessPoolExecutor() as executor:
        # list(executor.map(process_sub_folder, subfolders, range(len(subfolders))))
        list(
            tqdm(
                executor.map(process_sub_folder, subfolders, range(len(subfolders))),
                total=len(subfolders),
                desc="Processing folders",
                position=0,
                leave=True,
            )
        )


def gather_robustness_scores(
    instance: str,
    *,
    rho: float = 0.3,
    alpha: float = 0.95,
    limit: int = 10,
    n_simulations: int = 1_000,
):
    """Gather robustness scores for all schedules (or at most limit) of the instance."""
    schedule_base_path = Path(f"./saved_schedules/{instance}/")
    assert schedule_base_path.exists()
    instance_schedule_paths = find_saved_schedules(
        schedule_base_path,
        limit=limit,
    )
    assert len(instance_schedule_paths) > 0
    assert len(instance_schedule_paths) <= limit

    _first_schedule = load_schedule(instance_schedule_paths[0])
    lower_duration = deepcopy(-_first_schedule.instance.durations_matrix_array * rho)
    upper_duration = deepcopy(_first_schedule.instance.durations_matrix_array * rho)

    for schedule_path in tqdm(instance_schedule_paths, position=0):
        schedule = load_schedule(schedule_path)
        if schedule.metadata.get("robustness_score") is not None:
            continue
        robustness_score = robustness_measure(
            *simulate(
                schedule,
                lower_duration,
                upper_duration,
                n_simulations=n_simulations,
            ),
            alpha=alpha,
        )
        schedule.metadata["robustness_score"] = robustness_score
        with schedule_path.open("w") as f:
            json.dump(schedule.to_dict(), f, indent=4)


if __name__ == "__main__":
    instance = "la01"
    # gather_robustness_scores(instance, limit=100000)
    # process_parallel(instance)
    with open(f"schedule_{instance}.json", "r") as f:
        schedule_dict = json.load(f)
    schedule = Schedule.from_dict(**schedule_dict)
    lower_duration = schedule.instance.durations_matrix_array * -0.3
    upper_duration = schedule.instance.durations_matrix_array * 0.3
    makespans, initial_makespan = simulate(
        schedule,
        lower_duration,
        upper_duration,
        n_simulations=100_000,
    )
    robustness_score = robustness_measure(makespans, initial_makespan)
    print(f"Robustness score: {robustness_score}")
