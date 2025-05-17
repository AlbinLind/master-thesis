import itertools
import json
from pathlib import Path
from typing import Generator

from job_shop_lib import Schedule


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


def load_schedule(path: Path) -> Schedule:
    """Load the schedule from a file."""
    assert path.suffix == ".json"
    with path.open("r") as f:
        data = json.load(f)
    schedule = Schedule.from_dict(**data)
    return schedule
