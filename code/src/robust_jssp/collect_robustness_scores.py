import json
from pathlib import Path

from loguru import logger
import matplotlib.pyplot as plt
import pandas as pd
from robust_jssp.file_helpers import find_saved_schedules


def collect_scores(
    instance: str,
    save_data_path: Path,
    *,
    limit: int = 100_000,
):
    """Collect the robustness scores for the given instance.

    For now assumes that the robustness score exists for all schedules.
    """
    instance_base_path = Path("./saved_schedules/") / instance
    assert instance_base_path.exists()
    schedules = find_saved_schedules(instance_base_path, limit=limit)
    assert len(schedules) > 0
    assert len(schedules) <= limit

    x = []
    y = []

    columns = [
        "avg_total_slack",
        "avg_free_slack",
        "avg_ratio",
        "avg_fi",
    ]
    dependent_column = "robustness_score"

    for schedule_path in schedules:
        results = json.load(schedule_path.open("r"))
        metadata = results["metadata"]
        if dependent_column not in metadata:
            continue
        robustness_score = metadata[dependent_column]
        entry = []
        for col in columns:
            entry.append(metadata[col])
        y.append(robustness_score)
        x.append(entry)

    logger.info(f"Collected {len(x)} schedules with robustness scores")
    df = pd.DataFrame(x, columns=columns)
    df[dependent_column] = y
    df.to_csv(save_data_path, index=False)
    return df


if __name__ == "__main__":
    instance = "ft06"
    save_path = Path("./robustness_scores/") / f"{instance}_robustness_scores.csv"
    df = collect_scores(instance, save_data_path=save_path)
    plt.hist((1.0 / df["robustness_score"]), bins=100)
    plt.show()
