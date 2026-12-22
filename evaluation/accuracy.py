"""Convert a training run's last_checkpoint.csv into results/accuracy.json."""
import argparse
import csv
import json
import math
from pathlib import Path

# JSON key -> CSV column
COLUMNS = {
    "drivable_mIoU": "da_miou",
    "drivable_IoU": "da_iou",
    "lane_IoU": "ll_iou",
    "lane_mIoU": "ll_miou",
}


def read_metrics(path: Path) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    last = rows[-1]

    metrics = {}
    for key, column in COLUMNS.items():
        if not last.get(column):
            raise ValueError(f"{path} has no value for '{column}'")
        value = float(last[column])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"'{column}' must be between 0 and 1, got {value}")
        metrics[key] = value
    metrics["epochs_trained"] = int(last["completed_epoch"]) + 1
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/last_checkpoint.csv"))
    parser.add_argument("--model", default="twinlitenet")
    parser.add_argument("--output", type=Path, default=Path("results/accuracy.json"))
    args = parser.parse_args()

    # Keep entries for other models already in the file
    data = json.loads(args.output.read_text()) if args.output.exists() else {}
    data[args.model] = read_metrics(args.csv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()