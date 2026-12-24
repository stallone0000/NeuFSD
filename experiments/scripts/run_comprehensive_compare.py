"""Summarize explicitly named, aligned runs using one common metric pair."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def summarize(files, metric):
    prefix = {"raw": "", "calibrated": "gate_"}[metric]
    report, reference = [], None
    for path in files:
        with Path(path).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        windows = [int(r["minute"]) for r in rows]
        if not windows or windows != list(range(windows[0], windows[-1] + 1)):
            raise ValueError(f"{path}: missing, duplicate or unordered windows")
        signature = [(i, r["source_sha256"], int(r["packet_count"]), int(r["hot_bytes"]),
                      int(r["cold_bytes_per_seed"]), int(r["seed_count"]))
                     for i, r in zip(windows, rows)]
        if reference is not None and signature != reference:
            raise ValueError("mismatched inputs, windows, seed counts or memory")
        reference = signature
        result = dict(file=str(path), metric=metric, first=windows[0], last=windows[-1], windows=len(rows))
        for key in ("mrd", "wmrd"):
            values = [float(r[prefix + key]) for r in rows]
            if any(not math.isfinite(v) or not 0 <= v <= 2 for v in values):
                raise ValueError(f"{path}: invalid {key}")
            result[key] = mean(values)
        report.append(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", required=True, choices=["raw", "calibrated"])
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize(args.files, args.metric), indent=2))
