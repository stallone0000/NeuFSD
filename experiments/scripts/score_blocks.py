"""Score saved independent/continuous predictions with the live protocol."""
import argparse
import json
from pathlib import Path
import numpy as np

from packet_counts import window_packet_count
from simulate_realtime_online import HEADS, final_metrics, write_csv
from train_online import task_groups, minute_from_dataset_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--trace", required=True)
    args = parser.parse_args()
    args.gate_floor, args.gate_cap = .5, 1.2
    rows = []
    tasks = json.loads((args.exp_dir / "train_test_name_key.json").read_text())
    for train, test in task_groups(tasks):
        if not test:
            continue
        last = max(map(minute_from_dataset_id, train))
        for name in test:
            minute = minute_from_dataset_id(name)
            if last >= minute:
                raise ValueError("training overlaps evaluation")
            preds = [np.load(args.exp_dir / "0_finetuned_results" / spec["model_dir"] /
                             f"finetuned_block_{train[0]}" / "test_results" / name / "preds.npy")
                     for spec in HEADS.values()]
            scores = final_metrics(args.exp_dir / "tr_ts", minute, *preds, args, {},
                                   raw_dir=args.raw_dir,
                                   packet_count=window_packet_count(args.raw_dir, minute, args.trace))
            rows.append(dict(minute=minute, history_end=last, **scores))
    if not rows:
        raise ValueError("no test windows")
    write_csv(args.out_dir / "window_metrics.csv", rows)
    summary = {k: float(np.mean([row[k] for row in rows]))
               for k in ("mrd", "wmrd", "gate_mrd", "gate_wmrd")}
    write_csv(args.out_dir / "summary.csv", [dict(windows=len(rows), **summary)])


if __name__ == "__main__":
    main()
