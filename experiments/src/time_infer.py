"""Measure the paired trained decoder on one snapshot and a separate batch."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from mrac_data import read_counter_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True, metavar=("SMALL", "LARGE"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if min(args.threads, args.repeats, args.batch) < 1:
        parser.error("positive thread, repeat and batch counts required")
    sys.path[:0] = [str(args.config_dir), str(Path(__file__).resolve().parents[1] / "local_deps")]
    from model import CustomViT
    torch.set_num_threads(args.threads)
    x, _ = read_counter_dataset(args.store, args.dataset)
    x = x[:args.batch].to(args.device)
    models = []
    for dim, path in zip((10, 1080), args.checkpoints):
        net = CustomViT(dim)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(net.eval().to(args.device))

    @torch.inference_mode()
    def measure(inputs):
        times = []
        for i in range(args.repeats + 3):
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            for model in models:
                model(inputs)
            if args.device == "cuda":
                torch.cuda.synchronize()
            if i >= 3:
                times.append((perf_counter() - start) * 1000)
        return median(times)

    single = measure(x[:1])
    batch = measure(x)
    print(json.dumps(dict(config=vars(args), batch_size=len(x),
                          single_forward_median_ms=single, batch_forward_median_ms=batch,
                          batch_snapshots_per_second=1000 * len(x) / batch), default=str, indent=2))


if __name__ == "__main__":
    main()
