"""Exercise both full CustomViT networks on two generated windows, CPU only."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import random
import subprocess
import sys

import torch
from simulate_realtime_online import (HEADS, build_sample_label, cached_counter,
    final_metrics, infer_head, make_model, setup_imports, train_head)


def run(root):
    base = Path(__file__).resolve().parents[1]
    setup_imports(base / "configs/64_64_caida_2018")
    os.environ.update(COUNTER_BACKEND="memmap", COUNTER_FEATURE_MODE="three", COUNTER_INPUT_MODE="raw")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(120)
    device = torch.device("cpu")
    args = Namespace(train_source="raw-sample", mode="head-only", holdout_frac=.25,
                     torch_seed=42, lr=.001, batch_size=3, epochs=1,
                     gate_floor=.5, gate_cap=1.2)
    for i in range(2):
        keys = [rng.randrange(2000).to_bytes(13, "big") for _ in range(5000)]
        keys.extend([bytes([i + 1]) * 13] * 200)
        (root / f"dataset_{i:04d}.dat").write_bytes(b"".join(keys))
    subprocess.run([sys.executable, str(base / "scripts/build_counter_store.py"),
                    "--input-dir", str(root), "--out-root", str(root), "--trace-format", "key13",
                    "--counter-len", "4096", "--end-seed", "4", "--gen-bin", str(root / "gen")],
                   check=True)
    build_sample_label(root / "dataset_0000.dat", root, 0, .1, 42, 13, 0, 13)
    predictions = []
    for head, spec in HEADS.items():
        model = make_model(spec["out_dim"], None, device)
        info = train_head(model, root, root, root, [0], head, args, device)
        print(head, info[head + "_train_loss"])
        x = cached_counter(str(root), 1)
        predictions.append(infer_head(model, x, 4, device))
        del model
    return final_metrics(root, 1, *predictions, args, {}, packet_count=5200, raw_dir=root)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)), indent=2, allow_nan=False))
