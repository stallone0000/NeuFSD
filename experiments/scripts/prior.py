"""Bind synthetic pretraining provenance to the exact checkpoint used."""
import json
from timestamp_windows import sha256_file


def check_prior(path, out_dim):
    meta = json.loads(path.with_suffix(".json").read_text())
    train, validation = set(meta["train"]), set(meta["validation"])
    if (not train or not validation or train & validation or
            any(not name.startswith("zipf_") for name in train | validation) or
            meta["out_dim"] != out_dim or meta["sha256"] != sha256_file(path) or
            meta["filter"] != "four_way_v1"):
        raise ValueError("incompatible synthetic training provenance")
