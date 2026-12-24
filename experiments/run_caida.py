"""Run one CAIDA 2018 Avg-5 experiment, or use your own packet trace.

Examples (from experiments/):
  python run_caida.py --demo --out demo
  python run_caida.py --records /data/packets.dat --out results
  python run_caida.py --pcap /data/capture.pcap --out custom

Each binary record is a directional 13-byte flow key followed by an
8-byte little-endian float64 timestamp in seconds. Classic PCAP input
uses IPv4 TCP/UDP five-tuples. Both paths use the same model and scoring.
The default CPU run checks the pipeline with a randomly initialized backbone
and one epoch of regression-head training. It is not a benchmark.
"""
import argparse
from pathlib import Path
import random
import struct
import subprocess
import sys

from scripts.timestamp_windows import prepare_windows, source_files


ROOT = Path(__file__).resolve().parent


def demo_records(path):
    """Create six windows in the CAIDA record layout, with no real traffic."""
    rng = random.Random(2026)
    with path.open("xb") as stream:
        for window in range(6):
            for i in range(3000):
                flow = rng.randrange(1500)
                key = struct.pack("!IHIHB", 0xc0000201, 1024 + flow, 0xc6336401, 443, 6)
                stream.write(key + struct.pack("<d", 60 * window + i / 50))


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", type=Path, help="21-byte packet records, file or directory")
    source.add_argument("--pcap", type=Path, help="classic PCAP or PCAP.gz, file or directory")
    source.add_argument("--demo", action="store_true", help="generate a small input")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--windows", type=int, default=6, help="maximum windows, including five for history")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--prior", type=Path, help="64_64 synthetic prior directory with both heads")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--mode", choices=["head-only", "full"], default="head-only")
    parser.add_argument("--sample-rate", type=float, default=.1)
    args = parser.parse_args()
    if args.windows < 6 or args.seeds < 2 or args.epochs < 1 or not 0 < args.sample_rate <= 1:
        parser.error("need >=6 windows, >=2 seeds, >=1 epoch and a sample rate in (0, 1]")
    out = args.out.resolve()
    if out.exists():
        parser.error("choose a new --out directory")
    files = [] if args.demo else source_files(args.records or args.pcap)
    out.mkdir(parents=True)
    if args.demo:
        files = [out / "generated.dat"]
        demo_records(files[0])
    trace = "key13" if args.pcap else "caida_2018"
    windows = out / "data" / trace / "caida_1min_split"
    layout = (dict(input_format="pcap", pcap_policy="tcp-udp", expected_record_size=13)
              if args.pcap else dict(input_format="records", record_size=21,
                                     timestamp_format="float64-le-seconds", timestamp_offset=13))
    manifest = prepare_windows(files, windows, window_seconds=60, max_windows=args.windows, **layout)
    if len(manifest["windows"]) < 6:
        parser.error("Avg-5 requires five history windows followed by at least one test window")
    if manifest["windows"][-1]["partial"]:
        print("The last interval is partial and included. See window_manifest.json.", flush=True)
    run_script("build_counter_store.py", "--input-dir", windows, "--trace-format", trace,
               "--out-root", out / "counter_store" / f"64_64_{trace}" / "tr_ts",
               "--counter-len", 4096, "--end-seed", args.seeds, "--gen-bin", out / "counter")
    init = (["--init-from", "pretrained", "--pretrained-root", args.prior.resolve()]
            if args.prior else ["--init-from", "scratch"])
    run_script("simulate_sliding_fullstack_online.py", "--device", args.device,
               "--config-dir", ROOT / "configs/64_64_caida_2018", "--trace", trace,
               "--data-full-root", out / "data", "--run-root", out, "--gen-bin", out / "counter",
               "--sample-cache-dir", out / "history", "--out-dir", out / "results",
               "--strategy", "avg5", "--history-size", 5, "--start-minute", 5,
               "--mode", args.mode, "--epochs", args.epochs, "--end-seed", args.seeds,
               "--sample-rate", args.sample_rate, "--avg-replicas", 1, "--prep-workers", 1,
               "--batch-size", min(16, args.seeds), *init)
    run_script("run_comprehensive_compare.py", "--metric", "calibrated",
               out / "results/window_metrics.csv")


if __name__ == "__main__":
    main()
