# Reproducing NeuFSD

Run the following commands in Bash from `experiments/`. You supply the traces;
the programs generate labels, counters, weights, predictions, and figures.
Use a fresh output directory: counter-store construction replaces its own
`input_store/`, and `run_full.sh` expects a fresh experiment directory.

## 1. Environment and inputs

Install a CUDA-compatible PyTorch/torchvision pair and `requirements.txt`.
A tested software combination is Python 3.10.12, PyTorch 2.6.0+cu124,
torchvision 0.21.0+cu124, and NumPy 2.2.6. The training scripts load the
bundled `local_deps/timm`.

```bash
export CUDA_VISIBLE_DEVICES=0
export COUNTER_BACKEND=memmap
export COUNTER_FEATURE_MODE=three
export COUNTER_INPUT_MODE=raw
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export DATALOADER_NUM_WORKERS=0
NEUFSD_WORK="$(mktemp -d "$PWD/neufsd-run.XXXXXX")"
NEUFSD_DATA=/absolute/path/to/data_full
NEUFSD_RUN="$NEUFSD_WORK/run"
NEUFSD_PRIOR="$NEUFSD_WORK/synthetic-prior/64_64"
```

The reference experiment uses CAIDA 2018. Obtain the trace under its
provider's access conditions. Each input record consists of a 13-byte
directional flow key followed by a little-endian float64 timestamp in seconds.
The same layout works for your own data. For classic PCAP, the runner extracts
IPv4 TCP/UDP five-tuples and reads the capture timestamps.

The following commands use the same Avg-5 pipeline. Choose one input.

```bash
python3 run_caida.py --demo --out "$NEUFSD_WORK/demo"
python3 run_caida.py --records /path/to/packets.dat --out "$NEUFSD_WORK/records"
python3 run_caida.py --pcap /path/to/capture.pcap --out "$NEUFSD_WORK/custom"
```

By default the CPU example uses five historical windows and one test window,
four seeds, a random backbone and one epoch of head-only training. It checks
the pipeline. For a trained model see sections 2 and 3. Real traces must
cover at least six consecutive nonempty 60-second windows. The last interval
may be partial. Check window_manifest.json and results/window_metrics.csv.

For the full training commands below, prepare the CAIDA counter store once.
Place the input records under `$NEUFSD_DATA/caida_2018/caida/` in chronological
order. The time origin is the first packet timestamp.

```bash
NEUFSD_TRACE=caida_2018
python3 scripts/split_raw.py caida_2018 "$NEUFSD_DATA/caida_2018/caida" \
  "$NEUFSD_DATA/caida_2018/caida_1min_split" --input-format records
python3 scripts/build_counter_store.py \
  --input-dir "$NEUFSD_DATA/$NEUFSD_TRACE/caida_1min_split" \
  --out-root "$NEUFSD_RUN/counter_store/64_64_$NEUFSD_TRACE/tr_ts" \
  --trace-format "$NEUFSD_TRACE" --counter-len 4096 --start-seed 0 --end-seed 400
```

The builder emits cold counters and bounded hot counts together. Do not
supply exact heavy tables. Use a new output directory for each protocol.

## 2. Build and train the prior

Generate the 60 synthetic distributions and both format-specific stores:

```bash
python3 scripts/generate_zipf_pretrain.py \
  --out-root "$NEUFSD_WORK/synthetic" --formats key8 caida2018 \
  --flows 80000 100000 \
  --alphas 0 0.2 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0 2.5 3.0 \
  --packets 1000000 --seed 20260617

NEUFSD_ROOTS=()
for NEUFSD_FORMAT in key8 caida2018; do
  NEUFSD_ROOT="$NEUFSD_WORK/synthetic/$NEUFSD_FORMAT/tr_ts"
  python3 scripts/build_counter_store.py \
    --input-dir "$NEUFSD_WORK/synthetic/$NEUFSD_FORMAT/caida_1min_split" \
    --out-root "$NEUFSD_ROOT" --trace-format "$NEUFSD_FORMAT" \
    --counter-len 4096 --start-seed 0 --end-seed 400
  NEUFSD_ROOTS+=("$NEUFSD_ROOT")
done

for NEUFSD_HEAD in 1_10 10_1e4; do
  python3 scripts/train_pretrain.py --config-dir configs/64_64_caida_2018 \
    --roots "${NEUFSD_ROOTS[@]}" --head "$NEUFSD_HEAD" \
    --out-dir "$NEUFSD_PRIOR/ViT_${NEUFSD_HEAD}_results_1e-2" \
    --epochs 20 --batch-size 64 --lr 0.01 --val-tail-per-root 3 --seed 42
done
```

This primary recipe uses only the two synthetic roots: 30 datasets per root,
400 counter seeds per dataset, and the last three datasets of each root held
out for validation. It gives 24,000 candidates per network, split
21,600/2,400, and trains for 20 epochs. No real-trace windows enter this prior.
Keep the generated JSON sidecar next to each checkpoint. Old full-stream
weights and mixed priors are incompatible with this run.

## 3. History-based adaptation

The following runs Avg-5 on CAIDA 2018.

```bash
NEUFSD_LAST_WINDOW=9  # Set from your prepared capture's window manifest.
python3 scripts/simulate_sliding_fullstack_online.py \
  --run-root "$NEUFSD_RUN" --res 64_64 --trace caida_2018 \
  --config-dir configs/64_64_caida_2018 --data-full-root "$NEUFSD_DATA" \
  --sample-cache-dir "$NEUFSD_WORK/sample-caida2018" \
  --out-dir "$NEUFSD_WORK/caida2018-avg5" \
  --pretrained-root "$NEUFSD_PRIOR" --init-from pretrained \
  --strategy avg5 --history-size 5 --start-minute 5 --end-minute "$NEUFSD_LAST_WINDOW" \
  --epochs 5 --batch-size 256 --lr 0.01 --mode full --holdout-frac 0.1 \
  --torch-seed 42 --sample-rate 0.1 --sample-seed 42 \
  --start-seed 0 --end-seed 400 --avg-replicas 5 --avg-replica-stride 10000 \
  --last-replicas 1 --last-replica-stride 10000 \
  --gpu-deadline-sec 60 --prep-workers 8 --counter-threads 2 \
  --gate-floor 0.5 --gate-cap 1.2
```

Use separate output directories for every configuration. Set the same
history size, seed count, learning rate, model, input mode and calibration
bounds for matched comparisons. For Last with matched training volume use
`--strategy last --last-replicas 5`. For Window-5 use `--strategy window5`.
Use `--init-from scratch` to omit pretraining. For a fixed-root run keep the
training roots with `--keep-train-roots` and pass the first root and its unit IDs
from history.json to `simulate_fixed_train_root_once.py`. For previous-window adaptation use
`run_previous_window.py`. It rejects nonzero current-sample weights.

For a small CPU check of the sliding runner, add `--device cpu --mode head-only`
and set `--init-from scratch` if no verified prior is available. The standalone
`python3 scripts/smoke_vit.py` generates both inputs and needs no checkpoint.

## 4. Summaries and timing

```bash
python3 scripts/run_comprehensive_compare.py --metric calibrated \
  "$NEUFSD_WORK/caida2018-avg5/window_metrics.csv"
```

Add further window_metrics.csv paths to compare matched runs. One metric
choice applies to all inputs. Raw and calibrated errors remain in every
window file. The summary checks ordered indices, input hashes, packet totals,
replica counts and sketch sizes. It cannot verify every training setting.

The legacy field minute denotes a window index. Use the input manifest for
elapsed time and partial-window status. A configured deadline is a simulation
budget. Inference time covers a batch of counter snapshots. It does not measure
single-sketch latency, throughput, online training or end-to-end service time.
The C counter builder is serial. Older thread flags do not parallelize it.
The baseline collector leaves unmatched NeuFSD fields blank.

For separate single-input and batch forward measurements, see
`python3 src/time_infer.py --help`. Supply the matching store, dataset, model
configuration and both trained checkpoints. This excludes data transfer,
scoring, calibration and training. It is not an end-to-end latency result.
