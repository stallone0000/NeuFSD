# Model and training configuration

## Algorithm and implementation

NeuFSD represents traffic with counters and a heavy-flow branch. The decoder
turns counters into flow-size counts; a residual-mass correction can calibrate
the small-flow estimate before it is combined with the heavy-flow estimate.

| Component | Source |
|---|---|
| Counter construction | `experiments/src/gen_counter_store.c` |
| Counter features and loading | `experiments/src/mrac_data.py` |
| ViT and regression head | `experiments/configs/64_64_caida_2018/model.py:CustomViT` |
| Transformer implementation | `experiments/local_deps/timm/models/vision_transformer.py` |
| Pretraining | `experiments/scripts/train_pretrain.py` |
| Sampling, adaptation, inference, calibration | `experiments/scripts/simulate_realtime_online.py` |
| Last / Window-5 / Avg-5 update strategies | `experiments/scripts/simulate_sliding_fullstack_online.py` |
| Hot Filter and cold-array deployment interface | `dataplane/include/neufsd_dataplane.hpp` |

## Streaming state

The C builder uses 128 buckets, each with four full 13-byte key slots,
four 32-bit counts and one 32-bit vote. An 8-byte key uses the same storage.
On a miss in a full bucket, increment votes. Below eight times the minimum
count, send the arriving packet to the cold array. At the threshold, fold
the displaced key's entire count, insert the new key at one and reset votes.
At window close, fold all slots with counts at most 100. The remaining counts
go to the .hot file. An evicted and later reinserted flow may be split.
Each seed's cold mass plus hot mass must equal the original packet count.

The hot table is 9,216 bytes. Each cold replica is 16,384 or 65,536 bytes.
One replica therefore uses 25 or 73 KiB of packed state. The C builder
materializes all replicas concurrently, with a shared hot table. Report
9,216 + seed_count × cold_bytes, plus buffers, model, host state and caches
separately. Each seed is scored individually before averaging. Historical
sampling in the sliding runner admits at most 65,536 distinct sampled keys
per window per worker and fails if exceeded. This is a flow cap, not a byte
budget. Exact frequency tables are used separately for offline scoring.
The deployment headers use different dimensions and key representations.

## Neural architecture

There are **two independent networks**, each with its own complete ViT
backbone. “Head” in script options selects a network, not a shared-backbone
branch.

| Component | 64 × 64 configuration |
|---|---|
| Counter array | 4,096 uint32 entries, converted to float32 |
| Input | Ascending-sorted, original, descending-sorted counters as three 64 × 64 channels |
| Input scaling | `COUNTER_INPUT_MODE=raw`: no image or min–max normalization |
| Patch projection | Conv2d(3, 768, kernel_size=16, stride=16, bias=True) |
| Sequence | 16 patch tokens + learned CLS token; learned [1, 17, 768] positional embedding |
| Transformer | 12 pre-LayerNorm residual blocks; width 768; 12 attention heads |
| Attention | Head width 64; QKV and projection biases; scale 64^(-1/2) |
| MLP | Linear 768 → 3,072 → 768 with GELU and biases |
| Backbone LayerNorm | Epsilon 1e-6, affine |
| Backbone dropout | Zero |
| Pooling | Final LayerNorm, then CLS token |
| Regression head | LayerNorm(768, eps=1e-5) → Linear(768, 1,000) → GELU → Dropout(0.1) → Linear(1,000, output_dim) |
| Output activation | None |
| Network `1_10` | 10 outputs: sizes 1–10 |
| Network `10_1e4` | 1,080 outputs: sizes 11–1,000, followed by 1,001, 1,101, …, 9,901 |
| Parameters | 86,440,962 and 87,512,032; 173,952,994 in total |

At splice point 100, the small-flow prediction uses all ten outputs of the
first network and the first 90 outputs of the second. The heavy-flow branch
supplies sizes above 100. Patch neighborhoods are a fixed tokenization of
counters, not assumptions about spatial image semantics.

The 128 × 128 configuration has 16,384 counters, 64 patch tokens plus CLS,
and 174,026,722 total parameters. Width, depth, patch size, and regression heads
are otherwise unchanged. Both 64 × 64 networks' FP32 parameters occupy
695,811,976 bytes; this excludes activations, gradients, optimizer state, and
host sampling state.

The data loader also exposes `COUNTER_FEATURE_MODE=origin` and
`COUNTER_INPUT_MODE=log1p`/`log1p_total` for separately configured variants.
The documented three-channel model and commands use `three`/`raw`.

## Training settings

Both networks use Adam and SmoothL1. Pretraining selects a checkpoint on a
held-out synthetic subset. The generated sidecar records training and validation
IDs, output dimension, epoch, seed and checkpoint hash. The loader validates
the sidecar. This checks consistency, not the authenticity of external files.
The old mixed-data prior is unsupported. Generate fresh Zipf inputs.

### Prior construction

Each synthetic format uses flow counts {80,000, 100,000}, 1,000,000 packets,
and exponents {0, 0.2, 1.0, 1.1, …, 2.0, 2.5, 3.0}. Every flow receives one
packet, then Zipf weights and largest-remainder rounding allocate the rest.
Two record formats give 60 datasets. Synthetic targets are exact counts at
the output coordinates, including zeros for absent sizes.

The primary prior uses only these two synthetic roots, with 30 datasets and
400 counter seeds per dataset in each root. Holding out the last three
datasets per root gives 54 × 400 = 21,600 training examples and
6 × 400 = 2,400 validation examples per network. Both networks train for
20 epochs with batch size 64; no real traces enter this prior.

## Adaptation and scoring

Last uses t−1. Window-5 builds five historical training units. Avg-5 averages
sample-restored counts on t−5 through t−1 before synthesizing replicas.
A synthetic unit ID is not a capture timestamp. The sliding runner carries
weights across updates, restarting Adam each time. The realtime runner predicts
first and updates for the next window. The previous-window runner reloads
the prior and uses only t−1. Block checkpoint selection uses historical
sample holdout or training loss.

For every seed clip negative light estimates to zero. The raw distribution
combines sizes 1–100 with observed hot counts above 100. Calibration scales
only the light branch by clip((N − hot_mass) / predicted_light_mass, 0.5, 1.2)
by default. An empty light prediction remains zero. Both variants are reported.
There is no current-sample blend or gate chosen by observed error.

For each size present in either distribution let d be absolute count error and
m the mean of predicted and true count. WMRD is sum(d)/sum(m). MRD is mean(d/m)
over nonempty bins. A one-sided bin contributes 2 to MRD before averaging.
Sizes above 10,000 and false positives are included. These final metrics are
ratios. Training diagnostics on individual network output grids do not
represent full-distribution accuracy.
