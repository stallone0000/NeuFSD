#!/bin/bash
# Independent block training from scratch, followed by full-support scoring.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
res="${1:?resolution}" trace=caida_2018
[[ "${2:-caida_2018}" == "$trace" ]] || exit 2
case "$res" in
  64_64) width=4096 ;;
  128_128) width=16384 ;;
  *) exit 2 ;;
esac
cfg="$ROOT/configs/${res}_${trace}"
src="${DATA_FULL_ROOT:-$ROOT/data_full}/$trace"
run="${RUN_ROOT:-$ROOT/run}"
py="${PYTHON:-python3}"
exp="$run/${res}_${trace}_exp"
[ -f "$src/caida_1min_split/window_manifest.json" ] || { echo "Prepare timestamped inputs first"; exit 1; }
mkdir -p "$run"
mkdir "$exp"
cp "$src/train_test_name_key.json" "$exp/"
for labels in tr_ts tr_ts_finetuned_continue; do
  raw=caida_1min_split
  if [ "$labels" = tr_ts_finetuned_continue ]; then raw=caida_1min_split_finetune_continue; fi
  mkdir "$exp/$labels"
  for part in 1_10_chazhi 10_1e4_chazhi; do
    ln -s "$(cd "$src/$labels/$part" && pwd)" "$exp/$labels/$part"
  done
  "$py" "$ROOT/scripts/build_counter_store.py" --input-dir "$src/$raw" --out-root "$exp/$labels" \
    --trace-format "$trace" --counter-len "$width" --end-seed "${END_SEED:-400}"
done
for head in 1_10 10_1e4; do
  CUDA_VISIBLE_DEVICES="${GPU0:-0}" "$py" "$ROOT/scripts/train_online.py" --mode independent \
    --config-dir "$cfg" --exp-dir "$exp" --head "$head" --selection sample-holdout \
    --raw-dir "$src/caida_1min_split" --trace "$trace" --out-root "$exp/0_finetuned_results"
done
"$py" "$ROOT/scripts/score_blocks.py" --exp-dir "$exp" --out-dir "$run/${res}_${trace}_final" \
  --raw-dir "$src/caida_1min_split" --trace "$trace"
