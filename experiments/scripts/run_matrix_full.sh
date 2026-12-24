#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for res in 128_128 64_64; do
  bash "$here/run_full.sh" "$res" caida_2018
done
