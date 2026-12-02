#!/usr/bin/env bash
# Architecture ablations on preset S, all with the same recipe:
# 1000 steps of 2^19 tokens (524M tokens), lr 1e-3, then a full validation pass.
#   !git clone https://github.com/Enkodo01/wikilm.git
#   !cd wikilm && bash scripts/kaggle/ablation.sh base-seed0 rope
# With no names, every run below is trained in order. Runs that already have a
# val_bpb.json, here or in an attached previous output, are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."

COMMON=(--preset s --max-steps 1000 --lr 1e-3 --warmup-steps 100 --compile)
declare -A ARGS=(
    [base-seed0]="--seed 0"
    [base-seed1]="--seed 1"
    [base-seed2]="--seed 2"
    [rope]="--pos rope"
    [rms]="--norm rms"
    [nobias]="--no-bias"
    [swiglu]="--mlp swiglu"
    [gqa]="--n-kv-head 2"
    [all]="--pos rope --norm rms --no-bias --mlp swiglu --n-kv-head 2"
)
ORDER=(base-seed0 rope rms nobias swiglu gqa all base-seed1 base-seed2)

names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${ORDER[@]}")
for name in "${names[@]}"; do
    run="abl-$name"
    if find /kaggle/input /kaggle/working -path "*/$run/val_bpb.json" 2>/dev/null | grep -q .; then
        echo "skip $run, already done"
        continue
    fi
    # shellcheck disable=SC2086
    bash scripts/kaggle/train.sh "$run" "${COMMON[@]}" ${ARGS[$name]}
done
