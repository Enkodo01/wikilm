#!/usr/bin/env bash
# Architecture ablations on preset S, all with the same recipe:
# 1000 steps of 2^19 tokens (524M tokens, read from the first 6 train shards),
# lr 1e-3, then a full validation pass and a few samples.
#   bash scripts/ablation.sh              # every run below, in order
#   bash scripts/ablation.sh rope swiglu  # only these
# DATA (default data/tokens) and OUT (default checkpoints) can point elsewhere.
# Runs that already have a val_bpb.json are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/tokens}
OUT=${OUT:-checkpoints}
export PYTHONUNBUFFERED=1

COMMON=(--preset s --max-steps 1000 --lr 1e-3 --warmup-steps 100 --train-shards 6 --compile)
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

NGPU=$(nvidia-smi -L | wc -l)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${ORDER[@]}")
for name in "${names[@]}"; do
    run="abl-$name"
    ckpt="$OUT/$run/ckpt.pt"
    if [ -f "$OUT/$run/val_bpb.json" ]; then
        echo "skip $run, already done"
        continue
    fi
    # shellcheck disable=SC2086
    torchrun --standalone --nproc-per-node "$NGPU" -m wikilm.train -- \
        --run "$run" --data-dir "$DATA" --out-dir "$OUT" "${COMMON[@]}" ${ARGS[$name]}
    python -m wikilm.evaluate --ckpt "$ckpt" --data-dir "$DATA" --batch-size 8 \
        --out "$OUT/$run/val_bpb.json"
    for prompt in "The Eiffel Tower" "In mathematics, a prime number" "Albert Einstein was"; do
        python -m wikilm.generate --ckpt "$ckpt" "$prompt" --max-new-tokens 80 --seed 0
    done >"$OUT/$run/samples.txt"
done
