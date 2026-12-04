#!/usr/bin/env bash
# Training ablations on preset S with the full Llama-style architecture
# (rope, rms, no bias, swiglu, 2 kv heads), the same as abl-all in ablation.sh.
# Every run: 1000 steps of 2^19 tokens from the first 6 train shards, seed 0.
# abl-all is the cosine baseline; these runs change the schedule, the optimizer
# and its learning rate, then the context length.
#   bash scripts/training_ablation.sh               # every run below, in order
#   bash scripts/training_ablation.sh muon-4e-3     # only this one
# DATA (default data/tokens) and OUT (default checkpoints) can point elsewhere.
# Runs that already have a recall.json are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/tokens}
OUT=${OUT:-checkpoints}
export PYTHONUNBUFFERED=1

COMMON=(--preset s --max-steps 1000 --warmup-steps 100 --train-shards 6 --compile
    --pos rope --norm rms --no-bias --mlp swiglu --n-kv-head 2 --schedule wsd)
declare -A ARGS=(
    [wsd]="--lr 1e-3"
    [adamw-2e-3]="--lr 2e-3"
    [adamw-4e-3]="--lr 4e-3"
    [adamw-8e-3]="--lr 8e-3"
    [muon-2e-3]="--optimizer muon --lr 2e-3"
    [muon-4e-3]="--optimizer muon --lr 4e-3"
    [muon-8e-3]="--optimizer muon --lr 8e-3"
    [ctx-2048]="--lr 1e-3 --seq-len 2048 --batch-size 8"
    [ctx-2048-mask]="--lr 1e-3 --seq-len 2048 --batch-size 8 --doc-mask"
)
ORDER=(ctx-2048-mask wsd muon-4e-3 adamw-2e-3 muon-2e-3 muon-8e-3 adamw-4e-3 ctx-2048 adamw-8e-3)
# Evaluated at 1024 and 2048 with the loss by position in the article.
LONG=(wsd ctx-2048 ctx-2048-mask)

names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${ORDER[@]}")
for name in "${names[@]}"; do
    run="abl-$name"
    dir="$OUT/$run"
    if [ -f "$dir/recall.json" ]; then
        echo "skip $run, already done"
        continue
    fi
    # shellcheck disable=SC2086
    python -m wikilm.train --run "$run" --data-dir "$DATA" --out-dir "$OUT" "${COMMON[@]}" ${ARGS[$name]}
    python -m wikilm.evaluate --ckpt "$dir/ckpt.pt" --data-dir "$DATA" --batch-size 8 \
        --out "$dir/val_bpb.json"
    if [[ " ${LONG[*]} " == *" $name "* ]]; then
        for len in 1024 2048; do
            python -m wikilm.evaluate --ckpt "$dir/ckpt.pt" --data-dir "$DATA" --batch-size 4 \
                --seq-len "$len" --by-position --out "$dir/val_position_$len.json"
        done
    fi
    for prompt in "The Eiffel Tower" "In mathematics, a prime number" "Albert Einstein was"; do
        python -m wikilm.generate --ckpt "$dir/ckpt.pt" "$prompt" --max-new-tokens 80 --seed 0
    done >"$dir/samples.txt"
    python -m wikilm.recall --ckpt "$dir/ckpt.pt" --out "$dir/recall.json"
done
