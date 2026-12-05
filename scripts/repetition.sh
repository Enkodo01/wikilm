#!/usr/bin/env bash
# The same compute on less unique data. Preset S is trained for 1600 steps of 2^19 tokens
# (839M) on the first 839M, 210M, 52M or 13M train tokens: 1, 4, 16 or 64 epochs.
# The recipe is the best S run of training_ablation.sh: WSD, Muon at 4e-3, 1024 tokens.
#   bash scripts/repetition.sh          # every run, in order
#   bash scripts/repetition.sh 4 16     # these numbers of epochs only
# Each model is evaluated on the whole validation split, on the first 13M train tokens
# (seen by every run, once per epoch) and with the recall probe.
# DATA (default data/tokens) and OUT (default checkpoints) can point elsewhere.
# Runs that already have a recall.json are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/tokens}
OUT=${OUT:-checkpoints}
export PYTHONUNBUFFERED=1

STEPS=1600
COMMON=(--preset s --pos rope --norm rms --no-bias --mlp swiglu --n-kv-head 2
    --schedule wsd --optimizer muon --lr 4e-3 --warmup-steps 100 --max-steps $STEPS --compile)
SEEN_BY_ALL=$((STEPS / 64 * 2 ** 19))

NGPU=$(nvidia-smi -L | wc -l)
epochs_list=("$@")
[ ${#epochs_list[@]} -eq 0 ] && epochs_list=(1 4 16 64)
for epochs in "${epochs_list[@]}"; do
    run="rep-$epochs"
    dir="$OUT/$run"
    if [ -f "$dir/recall.json" ]; then
        echo "skip $run, already done"
        continue
    fi
    torchrun --standalone --nproc-per-node "$NGPU" -m wikilm.train -- \
        --run "$run" --data-dir "$DATA" --out-dir "$OUT" "${COMMON[@]}" \
        --train-tokens $((STEPS / epochs * 2 ** 19))
    python -m wikilm.evaluate --ckpt "$dir/ckpt.pt" --data-dir "$DATA" --batch-size 8 \
        --out "$dir/val_bpb.json"
    python -m wikilm.evaluate --ckpt "$dir/ckpt.pt" --data-dir "$DATA" --batch-size 8 \
        --split train --max-tokens $SEEN_BY_ALL --out "$dir/train_bpb.json"
    for prompt in "The Eiffel Tower" "In mathematics, a prime number" "Albert Einstein was"; do
        python -m wikilm.generate --ckpt "$dir/ckpt.pt" "$prompt" --max-new-tokens 80 --seed 0
    done >"$dir/samples.txt"
    python -m wikilm.recall --ckpt "$dir/ckpt.pt" --out "$dir/recall.json"
done
