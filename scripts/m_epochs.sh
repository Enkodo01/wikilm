#!/usr/bin/env bash
# Preset M (101M parameters) trained over several epochs of the train split, with the
# recipe kept from training_ablation.sh: WSD, Muon, 2048 tokens and the document mask.
#   bash scripts/m_epochs.sh sweep              # M at three learning rates, S with the same recipe
#   bash scripts/m_epochs.sh sweep 2e-3 s       # only M at 2e-3 and S
#   LR=2e-3 bash scripts/m_epochs.sh plateau    # one long plateau, stopped after STOP_EPOCHS
#   LR=2e-3 bash scripts/m_epochs.sh branches   # a decay from the plateau at 0.5, 1 and 2 epochs
#   bash scripts/m_epochs.sh eval               # every checkpoint kept on the plateau
# One epoch is 7704 steps of 2^19 tokens. The plateau is planned for 4 epochs and kept every
# 963 steps (1/8 epoch), so it can be continued later and branched at any kept step. A branch
# from step k ends at 5k/4: its decay takes the last 20% of its steps, as in a planned run.
# Every model is evaluated on the whole validation split, on the first 2^24 train tokens
# (read at every epoch, to measure memorization) and with the recall probe.
# DATA (default data/tokens), OUT (default checkpoints), BATCH (sequences per micro step,
# default 8) and NGPU (default: every GPU) can be changed. Steps already done are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/tokens}
OUT=${OUT:-checkpoints}
BATCH=${BATCH:-8}
STOP_EPOCHS=${STOP_EPOCHS:-2}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export PYTHONUNBUFFERED=1

EPOCH=7704
KEEP=963
RECIPE=(--pos rope --norm rms --no-bias --mlp swiglu --schedule wsd --optimizer muon
    --seq-len 2048 --doc-mask --batch-size "$BATCH" --warmup-steps 100 --compile)
M=(--preset m --n-kv-head 4 "${RECIPE[@]}")
# 1000 steps on the first 6 shards, as in the ablations on S.
SHORT=(--max-steps 1000 --train-shards 6 --save-every 100)
BRANCHES=(3852 7704 15408)  # 0.5, 1 and 2 epochs

evaluate() {  # checkpoint, output directory
    local ckpt=$1 dir=$2
    [ -f "$dir/recall.json" ] && return
    mkdir -p "$dir"
    python -m wikilm.evaluate --ckpt "$ckpt" --data-dir "$DATA" --batch-size 8 \
        --out "$dir/val_bpb.json"
    python -m wikilm.evaluate --ckpt "$ckpt" --data-dir "$DATA" --batch-size 8 \
        --split train --max-tokens $((2 ** 24)) --out "$dir/train_bpb.json"
    for prompt in "The Eiffel Tower" "In mathematics, a prime number" "Albert Einstein was"; do
        python -m wikilm.generate --ckpt "$ckpt" "$prompt" --max-new-tokens 80 --seed 0
    done >"$dir/samples.txt"
    python -m wikilm.recall --ckpt "$ckpt" --out "$dir/recall.json"
}

train() {  # run name, then its arguments
    local run=$1
    shift
    torchrun --standalone --nproc-per-node "$NGPU" -m wikilm.train -- \
        --run "$run" --data-dir "$DATA" --out-dir "$OUT" "$@"
}

need_lr() {
    if [ -z "${LR:-}" ]; then
        echo "set LR to the best learning rate of the sweep" >&2
        exit 1
    fi
}

case "${1:-}" in
sweep)
    shift
    targets=("$@")
    [ ${#targets[@]} -eq 0 ] && targets=(s 2e-3 1e-3 4e-3)
    for target in "${targets[@]}"; do
        if [ "$target" = s ]; then
            run=s-recipe
            args=(--preset s --n-kv-head 2 "${RECIPE[@]}" "${SHORT[@]}" --lr 4e-3)
        else
            run="m-lr-$target"
            args=("${M[@]}" "${SHORT[@]}" --lr "$target")
        fi
        [ -f "$OUT/$run/recall.json" ] && continue
        train "$run" "${args[@]}"
        evaluate "$OUT/$run/ckpt.pt" "$OUT/$run"
    done
    ;;
plateau)
    need_lr
    train m-plateau "${M[@]}" --lr "$LR" --max-steps $((4 * EPOCH)) --keep-every "$KEEP" \
        --save-every 500 --eval-every "$KEEP" --stop-at $((STOP_EPOCHS * EPOCH))
    ;;
branches)
    need_lr
    for step in "${BRANCHES[@]}"; do
        run="m-decay-$step"
        [ -f "$OUT/m-plateau/ckpt_$step.pt" ] || continue
        train "$run" "${M[@]}" --lr "$LR" --max-steps $((step * 5 / 4)) \
            --save-every 500 --eval-every "$KEEP" --branch-from "m-plateau:$step"
        evaluate "$OUT/$run/ckpt.pt" "$OUT/$run"
    done
    ;;
eval)
    for ckpt in "$OUT"/m-plateau/ckpt_*.pt; do
        step=$(basename "$ckpt" .pt)
        evaluate "$ckpt" "$OUT/m-plateau/eval/${step#ckpt_}"
    done
    ;;
*)
    echo "usage: $0 sweep | plateau | branches | eval" >&2
    exit 1
    ;;
esac
