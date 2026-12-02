#!/usr/bin/env bash
# Train, evaluate and sample inside a Kaggle notebook with the wikilm-1b dataset attached.
#   !git clone https://github.com/Enkodo01/wikilm.git
#   !cd wikilm && bash scripts/kaggle/train.sh s-1b --preset s --max-steps 1900
# To continue a run in a new session, attach the previous notebook output as input.
set -euo pipefail
RUN=$1
shift

DATA=$(dirname "$(dirname "$(find /kaggle/input -path '*/val/meta.json' | head -1)")")
OUT=/kaggle/working/checkpoints
CKPT=$OUT/$RUN/ckpt.pt
export PYTHONUNBUFFERED=1

PREV=$(find /kaggle/input -path "*/$RUN/ckpt.pt" | head -1)
if [ -n "$PREV" ] && [ ! -f "$CKPT" ]; then
    mkdir -p "$OUT/$RUN"
    cp "$(dirname "$PREV")"/* "$OUT/$RUN/"
fi

nvidia-smi -L
NGPU=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc-per-node "$NGPU" -m wikilm.train -- \
    --run "$RUN" --data-dir "$DATA" --out-dir "$OUT" "$@"

python -m wikilm.evaluate --ckpt "$CKPT" --data-dir "$DATA" --batch-size 8 \
    --out "$OUT/$RUN/val_bpb.json"
for prompt in "The Eiffel Tower" "In mathematics, a prime number" "Albert Einstein was"; do
    python -m wikilm.generate --ckpt "$CKPT" "$prompt" --max-new-tokens 80 --seed 0
done
