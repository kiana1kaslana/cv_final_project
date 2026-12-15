#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-data/syntheworld}"
export OMP_NUM_THREADS=6
"$PYTHON_BIN" audit_data.py --root "$DATA_ROOT"
for variant in baseline context boundary combined; do
  args=(--config "configs/$variant.yaml" --data-root "$DATA_ROOT" --output "runs/pilot_$variant" --epochs 5 --size 256 --width 16 --max-train 512 --max-val 128 --workers 2)
  if [ "$variant" = baseline ]; then
    "$PYTHON_BIN" -u train.py "${args[@]}" --stop-after 1
    "$PYTHON_BIN" -u train.py "${args[@]}" --resume "runs/pilot_$variant/last.pt"
  else
    "$PYTHON_BIN" -u train.py "${args[@]}"
  fi
  "$PYTHON_BIN" evaluate.py --checkpoint "runs/pilot_$variant/best.pt" --data-root "$DATA_ROOT" --output "runs/pilot_$variant/evaluation" --max-val 128
done
