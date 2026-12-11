#!/usr/bin/env bash
# Train one model with the settings behind our reported results, then evaluate it on the test split.
#
#   bash scripts/train.sh IAM                                   # -> output/iam/
#   bash scripts/train.sh LAM lam_25pct --train-split train_25pct
#   bash scripts/train.sh IAM iam --resume                      # continue an interrupted run
#
# Extra arguments go to train.py. BATCH_SIZE defaults to 32 (fits a 12 GB GPU; the paper used 128).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${1:?usage: bash scripts/train.sh DATA [NAME] [train.py arguments...]}
NAME=${2:-$(echo "$DATA" | tr '[:upper:]' '[:lower:]')}
shift $(( $# >= 2 ? 2 : 1 ))

python train.py --data "$DATA" --name "$NAME" --batch-size "${BATCH_SIZE:-32}" "$@"
python evaluate.py --checkpoint "output/$NAME/best_CER.pth" --data "$DATA" --out "output/$NAME/test"
