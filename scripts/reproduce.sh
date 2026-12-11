#!/usr/bin/env bash
# Reproduce every result in docs/RESULTS.md and report/report.pdf. Several days on one GPU.
# Runs that already have output/<name>/test/metrics.json are skipped, so the script can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."

run() {  # run NAME DATA [train.py arguments...]
    local name=$1 data=$2; shift 2
    if [[ -f output/$name/test/metrics.json ]]; then echo "skip $name (already evaluated)"; return; fi
    local resume=(); [[ -f output/$name/last.pth ]] && resume=(--resume)
    bash scripts/train.sh "$data" "$name" "${resume[@]}" "$@"
}

# main reproduction
run read READ
run lam LAM
run iam IAM

# reduced training data (same 100k iterations on 25 / 50 / 75 % of LAM)
for pct in 25 50 75; do run "lam_${pct}pct" LAM --train-split "train_${pct}pct"; done

# inference-only studies, figures and report
python -m experiments.cross_dataset
python -m experiments.robustness
python -m report.audit_v1_checks
python -m report.make_figures
typst compile report/report.typ
