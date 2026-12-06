#!/usr/bin/env bash
# Run the independent audit once the preregistered train and held-out stages have closed.
set -euo pipefail
root="${1:?native-pairs directory required}"
source_run="${2:?commissioning run directory required}"
reference="${3:?physical reference required}"
ieee37="${4:?IEEE37 circuit required}"
output="${5:?new report directory required}"
script_dir="$(cd "$(dirname "$0")" && pwd -P)"
cd "$(git -C "$script_dir" rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for panel in primary replication; do
    for arm in rule ppo full no_feedback; do
        for seed in 17011 28019 39023; do
            flag="$root/$panel/$arm/$seed/complete.json"
            if [[ ! -f "$flag" ]]; then
                echo "waiting for $panel/$arm/$seed"
                until [[ -f "$flag" ]]; do sleep 30; done
            fi
        done
    done
done
echo "auditing native receipts and physical trajectories at $(date -Is)"
exec "${STUDY_REAL_PYTHON:-$HOME/miniconda3/envs/HARL/bin/python}" -m research.lfc_dual_pcc.report_study \
    --root "$root" --weights "$source_run/updated.pt" --quiet "$source_run/quiet.json" \
    --pulse "$source_run/pulse.json" --reference "$reference" --ieee37 "$ieee37" --out "$output"
