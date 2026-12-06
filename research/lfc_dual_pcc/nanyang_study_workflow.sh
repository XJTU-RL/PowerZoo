#!/usr/bin/env bash
# One persistent Nanyang job per registered arm/seed. The held-out panels share a training barrier.
set -euo pipefail
arm="${1:?arm required}"
seed="${2:?seed required}"
case "$arm" in ppo|full|no_feedback|rule) ;; *) exit 2 ;; esac
case "$seed" in 17011|28019|39023) ;; *) exit 2 ;; esac
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="${STUDY_OUTPUT:-$repo/results/delivery-study/native-pairs}"
worker="$repo/research/lfc_dual_pcc/run_nanyang_study.sh"
if [[ "$arm" != rule ]]; then
    "$worker" train "$arm" "$seed"
fi
"${STUDY_PYTHON:-$HOME/miniconda3/envs/HARL/bin/python}" -m research.lfc_dual_pcc.await_training "$out"
for panel in primary replication; do
    "$worker" "$panel" "$arm" "$seed"
done
