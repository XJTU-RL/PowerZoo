#!/usr/bin/env bash
# Execute one registered arm from the Nanyang checkout. Remaining arguments go to run_study.
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
research_root="$HOME/exps/lfc-dual-pcc.OEi0TW"
export PATH="$HOME/matlab_2025b/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${STUDY_PYTHON:-$HOME/miniconda3/envs/HARL/bin/python}"
exec xvfb-run -a "$py" -u -m research.lfc_dual_pcc.run_study "$@" \
    --weights "${STUDY_WEIGHTS:-$research_root/three-hetero-60hz.LZVc5Nvy/run1/updated.pt}" \
    --ieee37 "${STUDY_IEEE37:-$HOME/exps/powerzoo-external-case-audit/ieee4-37-native.BPYEw3/37Bus/ieee37.dss}" \
    --reference "${STUDY_REFERENCE:-$HOME/exps/lfc34-headroom.A9b8J7/pair-packaged.json}" \
    --out "${STUDY_OUTPUT:-$repo/results/delivery-study/native-pairs}"
