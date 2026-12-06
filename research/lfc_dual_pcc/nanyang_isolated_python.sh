#!/usr/bin/env bash
# Interpreter adapter for the immutable study checkout. Only the native stage needs per-process TMPDIR.
set -euo pipefail
py="${STUDY_REAL_PYTHON:-$HOME/miniconda3/envs/HARL/bin/python}"
if [[ "${1:-}" = -u && "${2:-}" = -m && "${3:-}" = research.lfc_dual_pcc.run_study ]]; then
    shift 3
    repo="$(git rev-parse --show-toplevel)"
    adapter_dir="$(cd "$(dirname "$0")" && pwd -P)"
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    exec "$py" -u "$adapter_dir/isolated_native_worker.py" "$@"
fi
exec "$py" "$@"
