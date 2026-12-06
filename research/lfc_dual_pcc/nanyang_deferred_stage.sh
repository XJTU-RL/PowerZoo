#!/usr/bin/env bash
# A queued stage can advance to a verified operational adapter while retaining its original job.
set -euo pipefail
ops="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
if [[ "${1:-}" = -u && "${2:-}" = -m && "${3:-}" = research.lfc_dual_pcc.run_study ]]; then
    repo="$(git rev-parse --show-toplevel)"
    export LFC_NATIVE_START_LOCK="$repo/results/delivery-study/pair-units/native-initialization.lock"
fi
exec "$ops/nanyang_isolated_python.sh" "$@"
