#!/usr/bin/env bash
# Queue the remaining preregistered jobs behind completed native stages on Nanyang.
set -euo pipefail
ops="$(cd "$(dirname "$0")" && pwd -P)"
adapter="$ops/nanyang_isolated_python.sh"
if [[ "${1:-}" != -u || "${2:-}" != -m || "${3:-}" != research.lfc_dual_pcc.run_study ]]; then
    exec "$adapter" "$@"
fi
stage="${4:?native stage required}"
arm="${5:?arm required}"
seed="${6:?seed required}"
readiness=()
case "$stage/$arm/$seed" in
    train/ppo/28019)          readiness=(train/ppo/17011 train/full/17011) ;;
    train/no_feedback/28019)  readiness=(train/no_feedback/17011) ;;
    train/ppo/39023)          readiness=(train/full/28019 train/ppo/17011) ;;
    train/full/39023)         readiness=(train/ppo/28019) ;;
    train/no_feedback/39023)  readiness=(train/no_feedback/28019) ;;
    primary/ppo/28019)         readiness=(replication/ppo/17011) ;;
    primary/no_feedback/28019) readiness=(replication/no_feedback/17011) ;;
    primary/ppo/39023)         readiness=(replication/full/28019) ;;
    primary/full/39023)        readiness=(replication/full/17011) ;;
    primary/no_feedback/39023) readiness=(replication/no_feedback/28019) ;;
    primary/rule/17011)        readiness=(replication/ppo/28019) ;;
    primary/rule/28019)        readiness=(replication/ppo/39023) ;;
    primary/rule/39023)        readiness=(replication/full/39023) ;;
    replication/*) ;;
    *) echo "unregistered managed stage $stage/$arm/$seed" >&2; exit 2 ;;
esac
args=("$@")
root="${STUDY_OUTPUT:-$(git rev-parse --show-toplevel)/results/delivery-study/native-pairs}"
for ((i=6; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" = --out ]]; then root="${args[i+1]:?missing output root}"; fi
done
for previous in "${readiness[@]}"; do
    if [[ ! -f "$root/$previous/complete.json" ]]; then
        echo "capacity queue: $stage/$arm/$seed is waiting for $previous" >&2
        until [[ -f "$root/$previous/complete.json" ]]; do sleep 30; done
    fi
done
exec "$adapter" "$@"
