"""Materialize the isolated full/28019 training adapter from the qualified immutable operations stage."""
import argparse
import hashlib
import json
from pathlib import Path


SCIENTIFIC_GIT = "8147cd9d3dcb67069e27a5f04a999141ff140535"
BASE_MANIFEST = "28b87a2df4837dc6c2e3a6b85fe700fe1a3b5060fd6b25bc26b080442ba436f7"
BASE_WORKER = "3534967065e9cdc7aea94436a637f9d00aab0ad14a5a4b5003100d2844eae1ea"
BASE_STAGE = "worker-35349670-28b87a2df483"
EXTRA_MODULE = "builtins/slcg_mf/mwslcg_mf_builtinimpl.so"
INCIDENT_DUMP = "240ab247ed2236253f5b7ed4fcc70db0579e611ede77301435e9570155712ad0"
ENTRY = "nanyang_full_28019_training.sh"

SHELL = """#!/usr/bin/env bash
set -euo pipefail
stage="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${1:-}" == -u && "${2:-}" == -m && "${3:-}" == research.lfc_dual_pcc.run_study && "${4:-}" == train ]]; then
    if [[ "${5:-}" != full || "${6:-}" != 28019 ]]; then
        echo "This recovery stage serves only train/full/28019" >&2
        exit 64
    fi
    repo="$(git rev-parse --show-toplevel)"
    export LFC_NATIVE_START_LOCK="$repo/results/delivery-study/pair-units/native-initialization.lock"
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    py="${STUDY_REAL_PYTHON:-$HOME/miniconda3/envs/HARL/bin/python}"
    shift 3
    exec "$py" -u "$stage/isolated_native_worker.py" "$@"
fi
exec "$stage/../@BASE@/nanyang_deferred_stage.sh" "$@"
""".replace("@BASE@", BASE_STAGE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def training_source(base):
    """Only widen the exact module list and guard direct calls to the normal driver."""
    if sha(base) != BASE_WORKER:
        raise ValueError("uncertified base operations worker")
    last_module = b'    "builtins/services/mwlibmwservices_builtinimpl.so",\n'
    entry = b"def main():\n"
    if base.count(last_module) != 1 or base.count(entry) != 1:
        raise ValueError("unexpected source anchors")
    result = base.replace(last_module, last_module + f'    "{EXTRA_MODULE}",\n'.encode())
    return result.replace(entry, entry + b'    if sys.argv[1:4] != ["train", "full", "28019"]:\n'
                          b'        raise SystemExit("This recovery stage serves only train/full/28019")\n')


def build(base, out):
    base, out = base.resolve(strict=True), out.absolute()
    if base.name != BASE_STAGE or out.parent.resolve() != base.parent or out == base or out.is_symlink():
        raise ValueError("use a new sibling of the qualified evaluation stage")
    manifest = (base / "manifest.json").read_bytes()
    if sha(manifest) != BASE_MANIFEST:
        raise ValueError("evaluation stage manifest digest")
    original = json.loads(manifest)
    files = {}
    for name, expected in original["files"].items():
        p = base / name
        data = p.read_bytes()
        if p.is_symlink() or sha(data) != expected:
            raise ValueError(f"certified evaluation file changed: {name}")
        files[name] = data
    members = {"isolated_native_worker.py": training_source(files["isolated_native_worker.py"]),
               "native_start_gate.py": files["native_start_gate.py"], ENTRY: SHELL.encode()}
    # The child and the /usr/bin/python3.11 pidfd helper both execute the same static worker file.
    out.mkdir(exist_ok=False)
    for name, content in members.items():
        path = out / name
        with path.open("xb") as stream:
            stream.write(content)
        path.chmod(0o755 if name == ENTRY else 0o644)
    receipt = dict(science_git=SCIENTIFIC_GIT, training_arm="full", seed=28019, training_only=True,
                   evaluation_directory=BASE_STAGE, evaluation_manifest_sha256=BASE_MANIFEST,
                   evaluation_worker_sha256=BASE_WORKER, base_operations_git=original["operations_git"],
                   source_sha256=sha(Path(__file__).read_bytes()), module=EXTRA_MODULE, original_dump_sha256=INCIDENT_DUMP,
                   files={name: sha(content) for name, content in members.items()})
    (out / "manifest.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qualified-stage", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    build(args.qualified_stage, args.out)
    print(sha((args.out / "manifest.json").read_bytes()))
