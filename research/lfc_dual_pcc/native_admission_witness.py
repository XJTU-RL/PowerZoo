"""Verify the pinned native training histories before each held-out launch."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import time
from uuid import UUID


SOURCE = "8147cd9d3dcb67069e27a5f04a999141ff140535"
DESIGN_SHA256 = "bdf2a1939d8abb8cdd4f73e8181176d2d6567d32c4a8b929f8fa30d0e8a14815"
PANELS = ("primary", "replication")
ADMISSION = "evaluation-admission.json"
SCHEMA = "lfc-native-admission-witness-v1"
SCIENTIFIC_FILES = {
    "await_training.py": "c65026a74b0ae44705eb7b48c23cc329b9bf38620430528ebdf9f9ca46a89fd4",
    "run_study.py": "fcf12649a400839350688773f32e931a9929f6b9d93597d5628f901a0c66b9f4",
    "study_design.py": "1016419f67f2ede0bb42545d236b6227fab2dfb4ae85b8a569b9f6bdf3ab3643",
    "driver.py": "268866dba1f0c097a041656969ce1ebd49354d11f9ae0a909bd969d71c22a912",
}


def stamp():
    if sys.platform == "darwin":
        boot = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], text=True)
    else:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text()
    return dict(unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), boot_id=str(UUID(boot.strip())),
                host=socket.gethostname(), pid=os.getpid())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _directory(path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"unexpected held-out path: {path}")
    return path.is_dir()


def check_unstarted(path, levels=()):
    """Allow only registered directory scaffolding and idle runner locks."""
    idle_locks = 0
    if _directory(path):
        for item in path.iterdir():
            if levels and item.name in levels[0] and _directory(item):
                idle_locks += check_unstarted(item, levels[1:])["idle_runner_locks"]
            elif not levels and item.name == "runner.lock" and stat.S_ISREG(item.lstat().st_mode):
                with item.open("rb") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise ValueError(f"held-out runner already active: {item}") from error
                idle_locks += 1
            else:
                raise ValueError(f"held-out output or case directory precedes its witness: {item}")
    return dict(case_directories=0, native_files=0, idle_runner_locks=idle_locks)


def receipt_chain(train, design):
    chain = hashlib.sha256()
    for arm in design["learning_arms"]:
        for seed in design["seed_ids"]:
            run = train / arm / str(seed)
            if not (run / "complete.json").is_file():
                raise ValueError("all nine paired training histories must close before admission")
            for index in range(design["train_episodes"]):
                name = f"{arm}/{seed}/{index:04d}/receipt.json"
                checksum = digest((train / name).read_bytes())
                chain.update(f"{name} {checksum}\n".encode("ascii"))
    return chain.hexdigest()


def replay_training(root, state, scientific, design, revision):
    """Give the unchanged scientific admission function a fresh cache every time."""
    train = (root / "train").resolve(strict=True)
    before = receipt_chain(train, design)
    with tempfile.TemporaryDirectory(dir=state, prefix=".admit-") as temporary:
        shadow = Path(temporary)
        (shadow / "train").symlink_to(train, target_is_directory=True)
        if not scientific.admit(shadow, design, revision):
            raise ValueError("all nine paired training histories must close before admission")
        fresh = (shadow / ADMISSION).read_bytes()
    official = root / ADMISSION
    if not os.path.lexists(official) and not scientific.admit(root, design, revision):
        raise ValueError("official native training admission is incomplete")
    if not stat.S_ISREG(official.lstat().st_mode) or official.read_bytes() != fresh:
        raise ValueError("official admission differs from the uncached training replay")
    if before != receipt_chain(train, design):
        raise ValueError("native training receipts changed during the uncached admission")
    admission = json.loads(fresh)
    ends = []
    final_index = design["train_episodes"] - 1
    for history in admission["histories"]:
        arm, seed = history["arm"], history["seed"]
        run = train / arm / str(seed)
        marker = (run / "complete.json").read_bytes()
        head = scientific.sha(run / f"{final_index:04d}" / "policy.pt")
        if head != history["final_checkpoint_sha256"] or head != json.loads(marker)["final_training_checkpoint"]:
            raise ValueError(f"training endpoint changed during admission: {arm}/{seed}")
        ends.append(dict(arm=arm, seed=seed, complete_sha256=digest(marker), final_checkpoint_sha256=head))
    return dict(method="research.lfc_dual_pcc.await_training.admit",
                replay_input="only the original train directory linked into an empty private root",
                training_pairs=len(ends) * design["train_episodes"],
                receipt_chain_sha256=before,
                receipt_chain_format="ASCII lines '<arm>/<seed>/<index:04d>/receipt.json <raw file sha256>\\n' in design order",
                branches_per_pair=design["native_branches_per_update"], admission=admission,
                official_sha256=digest(fresh), uncached_sha256=digest(fresh), training_ends=ends)


def read_witness(path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode) or mode & 0o222:
        raise ValueError(f"expected a read-only admission witness: {path}")
    data = path.read_bytes()
    record = json.loads(data)
    if record["schema"] != SCHEMA:
        raise ValueError(f"incompatible admission witness: {path}")
    return record, digest(data)


def enter(root, panel, arm, seed, revision, publish):
    from research.lfc_dual_pcc import await_training as scientific
    from research.lfc_dual_pcc.driver import dump

    root = Path(root).resolve(strict=True)
    if revision != SOURCE or scientific.sha(scientific.DESIGN) != DESIGN_SHA256:
        raise ValueError("admission requires the pinned scientific revision and design")
    if any(scientific.sha(scientific.DESIGN.with_name(name)) != expected for name, expected in SCIENTIFIC_FILES.items()):
        raise ValueError("native admission source differs from the pinned scientific revision")
    sources = dict(scientific=SCIENTIFIC_FILES, operations={
        name: scientific.sha(Path(__file__).with_name(name))
        for name in ("native_admission_witness.py", "isolated_native_worker.py")})
    design = scientific.read_design()
    if panel not in PANELS or arm not in design["evaluation_arms"] or seed not in design["seed_ids"]:
        raise ValueError("unregistered held-out entry")
    state = root / ".native-workers" / "admission-witness"
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The first two newly created directory names must survive power loss too.
    for parent in (root, state.parent):
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    global_path = state / "global.json"
    entry = state / f"{panel}-{arm}-{seed}.json"
    levels = (design["evaluation_arms"], {str(s) for s in design["seed_ids"]})

    def inspect_before_launch(first):
        if first:
            return {split: check_unstarted(root / split, levels) for split in PANELS}
        _directory(root / panel)
        _directory(root / panel / arm)
        return check_unstarted(root / panel / arm / str(seed))

    with (state / "admission-witness.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        first = not os.path.lexists(global_path)
        new_entry = not os.path.lexists(entry)
        if first and any(state.glob("*-*-*.json")):
            raise ValueError("an entry witness exists without its global admission witness")
        began = stamp()
        if first or new_entry:
            inspect_before_launch(first)
        certificate = replay_training(root, state, scientific, design, revision)
        if first:
            panels = inspect_before_launch(True)
            publish(global_path, dict(schema=SCHEMA, verified_root=str(root), source_files=sources,
                                      training=certificate, empty_panels=panels,
                                      verification_started=began, verified=stamp()), dump, readonly=True)
        global_record, global_sha = read_witness(global_path)
        if (global_record["training"] != certificate or set(global_record["empty_panels"]) != set(PANELS)
                or any(p["case_directories"] or p["native_files"] for p in global_record["empty_panels"].values())):
            raise ValueError("native training differs from the retained global admission witness")
        for issued in state.glob("*-*-*.json"):
            if read_witness(issued)[0]["entry"]["global_sha256"] != global_sha:
                raise ValueError(f"issued entry refers to a different global admission witness: {issued}")
        binding = dict(panel=panel, arm=arm, seed=seed, global_sha256=global_sha,
                       uncached_admission_sha256=certificate["uncached_sha256"])
        if new_entry:
            empty = inspect_before_launch(False)
            publish(entry, dict(schema=SCHEMA, verified_root=str(root), source_files=sources, entry=binding, empty_entry=empty,
                                verification_started=began, verified=stamp()), dump, readonly=True)
        record, _ = read_witness(entry)
        if record["entry"] != binding or record["empty_entry"]["case_directories"] or record["empty_entry"]["native_files"]:
            raise ValueError(f"held-out entry witness does not match the global admission: {entry}")
    return entry
