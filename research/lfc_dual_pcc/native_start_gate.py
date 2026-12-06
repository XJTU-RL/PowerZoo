"""Serialize native initialization until the first physical hold reaches the original emitter."""
from functools import wraps
import fcntl
import json
import os
from pathlib import Path
import stat
import threading
import time
import uuid


_install_lock = threading.Lock()


def _native_with_gate(native, args, kwargs, lock_path, evidence_dir):
    emit = kwargs["emit"] if "emit" in kwargs else args[7]
    worker = os.getpid()
    trace_path = evidence_dir / f"native-start-{worker}-{uuid.uuid4().hex}.jsonl"
    coordinator = kwargs.get("coordinator")
    branch = getattr(coordinator, "branch", None)
    with trace_path.open("x", encoding="utf-8", buffering=1) as trace:
        def record(stage, **data):
            trace.write(json.dumps(dict(stage=stage, worker_pid=worker, branch=branch, lock_path=str(lock_path),
                                        wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **data),
                                   allow_nan=False, separators=(",", ":")) + "\n")

        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, "rb", buffering=0) as gate:
            info = os.fstat(gate.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("native start gate requires a regular lock file")
            record("waiting", lock_device=info.st_dev, lock_inode=info.st_ino)
            fcntl.flock(fd, fcntl.LOCK_EX)
            held = True

            def release(cause, **detail):
                nonlocal held
                # This timestamp is inside the critical section, before another worker can acquire the file.
                end_ns = time.monotonic_ns()
                fcntl.flock(fd, fcntl.LOCK_UN)
                held = False
                record("released", cause=cause, before_unlock_ns=end_ns, **detail)

            def forward(row):
                result = emit(row)
                if held and row.get("phase") == "hold":
                    release("first_hold", slot=row["slot"], write_s=row.get("write_s"), end_s=row.get("end_s"))
                return result

            try:
                record("acquired")
                if "emit" in kwargs:
                    result = native(*args, **dict(kwargs, emit=forward))
                else:
                    result = native(*args[:7], forward, *args[8:], **kwargs)
            except BaseException as exc:
                if held:
                    # Preserve the native exception if the evidence destination also fails.
                    try:
                        release("exception_before_hold", exception_type=type(exc).__name__)
                    except OSError:
                        pass
                raise
            if held:
                release("return_without_hold")
            return result


def install_start_gate(lock_path, evidence_dir):
    """Opt in for this process. Reinstallation on the same lock updates the evidence directory.

    Use one persistent local lock file for every worker whose initialization must be serialized.
    An empty or absent path is a no-op. Operations are recorded separately from the native gzip stream.
    """
    if lock_path is None or lock_path == "":
        return False
    path = Path(lock_path)
    if not path.is_absolute() or not path.name:
        raise ValueError("native start gate requires a dedicated absolute lock path")
    parent = path.parent.resolve()
    path = parent / path.name
    directory = Path(evidence_dir).resolve()
    from research.lfc_dual_pcc import run_study

    with _install_lock:
        native = run_study.native_episode
        settings = getattr(native, "_native_start_gate", None)
        if settings is not None and settings["path"] != path:
            raise ValueError("this process already uses a different native start gate")
        parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(parents=True, exist_ok=True)
        if settings is not None:
            settings["evidence"] = directory
            return True
        settings = dict(path=path, evidence=directory)

        @wraps(native)
        def guarded(*args, **kwargs):
            return _native_with_gate(native, args, kwargs, path, settings["evidence"])

        guarded._native_start_gate = settings
        run_study.native_episode = guarded
    return True
