"""Run the pinned native study with process-private temporary directories.

Invoke this file by absolute path, with an absolute PYTHONPATH pointing to the
pinned checkout and its root as cwd. All arguments are passed to run_study.
"""
import argparse
import atexit
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
import errno
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time


SOURCE = "8147cd9d3dcb67069e27a5f04a999141ff140535"
ATTEMPT_ENV = "LFC_NATIVE_WORKER_ATTEMPT"
ASSERTION = "Assertion in void Mlm_builtin::populateBuiltinFcnPtr() at builtin/Mlm_builtin.cpp line 191:"
MISSING_MODULES = (
    "builtins/codermapping_core/mwcodermapping_core_builtinimpl.so",
    "builtins/shared_diagram_resolver/mwdiagram_resolver_builtinimpl.so",
    "builtins/services/mwlibmwservices_builtinimpl.so",
)
FATAL_MESSAGE = "LFC verified MATLAB engine assertion"
PROC = Path("/proc")
MAX_RETRIES = 2
SYSTEM_PYTHON = "/usr/bin/python3.11"
CONFIRM_SECONDS = 8.
TRACE_NAMES = {"branch-a.jsonl.gz", "branch-b.jsonl.gz", "native.jsonl.gz"}


def write_record(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def publish_exclusive(path, data, writer, *, readonly=False):
    """Publish the writer's complete file without replacing any existing name."""
    if os.path.lexists(path):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(path))
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".publish-") as private:
        staged = Path(private) / path.name
        result = writer(staged, data)
        with staged.open("rb") as stream:
            if readonly:
                os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.link(staged, path)  # Atomic, including when another writer wins the race.
            os.fsync(directory)
        finally:
            os.close(directory)
    return result


def install_completion_publisher(study):
    original = study.dump
    if getattr(original, "_lfc_completion_publisher", False) is True:
        return

    def dump(path, body):
        if path.name == "complete.json":
            return publish_exclusive(path, body, original)
        return original(path, body)

    dump._lfc_completion_publisher = True
    study.dump = dump


def _remove_empty(path):
    try:
        path.rmdir()
    except OSError:
        pass  # Keep simulator leftovers with their recorded paths.


@lru_cache(maxsize=None)
def _deployed_module(name):
    path = Path(__file__).resolve().with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("lfc_deployed_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def isolate(attempt, *, child):
    root = Path(tempfile.mkdtemp(prefix="lfc-", dir="/tmp"))
    os.environ["TMPDIR"] = os.environ["TMP"] = os.environ["TEMP"] = str(root)
    tempfile.tempdir = None
    if Path(tempfile.gettempdir()) != root:
        raise RuntimeError("Python did not adopt the private native temporary directory")
    if child:
        os.chdir(root)
    if lock := os.environ.get("LFC_NATIVE_START_LOCK"):
        _deployed_module("native_start_gate").install_start_gate(Path(lock), attempt)
    pid = os.getpid()
    write_record(attempt / f"worker-{pid}.json", dict(worker_pid=pid, parent_pid=os.getppid(),
                 role="spawn-worker" if child else "driver", tmpdir=str(root), cwd=os.getcwd(),
                 created_ns=time.time_ns()))
    print(f"native-worker pid={pid} TMPDIR={root} cwd={os.getcwd()}", flush=True)
    atexit.register(_remove_empty, root)
    return root


def _parent_start(proc, pid):
    # comm is parenthesized and may itself contain spaces or parentheses.
    fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[1]), int(fields[19])  # Linux proc_pid_stat fields 4 and 22.


def owned_engine(worker_pid, pid, proc=PROC):
    """Require a live, same-user MATLAB executable descended from this worker."""
    if pid <= 1 or pid == worker_pid:
        return None
    try:
        entry = proc / str(pid)
        if entry.stat().st_uid != os.getuid():
            return None
        exe = os.readlink(entry / "exe")
        if not exe.endswith("/bin/glnxa64/MATLAB"):
            return None
        parent, ticks = _parent_start(proc, pid)
        lineage = [pid]
        while parent != worker_pid:
            if parent <= 1 or parent in lineage:
                return None
            lineage.append(parent)
            parent, _ = _parent_start(proc, parent)
        lineage.append(worker_pid)
        boot = next(int(line.split()[1]) for line in (proc / "stat").read_text().splitlines()
                    if line.startswith("btime "))
        start_ns = boot * 10**9 + ticks * 10**9 // os.sysconf("SC_CLK_TCK")
        return dict(pid=pid, worker_pid=worker_pid, executable=exe, start_ticks=ticks,
                    proc_start_ns=start_ns, lineage=lineage)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def _reported_module(engine, message):
    directory = Path(engine["executable"]).parent
    return next((module for module in MISSING_MODULES
                 if message == f"Error finding IBuiltinModule service for {directory / module}"), None)


def verified_dump(path, engine, attempt_start_ns):
    """Match the exact observed builtin assertion and the live PID in the text."""
    pid = engine["pid"]
    if re.fullmatch(rf"matlab_crash_dump\.{pid}(?:-\d+)?", path.name) is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            born = max(attempt_start_ns, engine["proc_start_ns"])
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mtime_ns < born or info.st_size == 0):
                return None
            header = stream.read(128 * 1024)
            lines = [s.strip() for s in header.decode("utf-8", errors="replace").splitlines()]
            date_line = next((s for s in lines if s.startswith("Assertion detected at ")), "")
            missing = next((lines[i + 1] for i, line in enumerate(lines[:-1]) if line == ASSERTION), "")
            module = _reported_module(engine, missing)
            if (module is None
                    or not any(re.fullmatch(rf"Process ID\s*:\s*{pid}", s) for s in lines)):
                return None
            try:
                detected = datetime.strptime(date_line, "Assertion detected at %Y-%m-%d %H:%M:%S %z")
            except ValueError:
                return None
            # MATLAB reports whole seconds. Exclude earlier launches even if a
            # stale dump has been copied or touched during this attempt.
            when_ns = int(detected.timestamp()) * 10**9
            if not born // 10**9 <= when_ns // 10**9 <= min(info.st_mtime_ns, time.time_ns()) // 10**9:
                return None
            digest = hashlib.sha256(header)
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            end = os.fstat(fd)
            if (end.st_size, end.st_mtime_ns) != (info.st_size, info.st_mtime_ns):
                return None
            return dict(path=str(path), size=info.st_size, mtime_ns=info.st_mtime_ns, sha256=digest.hexdigest(),
                        detected=date_line, assertion=ASSERTION, missing_module=missing, module=module)
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        return None
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None
        raise


@lru_cache(maxsize=1)
def pidfd_backend():
    """Probe real kernel calls. Some HARL builds omit both Python bindings."""
    if sys.platform != "linux":
        return None
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        fd = os.pidfd_open(os.getpid())
        try:
            signal.pidfd_send_signal(fd, 0)
        finally:
            os.close(fd)
        return "native"
    probe = ("import os,signal; f=os.pidfd_open(os.getpid()); "
             "signal.pidfd_send_signal(f,0); os.close(f)")
    try:
        subprocess.run([SYSTEM_PYTHON, "-I", "-S", "-B", "-c", probe], check=True,
                       capture_output=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return "system-python"


def matching_reporter(engine, dump, proc=PROC):
    """The observed reporter is a direct MATLAB child passing this dump as argv[1]."""
    pid = engine["pid"]
    try:
        tasks = proc / str(pid) / "task"
        expected = str(Path(engine["executable"]).with_name("CrashReporter"))
        for task in tasks.iterdir():
            try:
                children = (task / "children").read_text().split()
            except FileNotFoundError:
                continue
            for child in children:
                node = proc / child
                try:
                    args = (node / "cmdline").read_bytes().split(b"\0")
                    ppid, ticks = _parent_start(proc, child)
                    if (ppid == pid and os.readlink(node / "exe") == expected and len(args) > 1
                            and args[1] == os.fsencode(dump) and node.stat().st_uid == os.getuid()):
                        _, owner_ticks = _parent_start(tasks, task.name)
                        return dict(pid=int(child), start_ticks=ticks, executable=expected, dump_argv1=str(dump),
                                    owner_tid=int(task.name), owner_start_ticks=owner_ticks)
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
    except (FileNotFoundError, PermissionError):
        pass
    return None


def reporter_wait(engine, reporter, proc=PROC):
    """The exact reporter's creating thread must be asleep in a blocking child wait."""
    try:
        tid = reporter["owner_tid"]
        task = proc / str(engine["pid"]) / "task" / str(tid)
        fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        wchan = (task / "wchan").read_text().strip()
        children = sorted(map(int, (task / "children").read_text().split()))
        if (fields[0] != "S" or wchan != "do_wait" or int(fields[19]) != reporter["owner_start_ticks"]
                or reporter["pid"] not in children):
            return None
        return dict(tid=tid, start_ticks=int(fields[19]), state=fields[0], wchan=wchan,
                    utime_ticks=int(fields[11]), stime_ticks=int(fields[12]), children=children)
    except (KeyError, FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def native_pulse(worker_pid, proc=PROC):
    """Identify the currently open native output by its owner's writable descriptor."""
    base = proc / str(worker_pid)
    candidates = []
    try:
        for fd in (base / "fd").iterdir():
            try:
                name = os.readlink(fd)
                if Path(name).name not in TRACE_NAMES:
                    continue
                meta = dict(line.split(":", 1) for line in (base / "fdinfo" / fd.name).read_text().splitlines())
                if int(meta["flags"].strip(), 8) & os.O_ACCMODE == os.O_RDONLY:
                    continue
                st = fd.stat()
                candidates.append(dict(path=name, fd=fd.name, dev=st.st_dev, ino=st.st_ino, size=st.st_size,
                                       mtime_ns=st.st_mtime_ns, pos=int(meta["pos"])))
            except (FileNotFoundError, PermissionError):
                continue
    except FileNotFoundError:
        pass
    return candidates[0] if len(candidates) == 1 else None


def _engine_activity(pid, proc=PROC):
    # /proc/PID/stat accounts for process CPU. Observe the main thread state
    # separately so active compilation/loading cannot be mistaken for a wait.
    try:
        base = proc / str(pid)
        process = (base / "stat").read_text().rsplit(")", 1)[1].split()
        main = (base / "task" / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return dict(cpu_ticks=int(process[11]) + int(process[12]), state=main[0])
    except (FileNotFoundError, PermissionError):
        return None


def _confirm_with_pidfd(path, attempt, initial, started_ns, *, dwell=CONFIRM_SECONDS):
    worker_pid, pid = initial["worker_pid"], initial["pid"]
    try:
        fd = os.pidfd_open(pid)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    try:
        if owned_engine(worker_pid, pid) != initial:
            return None
        dump = verified_dump(path, initial, started_ns)
        if dump is None or owned_engine(worker_pid, pid) != initial:
            return None
        token = f"{worker_pid}-{pid}-{initial['start_ticks']}"
        observed = attempt / f"observed-{token}.json"
        evidence = attempt / f"assertion-{token}.json"
        recovered = attempt / f"resumed-{token}.json"
        pulse = native_pulse(worker_pid)
        if not observed.exists():
            write_record(observed, dict(engine=initial, dump=dump, first_pulse=pulse, verified_ns=time.time_ns()))
        if recovered.exists() or pulse is None:
            return None
        first = json.loads(observed.read_bytes())
        # Persist positive evidence of output after this assertion; a lingering
        # reporter must never trigger a later kill of an engine that continued.
        if pulse["mtime_ns"] > min(dump["mtime_ns"], first["dump"]["mtime_ns"]) or (
                first["first_pulse"] is not None and first["first_pulse"] != pulse):
            write_record(recovered, dict(reason="native trace advanced after assertion", pulse=pulse))
            return None
        reporter = matching_reporter(initial, path)
        if reporter is None:
            return None
        waiter = reporter_wait(initial, reporter)
        if waiter is None:
            return None
        activity = _engine_activity(pid)
        begin = time.monotonic()
        time.sleep(dwell)
        later = native_pulse(worker_pid)
        if later != pulse:
            write_record(recovered, dict(reason="native trace changed during observation", before=pulse, after=later))
            return None
        if (owned_engine(worker_pid, pid) != initial or matching_reporter(initial, path) != reporter
                or verified_dump(path, initial, started_ns) != dump):
            return None
        later_activity = _engine_activity(pid)
        later_waiter = reporter_wait(initial, reporter)
        if (later_waiter != waiter or matching_reporter(initial, path) != reporter
                or reporter_wait(initial, reporter) != waiter):
            return None
        latest = native_pulse(worker_pid)
        if latest != pulse:
            write_record(recovered, dict(reason="native trace changed before signaling", before=pulse, after=latest))
            return None
        write_record(evidence, dict(engine=initial, dump=dump, verified_ns=time.time_ns()))
        witness = attempt / f"hang-{token}.json"
        write_record(witness, dict(reporter=reporter, engine_activity=activity, later_engine_activity=later_activity,
                                   confirmation="reporter-owner-do_wait", reporter_wait_before=waiter, reporter_wait_after=later_waiter,
                                   native_pulse=pulse, interval_s=time.monotonic() - begin, syscall_python=sys.executable,
                                   signaler_pid=os.getpid(), observed_ns=time.time_ns()))
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            action = "sent SIGKILL to verified crashed engine"
        except ProcessLookupError:
            action = "verified crashed engine exited before signal"
        marker = attempt / f"retry-{worker_pid}-{pid}.json"
        write_record(marker, dict(evidence=evidence.name, hang=witness.name, worker_pid=worker_pid, engine_pid=pid,
                                  dump_sha256=dump["sha256"], module=dump["module"], action=action))
        print(f"{FATAL_MESSAGE} worker={worker_pid} engine={pid} evidence={evidence}", file=sys.stderr, flush=True)
        return marker
    finally:
        os.close(fd)


def confirm_crash(path, attempt, worker_pid, started_ns, *, backend=None):
    match = re.fullmatch(r"matlab_crash_dump\.(\d+)(?:-\d+)?", path.name)
    if match is None:
        return None
    try:
        if path.lstat().st_mtime_ns < started_ns:
            return None
    except (FileNotFoundError, PermissionError):
        return None
    pid = int(match.group(1))
    initial = owned_engine(worker_pid, pid)
    if initial is None:
        return None
    backend = backend or pidfd_backend()
    if backend == "native":
        return _confirm_with_pidfd(path, attempt, initial, started_ns)
    if backend != "system-python" or worker_pid != os.getpid():
        return None
    # The helper is a direct child of the monitoring Python worker. It pins and
    # signals with a single kernel fd in its own interpreter; no PID kill fallback.
    cmd = [SYSTEM_PYTHON, "-I", "-S", "-B", str(Path(__file__).resolve()), "--owned-pidfd-helper",
           str(path), str(attempt), str(pid), str(initial["start_ticks"]), str(started_ns)]
    completed = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True)
    name = completed.stdout.strip()
    if not name:
        return None
    expected = f"retry-{worker_pid}-{pid}.json"
    if name != expected or not (attempt / expected).is_file():
        raise RuntimeError("native pidfd helper returned an inconsistent attestation")
    return attempt / expected


def helper_main(args):
    dump, attempt = map(Path, args[:2])
    pid, ticks, started_ns = map(int, args[2:])
    worker = os.getppid()
    if str(attempt) != os.environ.get(ATTEMPT_ENV) or attempt.stat().st_uid != os.getuid():
        raise RuntimeError("unexpected native worker attempt for pidfd helper")
    expected = owned_engine(worker, pid)
    if expected is None or expected["start_ticks"] != ticks:
        return
    ack = _confirm_with_pidfd(dump, attempt, expected, started_ns)
    if ack is not None:
        print(ack.name, flush=True)


def watch_native(attempt, root, started_ns):
    """Interrupt only after the exact owned crash. Elapsed time is never a kill criterion."""
    if sys.platform != "linux":
        return lambda: None
    backend = pidfd_backend()
    if not backend:
        raise RuntimeError("neither this Python nor /usr/bin/python3.11 can use native Linux pidfds")
    worker_pid = os.getpid()
    write_record(attempt / f"monitor-{worker_pid}.json", dict(worker_pid=worker_pid, python=sys.executable,
                 backend=backend, signal_python=SYSTEM_PYTHON if backend == "system-python" else sys.executable))
    print(f"native-worker pid={worker_pid} pidfd_backend={backend}", flush=True)
    finished = threading.Event()
    observed = []
    previous = signal.getsignal(signal.SIGUSR1)

    def interrupt(signum, frame):
        if observed:
            raise RuntimeError(f"{FATAL_MESSAGE} marker={observed.pop().name}")
        if callable(previous):
            previous(signum, frame)

    def watch():
        while not finished.wait(2.):
            try:
                # The observed R2025b crash writes to the user's home. Also
                # cover this worker's own startup cwd and model-copy directory.
                directories = dict.fromkeys((Path.home(), root, Path.cwd()))
                paths = [p for folder in directories for p in folder.glob("matlab_crash_dump.*")]
                paths.extend(root.glob("*/matlab_crash_dump.*"))
                for path in paths:
                    marker = confirm_crash(path, attempt, worker_pid, started_ns, backend=backend)
                    if marker:
                        observed.append(marker)
                        if not finished.is_set() and signal.getsignal(signal.SIGUSR1) is interrupt:
                            signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1)
                        return
            except Exception as exc:
                print(f"native crash monitor observation failed: {exc!r}", file=sys.stderr, flush=True)
    signal.signal(signal.SIGUSR1, interrupt)
    thread = threading.Thread(target=watch, name="native-crash-observer", daemon=True)
    thread.start()

    def close():
        finished.set()
        thread.join()
        signal.signal(signal.SIGUSR1, previous)
    return close


def _known_failure(exc, attempt):
    marks = []
    for path in attempt.glob("retry-*.json"):
        try:
            result = json.loads(path.read_bytes())
            name = result["evidence"]
            if re.fullmatch(r"assertion-\d+-\d+-\d+\.json", name) is None:
                continue
            verified = json.loads((attempt / name).read_bytes())
            engine, dump = verified["engine"], verified["dump"]
            module = _reported_module(engine, dump["missing_module"])
            token = f"{engine['worker_pid']}-{engine['pid']}-{engine['start_ticks']}"
            if name != f"assertion-{token}.json" or result["hang"] != f"hang-{token}.json":
                continue
            hang = json.loads((attempt / result["hang"]).read_bytes())
            waiter = hang.get("reporter_wait_before")
            reporter = hang["reporter"]
            if (hang.get("confirmation") != "reporter-owner-do_wait" or not waiter
                    or waiter != hang["reporter_wait_after"] or waiter["state"] != "S" or waiter["wchan"] != "do_wait"
                    or waiter["tid"] != reporter["owner_tid"] or waiter["start_ticks"] != reporter["owner_start_ticks"]
                    or reporter["pid"] not in waiter["children"]
                    or any(type(waiter[key]) is not int or waiter[key] < 0 for key in ("utime_ticks", "stime_ticks"))):
                continue
            if (result["worker_pid"] == engine["worker_pid"] and result["engine_pid"] == engine["pid"]
                    and re.fullmatch(r"[0-9a-f]{64}", dump["sha256"]) and result["dump_sha256"] == dump["sha256"]
                    and dump["assertion"] == ASSERTION and module is not None
                    and dump.get("module", module) == module == result.get("module", module)
                    and hang["reporter"]["dump_argv1"] == dump["path"] and hang["native_pulse"] is not None
                    and result["action"] in ("sent SIGKILL to verified crashed engine",
                                             "verified crashed engine exited before signal")
                    and path.name == f"retry-{engine['worker_pid']}-{engine['pid']}.json"):
                marks.append(path)
        except (ValueError, OSError, KeyError, TypeError):
            continue
    if not marks:
        return False
    message = str(exc).lower()
    # A sibling could independently fail scientific validation. A marker must
    # match this attempt and a worker/engine failure rather than a metrics error.
    if isinstance(exc, BrokenProcessPool):
        return True
    if any(FATAL_MESSAGE.lower() + " marker=" + p.name.lower() in message for p in marks):
        return True
    return (type(exc).__module__.startswith("matlab") and any(word in message for word in
            ("terminat", "disconnected", "connection", "unable to start matlab", "failed to start matlab")))


def run_attempts(study, session, *, training):
    for i in range(MAX_RETRIES + 1):
        attempt = session / f"attempt-{i}"
        attempt.mkdir(mode=0o700)
        os.environ[ATTEMPT_ENV] = str(attempt)
        started = time.time_ns()
        local = isolate(attempt, child=False)
        # Training uses spawned workers. Monitoring their MATLAB grandchildren
        # here would double-attribute an event; evaluation runs directly here.
        close = (lambda: None) if training else watch_native(attempt, local, started)
        try:
            return study()
        except Exception as exc:
            if i == MAX_RETRIES or not _known_failure(exc, attempt):
                raise
            write_record(attempt / "restart.json", dict(error_type=type(exc).__name__, error=str(exc),
                                                       next_attempt=i + 1))
            print(f"retrying native study from verified receipts after {attempt}", file=sys.stderr, flush=True)
        finally:
            close()


def main():
    from research.lfc_dual_pcc import run_study
    if (Path(run_study.__file__).resolve() != Path.cwd() / "research/lfc_dual_pcc/run_study.py"
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != SOURCE):
        raise RuntimeError(f"expected the pinned native study checkout at {SOURCE}")
    if "--help" in sys.argv or "-h" in sys.argv:
        return run_study.main()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("split", choices=("train", "primary", "replication"))
    parser.add_argument("arm", choices=("rule", "ppo", "full", "no_feedback"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--out", required=True, type=Path)
    for native_option in ("--ieee37", "--reference", "--weights", "--until"):
        parser.add_argument(native_option)
    options, _ = parser.parse_known_args()
    root = options.out.resolve()
    base = root / ".native-workers"
    base.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix="launch-", dir=base))
    write_record(session / "launch.json", dict(driver_pid=os.getpid(), argv=sys.argv[1:], source=SOURCE,
                                                wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    install_completion_publisher(run_study)

    def launch():
        if options.split != "train":
            witness = _deployed_module("native_admission_witness")
            witness.enter(root, options.split, options.arm, options.seed, SOURCE, publish_exclusive)
        return run_study.main()

    return run_attempts(launch, session, training=(options.split == "train"))


if __name__ == "__mp_main__":
    record_dir = Path(os.environ[ATTEMPT_ENV])
    started = time.time_ns()
    private = isolate(record_dir, child=True)
    atexit.register(watch_native(record_dir, private, started))
elif __name__ == "__main__":
    if sys.argv[1:2] == ["--owned-pidfd-helper"]:
        helper_main(sys.argv[2:])
    else:
        main()
