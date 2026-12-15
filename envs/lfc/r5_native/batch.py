"""Run a gated batch against one temporary IEEE9 Simulink copy."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from envs.lfc.multifeeder.scenario import _source
from scripts.check_lfc_123_coupling import _copy_model

from . import DT, START, commands, measure, read_trace


PREF1_MW = 80.88696  # Secant calibration of the original 76.4 MW swing-machine input.
HELPERS = ("r5_setup.m", "r5_sources.m", "r5_trial.m", "r5_replay.m")


@contextmanager
def private_copy(*, replay_folder=None):
    """Always start an independent engine, never change an existing MATLAB session."""
    import matlab
    import matlab.engine

    with TemporaryDirectory(prefix="ieee9-r5-") as directory:
        folder = Path(directory)
        name = _copy_model(_source(), folder)
        for helper in HELPERS:
            shutil.copyfile(Path(__file__).with_name(helper), folder / helper)
        engine = matlab.engine.start_matlab("-singleCompThread")
        try:
            engine.cd(directory, nargout=0)
            engine.load_system(name, nargout=0)
            checked = engine.r5_setup(name, nargout=1)
            if checked["frequencyFields"] != 58 or checked["step"] != DT:
                raise ValueError("unexpected native 50 Hz model or solver step")
            engine.r5_sources(name, nargout=0)
            engine.eval(
                f"r5ref=Simulink.ID.getHandle('{name}:3198');"
                f"set_param(r5ref,'Value','{PREF1_MW}/247.5');"
                f"assert(strcmp(get_param(r5ref,'Value'),'{PREF1_MW}/247.5'));",
                nargout=0,
            )
            engine.set_param(name, "FastRestart", "on", nargout=0)

            def run(rows, destination):
                engine.r5_trial(
                    name, matlab.double(rows), str(destination.resolve()), nargout=0
                )

            yield run
            if replay_folder is not None:
                # Only reached when all batch gates passed. Preserve absolute
                # input CSVs and validated response files outside the copy.
                path = Path(replay_folder).resolve()
                blank = engine.readmatrix(str(path / "blank.csv"))
                engine.r5_replay(name, str(path), blank, nargout=0)
        finally:
            engine.quit()


def run_batch(directory, cases, *, session=private_copy):
    """Run an empty calibration first and verify pre-step evidence for each case.

    cases maps a filename stem to (positive demand step in MW, PCC change list).
    A failed batch retains all original input and output files for diagnosis.
    """
    directory = Path(directory)
    if not cases or any(not name.isidentifier() or name == "blank" for name in cases):
        raise ValueError("expected nonempty, uniquely named replay cases")
    batch = {"blank": commands(0.0)}
    for name, (step, pcc) in cases.items():
        batch[name] = commands(step, pcc)
    directory.mkdir(exist_ok=False, parents=True)
    source = _source()
    manifest = dict(
        model_sha256=source["model_sha256"],
        pref1_mw=PREF1_MW,
        step_s=DT,
        commands_s_w_var=batch,
    )
    (directory / "inputs.json").write_text(
        json.dumps(manifest, allow_nan=False, indent=2), encoding="utf-8"
    )
    results = {}
    with session() as run:
        for name, rows in batch.items():
            dest = directory / f"{name}.csv"
            run(rows, dest)
            samples = read_trace(dest)
            summary = measure(samples)
            if name == "blank":
                baseline = samples
            prefix = max(
                abs(v - w)
                for (t, v), (_, w) in zip(samples, baseline, strict=True)
                if 20 <= t < START
            )
            summary.update(
                prefix_difference_hz=prefix,
                sha256=sha256(dest.read_bytes()).hexdigest(),
            )
            results[name] = summary
            (directory / f"{name}.json").write_text(
                json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8"
            )
            if not summary["warm_ok"] or prefix > 1e-6:
                raise ValueError(f"{name} failed 50 Hz warmup or common prefix")
    return results
