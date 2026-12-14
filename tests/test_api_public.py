"""Public entry points must be usable without an active MATLAB process."""

import subprocess
import sys

import pytest

from powerzoo.api import API_VERSION, make_env
from powerzoo.api.lfc import (
    MultiFeederEnv,
    load_scenario,
    verify_inputs,
    verify_topology,
)


def test_native_entry_and_input_identity(tmp_path):
    assert API_VERSION == 1
    cfg = load_scenario()
    assert verify_inputs()["model"] == verify_topology()["model_sha256"]
    with make_env(
        "lfc/multifeeder-v1",
        cfg=cfg,
        event=cfg["events"]["development"],
        reference=tmp_path / "ref",
        ieee37=tmp_path / "ieee37.dss",
    ) as env:
        assert isinstance(env, MultiFeederEnv)
    with pytest.raises(ValueError, match="Unknown"):
        make_env("unsupported")
    data = tmp_path / "weight"
    data.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_inputs(weights=data, expected={"weights": "0" * 64})


def test_replay_import_does_not_load_simulators():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from powerzoo.api import replay, export_paper, export_case; "
                "assert not set(sys.modules).intersection({'torch', 'dss', 'matlab', 'envs'})"
            ),
        ],
        check=True,
    )
