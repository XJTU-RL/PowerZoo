"""Studio 独立分发和在线适配边界。"""

from pathlib import Path
import subprocess
import sys

from studio.backend import WEB, ASSETS
from studio.contracts import load_recording

ROOT = Path(__file__).resolve().parents[1]


def test_standalone_no_site_packages():
    check = """
from studio.backend import LocalServer
import sys
with LocalServer(0, None, ()) as server:
    assert server.recording()["model"]["network"] == "13Bus"
assert not {"dss", "torch", "envs", "utils", "studio.adapters"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", check], cwd=ROOT, check=True)


def test_legacy_paths_and_assets():
    from envs.distribution_sandbox.__main__ import create
    from studio.adapters.powerzoo import create as factory

    assert create is factory
    assert all((WEB / asset).is_file() for asset in ASSETS.values())
    assert load_recording(WEB / "demo.json.gz")["schema"] == 1


def test_solar_cycle_and_city_loads():
    import pytest
    from studio.adapters.powerzoo import create

    b = create(weather=True)
    try:
        params = dict(b.frame["weather"]["settings"], cycle=True, schedule=True)
        noon = b.run("weather", **params)
        assert noon["weather"]["sun"] == 800
        night = b.run("weather", **dict(params, start_hour=23, spread=100))
        assert night["weather"]["sun"] == 0
        assert abs(night["readings"]["PVSystem.solar"]["powers"][0][0]) < 1e-6
        assert night["load"] < noon["load"]
        assert night["seconds"] == noon["seconds"] == 0
        midnight = b.run("step")
        assert midnight["weather"]["hour"] == 0
        assert midnight["seconds"] == 3600
        assert b.run("undo")["weather"] == night["weather"]
        with pytest.raises(ValueError):
            b.run("weather", **dict(params, start_hour=24))
        assert (
            b.run("weather", **dict(params, start_hour=23, cycle=False))["weather"][
                "sun"
            ]
            == 800
        )
    finally:
        b.close()
