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
