"""拆分方向、控制权、气象、工作区与真实同一帧对照。"""

import ast
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

import pytest

from powerzoo.api import open_distribution
from powerzoo.contracts.distribution import DistributionBackend
from studio.backend import Sessions
from studio.workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        if isinstance(node, ast.ImportFrom) and not node.level:
            yield node.module


def test_separation():
    for folder in ("powerzoo/core", "powerzoo/contracts"):
        for path in (ROOT / folder).rglob("*.py"):
            for module in imports(path):
                assert module.split(".")[
                    0
                ] in sys.stdlib_module_names or module.startswith(
                    folder.replace("/", ".") + "."
                ), (
                    path,
                    module,
                )
    for folder in ("powerzoo", "envs", "utils", "evaluation", "runners"):
        for path in (ROOT / folder).rglob("*.py"):
            if (
                path.relative_to(ROOT).as_posix()
                == "envs/distribution_sandbox/__main__.py"
            ):
                continue
            assert not any(m.split(".")[0] == "studio" for m in imports(path)), path
    for path in (ROOT / "studio").rglob("*.py"):
        for module in imports(path):
            assert module.split(".")[0] in sys.stdlib_module_names or module.startswith(
                ("studio.", "powerzoo.contracts.", "powerzoo.core.", "powerzoo.api")
            ), (path, module)


def test_imports_and_external_provider(monkeypatch):
    from studio import providers

    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
import powerzoo.core.device_data, powerzoo.core.diagnosis, powerzoo.core.scenarios
from studio.backend import LocalServer
assert not {"dss","torch","envs","utils","powerzoo.backends"}.intersection(sys.modules)
""",
        ],
        cwd=ROOT,
        check=True,
    )

    class Entry:
        def load(self):
            return lambda: DistributionBackend(
                "fixture", ("fixture",), lambda: None, lambda: None
            )

    monkeypatch.setattr(providers, "entry_points", lambda **kw: (Entry(),))
    with closing(providers.connect("fixture")) as backend:
        assert backend.networks == ("fixture",)
    with pytest.raises(ValueError):
        DistributionBackend("old", ("fixture",), lambda: None, lambda: None, version=0)


@pytest.mark.parametrize("network", ["13Bus", "34Bus", "123Bus"])
def test_native_and_takeover(network):
    with closing(open_distribution()) as backend, closing(
        backend.create(network=network, mode="native")
    ) as box:
        first = box.frame
        assert first["indicators"]["missing"] == 0
        assert abs(first["balance_kw"]) < 1e-3
        if network == "13Bus":
            assert first["indicators"]["min_pu"] == pytest.approx(0.95965398, abs=2e-6)
            assert first["indicators"]["violations"] == 2
            assert first["load"] == pytest.approx(first["demand_kw"], abs=1e-3)
            assert [first["values"][f"RegControl.reg{i}"] for i in range(1, 4)] == [
                25,
                22,
                25,
            ]
            report = backend.diagnose(
                backend.create, box, bus="Bus.rg60", phase=1, group="controls"
            )
            assert report["results"] and not report["failed"]
        with pytest.raises(ValueError, match="接管"):
            box.run("preview", key=first["locked"][0], value=0)
        with pytest.raises(ValueError):
            box.run("controller", mode="happo")
        assert first is box.frame
        manual = box.run("controller", mode="manual")
        assert manual["readings"] == first["readings"]
        assert manual["case_hash"] != first["case_hash"]
        base = box.run("reset")
        if network == "13Bus":
            assert base["indicators"]["min_pu"] == pytest.approx(0.90335245, abs=2e-6)
            assert base["load"] < base["demand_kw"] == 3466
        controlled = box.run("controller", mode="native")
        assert controlled["readings"] == first["readings"]
        assert box.run("step")["seconds"] == box.description()["step"]
        assert box.run("undo")["case_hash"] == controlled["case_hash"]


def test_reference_and_file_transactions(tmp_path):
    source = ROOT / "node_systems/13Bus/network.dss"
    original = source.read_bytes()
    with closing(open_distribution()) as backend:
        pool = Sessions(backend.create, backend.networks, workspace=Workspace(tmp_path))
        try:
            ref = pool.handle("open", wind=False, edition="reference", mode="native")
            devices = ref["model"]["devices"]
            assert "Storage.batt1" not in devices
            assert [
                devices["Load." + k]["load_model"] for k in ("646", "692", "611", "652")
            ] == ["2", "5", "5", "2"]
            assert ref["frame"]["losses"][0] == pytest.approx(112.39142, abs=1e-3)
            a = pool.handle("open", wind=False)
            b = pool.handle("open", wind=False)
            assert a["model"]["sha"] != ref["model"]["sha"]
            line = "Line.650632"
            assert a["model"]["devices"][line]["rating_grade"] == "D"
            plan = dict(
                a["model"]["plan"], changes=[dict(id=line, values={"NormAmps": 520})]
            )
            data = pool.handle("model", a["token"], 1, plan=plan)
            assert data["model"]["devices"][line]["rating_grade"] == "C"
            path = tmp_path / data["model"]["parameter_file"]
            assert json.loads(path.read_text(encoding="utf-8")) == plan
            with pytest.raises(ValueError, match="变更"):
                pool.handle("defaults", b["token"], 1)
            plan["changes"][0]["values"]["NormAmps"] = 565
            path.write_text(json.dumps(plan), encoding="utf-8")
            data = pool.handle("reload", a["token"], 2)
            assert data["model"]["devices"][line]["normal_a"] == 565
            final = pool.handle("defaults", a["token"], 3)
            assert final["frame"]["readings"] == a["frame"]["readings"]
            assert not json.loads(path.read_text(encoding="utf-8"))["changes"]
        finally:
            pool.expire(0)
    assert original == source.read_bytes()


def test_weather_is_portable_and_retains_time_basis():
    with closing(open_distribution()) as backend:
        pool = Sessions(backend.create, backend.networks)
        try:
            a = pool.handle("open", wind=False, weather=True)
            b = pool.handle(
                "open", a["token"], 1, carry=True, network="34Bus", wind=False
            )
            for key in ("speed", "sun", "panel", "ambient", "direction"):
                assert a["frame"]["weather"][key] == b["frame"]["weather"][key]
            assert "Generator.wind" not in b["model"]["devices"]
            series = pool.handle("export_weather", b["token"], 1)["series"]
            pool.handle("scenario", b["token"], 1, series=series)
            c = pool.handle(
                "open", b["token"], 2, carry=True, network="123Bus", wind=False
            )
            assert pool.handle("export_weather", c["token"], 1)["series"] == series
        finally:
            pool.expire(0)
