"""Public three-feeder API. The implementation belongs to the LFC environment."""

from importlib.util import find_spec
from pathlib import Path
import sys


def _check_checkout():
    # The IEEE34 collector reads a pinned Git tree, not a wheel's data directory.
    root = Path(__file__).resolve().parents[2]
    if (
        not (root / ".git").exists()
        or not (root / "scenarios/lfc/multifeeder").is_dir()
    ):
        raise RuntimeError("Native LFC requires an editable PowerZoo Git checkout")
    # Expose the source-only collector namespace after existing user packages.
    if str(root) not in sys.path:
        sys.path.append(str(root))
    for name in (
        "envs.lfc",
        "scripts.check_lfc34_coupling_inputs",
        "scripts.check_lfc34_flexible_load",
        "scripts.check_lfc34_operating_point",
        "scripts.check_lfc34_tap_hold",
        "scripts.check_lfc_123_coupling",
        "scripts.lfc_bus8_receiver",
    ):
        spec = find_spec(name)
        relative = name.replace(".", "/")
        path = relative + ("/__init__.py" if name == "envs.lfc" else ".py")
        if (
            spec is None
            or not spec.origin
            or Path(spec.origin).resolve() != root / path
        ):
            raise ImportError(f"{name} must resolve to {root / path}")


_check_checkout()

from envs.lfc.feeders import (
    PINS37,
    device_observations,
    feeder,
    local_plant,
    open_plants,
    thermal_evidence,
    topology,
    voltage,
)
from envs.lfc.multifeeder import (
    Decision,
    MultiFeederEnv,
    load_scenario,
    verify_topology,
)


def verify_inputs(*, ieee37=None, reference=None, weights=None, expected=None):
    """Check the exact model and optional input bytes without launching an engine."""
    import hashlib
    import json

    from scripts.check_lfc_123_coupling import ROOT, SCENARIO

    def checked(path, digest):
        actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"输入文件 SHA-256 不符：{path}")
        return actual

    model = json.loads(SCENARIO.read_bytes())
    result = {"model": checked(ROOT / model["model"], model["model_sha256"])}
    for label, path in (("reference", reference), ("weights", weights)):
        if path is not None:
            if not expected or label not in expected:
                raise ValueError(f"Missing registered digest for {label}")
            result[label] = checked(path, expected[label])
    if ieee37 is not None:
        circuit = Path(ieee37)
        if circuit.name != "ieee37.dss":
            raise ValueError("IEEE37 requires ieee37.dss")
        for name, digest in PINS37.items():
            result["ieee37" if name == circuit.name else name] = checked(
                circuit.parent / name, digest
            )
    return result


__all__ = [
    "Decision",
    "MultiFeederEnv",
    "load_scenario",
    "verify_topology",
    "verify_inputs",
    "device_observations",
    "topology",
    "open_plants",
    "local_plant",
    "feeder",
    "thermal_evidence",
    "voltage",
]
