"""在线运行时由 CLI 装配的 PowerZoo 会话工厂。"""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from envs.powergrid.session import DSSSession
from utils.config_pipeline import ConfigLoader

from .simulation import Sandbox
from .modeling import compile_plan, verify_model

NETWORKS = {
    "13Bus": ("vvc_13bus_smoke", "680", "633", 4.16),
    "123Bus": ("vvc_123bus_smoke", "67", "300", 4.16),
    "34Bus": ("vvc_34bus_smoke", "890", "844", 24.9),
}


def add_sources(folder, curves, wind_bus, solar_bus, solar_kv, weather):
    commands = [
        f"New Generator.wind bus1={wind_bus}.1.2.3 phases=3 kV=4.16 kW=0 kvar=0 kVA=600 model=1 status=fixed"
    ]
    if weather:
        commands.extend(
            [
                curves.read_text(encoding="utf-8"),
                f"New PVSystem.solar phases=3 bus1={solar_bus}.1.2.3 kV={solar_kv} kVA=400 Pmpp=360 pf=1"
                " %cutin=0 %cutout=0 P-TCurve=MyPvsT EffCurve=MyEff",
            ]
        )
    name = "hybrid.dss" if weather else "wind.dss"
    (folder / name).write_text("\n".join(commands), encoding="utf-8")
    return name


def create(wind=False, network="13Bus", weather=False, plan=None):
    base = _build(network, wind, weather, [])
    if plan is None:
        return base
    try:
        commands, checks, ids, svg_elements = compile_plan(plan, base)
    except Exception:
        base.close()
        raise
    if not commands:
        return base
    base.close()
    candidate = _build(network, wind, weather, commands, svg_elements=svg_elements)
    try:
        verify_model(candidate, checks, ids, svg_elements=svg_elements)
        candidate.plan = plan
        return candidate
    except Exception:
        candidate.close()
        raise


def _build(network, wind, weather, commands, svg_elements=()):
    experiment, wind_bus, solar_bus, solar_kv = NETWORKS[network]
    loader = ConfigLoader()
    args = loader.load(experiment=f"configs/experiments/{experiment}.yaml").env_args
    folder = loader.base_path / args["dss_folder"]
    overlays = list(args["overlays"])
    with TemporaryDirectory() as temporary:
        if wind or weather or commands:
            folder = Path(shutil.copytree(folder, Path(temporary) / "grid"))
        if wind or weather:
            curves = loader.base_path / "node_systems/34Bus_PV/pv_physics.dss"
            overlays.append(
                add_sources(folder, curves, wind_bus, solar_bus, solar_kv, weather)
            )
        if commands:
            (folder / "studio.dss").write_text("\n".join(commands), encoding="utf-8")
            overlays.append("studio.dss")
        session = DSSSession(
            folder,
            args["dss_file"],
            overlays,
            args["data"]["step_seconds"],
            svg_elements=svg_elements,
        )
    try:
        return Sandbox(session, [args["voltage_min"], args["voltage_max"]], network)
    except Exception:
        session.close()
        raise
