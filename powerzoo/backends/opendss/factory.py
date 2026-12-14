"""在线运行时由 CLI 装配的 PowerZoo 会话工厂。"""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from envs.grid_common.session import DSSSession
from utils.config_pipeline import ConfigLoader

from .reference import reference_input, ratings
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


def create(
    wind=False,
    network="13Bus",
    weather=False,
    plan=None,
    *,
    edition="research",
    mode="manual",
    policies=None,
    climate=None,
    environment=None,
    data_root=None,
    initial_version=0,
    step_s=3600,
):
    if edition != "research" and not (edition == "reference" and network == "13Bus"):
        raise ValueError("该网络没有所选版本")
    if type(step_s) is not int or step_s not in (60, 300, 900, 3600):
        raise ValueError("时标须为 1、5、15 或 60 分钟")
    options = dict(
        step_s=step_s,
        edition=edition,
        mode=mode,
        policies=policies,
        climate=climate,
        environment=environment,
        data_root=data_root,
        initial_version=initial_version,
    )
    base = _build(network, wind, weather, [], **options)
    if plan is None:
        return base
    try:
        from powerzoo.core.operations import audit

        commands, checks, ids, svg_elements = compile_plan(plan, base)
        provenance = audit(base.parameters, plan["changes"])
    except Exception:
        base.close()
        raise
    if not commands:
        return base
    base.close()
    candidate = _build(
        network,
        wind,
        weather,
        commands,
        svg_elements=svg_elements,
        plan=plan,
        **options,
    )
    try:
        verify_model(candidate, checks, ids, svg_elements=svg_elements)
        candidate.provenance = provenance
        ratings(candidate.devices, network, plan["changes"])
        return candidate
    except Exception:
        candidate.close()
        raise


def _build(
    network,
    wind,
    weather,
    commands,
    *,
    edition,
    data_root,
    step_s,
    svg_elements=(),
    **options,
):
    experiment, wind_bus, solar_bus, solar_kv = NETWORKS[network]
    loader = ConfigLoader(base_path=data_root)
    args = loader.load(experiment=f"configs/experiments/{experiment}.yaml").env_args
    folder = loader.base_path / args["dss_folder"]
    overlays = list(args["overlays"])
    with TemporaryDirectory() as temporary:
        if wind or weather or commands or edition == "reference":
            folder = Path(shutil.copytree(folder, Path(temporary) / "grid"))
        if edition == "reference":
            reference_input(folder / args["dss_file"])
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
            step_s,
            svg_elements=svg_elements,
        )
    try:
        box = Sandbox(
            session,
            [args["voltage_min"], args["voltage_max"]],
            network,
            edition=edition,
            **options,
        )
        ratings(box.devices, network, [])
        return box
    except Exception:
        session.close()
        raise
