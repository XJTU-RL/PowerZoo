"""从平台根目录重建静态接线目录（dss-python 0.15.7）。

tar -C "$IEEE37_DIR" -cf - ieee37.dss IEEE37_BusXY.csv IEEELineCodes.DSS |
    python -m scripts.cases.feeder_catalog

研究仓 cadff2e3 的 three_ports.py、case_a_plant.py、case_a.json、
heterogeneous_feeders.py。仅提取接线，不重播工况，不提供电气运行读数。
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import dss

from envs.grid_common.session import _derived_node_order
from scripts import check_lfc34_coupling_inputs as native
from powerzoo.backends.opendss.mapping import catalog

ROOT = Path(__file__).resolve().parents[2]
PINS = {
    "ieee37.dss": "97c2571c1698be56c164d3b4c3a1c7a536df976631d3dba4d5108b8b44498b81",
    "IEEELineCodes.DSS": "4bc8e3a0b24ad7b1cb4321f1c3b6c8458b646dd3a83b3cd11cccc02444624cb2",
    "IEEE37_BusXY.csv": "e1af4a2e8667938db07ad8bd5704605d77bfea70678ecf89b255b2405f65afce",
}


class Snapshot:
    """为 mapping.catalog 暴露已编译电路的只读接口。"""

    def __init__(self, circuit):
        self.native = circuit
        self.bus_names = circuit.AllBusNames
        self.bus_phase_nodes = {
            name: [int(n) for n in circuit.Buses[name].Nodes if n in (1, 2, 3)]
            for name in self.bus_names
        }
        self.svgs = {}
        self.regulators = {}
        for name in circuit.RegControls.AllNames:
            if name.lower() != "none":
                circuit.RegControls.Name = name
                self.regulators[name] = SimpleNamespace(transformer=circuit.RegControls.Transformer)

    def read_property(self, key, prop):
        self.native.SetActiveElement(key)
        return self.native.ActiveCktElement.Properties(prop).Val

    def connection(self, key):
        self.native.SetActiveElement(key)
        obj = self.native.ActiveCktElement
        return dict(
            buses=obj.BusNames, enabled=obj.Enabled, terminals=obj.NumTerminals,
            phases=obj.NumPhases, conductors=obj.NumConductors,
            nodes=list(map(int, obj.NodeOrder)) if obj.Enabled else _derived_node_order(obj),
            open=[[bool(obj.IsOpen(t + 1, n + 1)) for n in range(obj.NumConductors)]
                  for t in range(obj.NumTerminals)],
        )


def describe(site, deck):
    ctx = dss.DSS.NewContext()
    ctx.AllowChangeDir = False
    if site == "IEEE34":
        native._configure(ctx, deck, (10., 0.))
        for name in ("batt1", "batt2"):
            ctx.Text.Command = f"Edit Storage.{name} enabled=yes"
        pv, bus, kv, kva, kw = "DualPCCPV", "832", 24.9, 10, 8
    else:
        ctx.Text.Command = f'Compile "{deck}"'
        buses, bus, kv = (["680"], "675", 4.16) if site == "IEEE13" else (["701", "730"], "709", 4.8)
        pv, kva, kw = "lfc", 5, 4
        for i, terminal in enumerate(buses, 1):
            rating = 4 / len(buses)
            ctx.Text.Command = (
                f"New Storage.lfc{i} phases=3 bus1={terminal}.1.2.3 conn=delta kv={kv} "
                f"kWrated={rating} kVA={rating} kWhrated={2*rating} dispmode=external"
            )
    ctx.Text.Command = (
        f"New PVSystem.{pv} phases=3 bus1={bus}.1.2.3 conn=delta kv={kv} "
        f"kVA={kva} Pmpp={kw} irradiance=1 %Pmpp=50 %cutin=0 %cutout=0 pf=1"
    )
    ctx.ActiveCircuit.Solution.Solve()
    devices = catalog(Snapshot(ctx.ActiveCircuit))
    for item in devices.values():
        if any(parent not in devices for parent in item.get("parents", [])):
            raise ValueError(item)
    return devices


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
            for entry in archive:
                if entry.isfile() and entry.name in PINS:
                    data = archive.extractfile(entry).read()
                    if sha256(data).hexdigest() != PINS[entry.name]:
                        raise ValueError(entry.name)
                    (folder / entry.name).write_bytes(data)
        if not all((folder / name).exists() for name in PINS):
            raise ValueError("IEEE37 输入不完整")
        shutil.copytree(ROOT / "node_systems/13Bus", folder / "13Bus")
        decks = {
            "IEEE34": native.archived_deck(ROOT, folder),
            "IEEE13": folder / "13Bus/IEEE13Nodeckt.dss",
            "IEEE37": folder / "ieee37.dss",
        }
        lines = ["// 只读接线目录。来源与重建见 scripts/cases/feeder_catalog.py。", "export const catalogs = {"]
        for site, deck in decks.items():
            devices = describe(site, deck)
            lines.append(f"  {site}: {{")
            for key, device in devices.items():
                value = json.dumps(device, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                lines.append(f'    {json.dumps(key)}: {value},')
            lines.append("  },")
        lines.append("};")
        (ROOT / "studio/web/feeder-catalog.js").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
