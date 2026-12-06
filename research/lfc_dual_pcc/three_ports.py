"""Three independent incremental IEEE9 branches and separate native feeder instances."""
from contextlib import ExitStack
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts.check_lfc34_flexible_load import ROOT, native
from envs.lfc.diagnostics.ieee34_bus8 import ObservedReference
from .case_a_plant import CONFIG, feeder
from .heterogeneous_feeders import local_plant, voltage
from .phase_graph import PhaseGraph


SITES = ("IEEE34", "IEEE13", "IEEE37")
PULSES = dict(zip(SITES, (22, 26, 30)))


def configuration():
    cfg = json.loads(CONFIG.read_bytes())
    cfg.update(sites=list(SITES), phase_graph=True, disturbance_site=SITES[0],
               ramp_up=dict(zip(SITES, (6., 4., 4.))), storage_action_limit_kw=dict.fromkeys(SITES, 4.))
    cfg["storage"]["initial_soc"]["IEEE34"] = cfg["storage"]["initial_soc"]["A"]
    return cfg


class ThreePorts:
    def __init__(self, ieee37):
        self.ieee37 = Path(ieee37).resolve()

    def plant(self, deck, ref, cfg, site):
        if site == "IEEE34":
            return feeder(deck, ref, cfg, site)
        path = self.ieee37 if site == "IEEE37" else ROOT / "node_systems/13Bus/IEEE13Nodeckt.dss"
        return local_plant(path, cfg, site)

    def ports(self, source, wire):
        # Bus5 layout from db001612. The native archive validated the control
        # path and a remote frequency response, but did not meter this branch.
        with ZipFile(ROOT/source["model"]) as z:
            xml = ET.fromstring(z.read("simulink/systems/system_root.xml"))
        blocks = {b.get("SID"): b.get("Name") for b in xml.findall("Block")}
        edges = [{p.text for p in line.iter("P") if p.get("Name") in {"Src", "Dst"}} for line in xml.findall("Line")]
        required = [("1891#rconn:2","3686#lconn:1"), ("3689#out:1","3687#in:1"), ("3690#out:1","3688#in:1"),
                    ("3687#rconn:1","3686#lconn:2"), ("3688#rconn:1","3686#lconn:3")]
        if (blocks["1891"].split()[0] != "Bus5" or [blocks[k] for k in ("3689","3690")] != ["loadbus5p1","loadbus5q1"]
                or any(edges.count(set(e)) != 1 for e in required)):
            raise ValueError("third branch or control topology changed")
        return dict(IEEE34=wire["ports"]["A"], IEEE13=wire["ports"]["B"],
                    IEEE37=dict(bus=5, blocks=["loadbus5p1","loadbus5q1"], sensor="LFC37 branch meter",
                                anchor_kw_kvar=[20.,20.]))

    def instrument(self, eng, model):
        # Only the private in-memory copy is edited. Copy exactly the existing
        # Bus8 P/Q sensor, in series on the verified unbranched Bus5 load edge.
        eng.eval(f"""
            bus5 = get_param(Simulink.ID.getHandle('{model}:1891'),'PortHandles');
            load5 = get_param(Simulink.ID.getHandle('{model}:3686'),'PortHandles');
            sourceMeter = getfullname(Simulink.ID.getHandle('{model}:3652'));
            line5 = get_param(bus5.RConn(2),'Line');
            assert(line5 == get_param(load5.LConn(1),'Line'));
            meter5 = add_block(sourceMeter,'{model}/LFC37 branch meter','Position',[2600 680 2640 730]);
            ph5 = get_param(meter5,'PortHandles');
            delete_line(line5);
            add_line('{model}',bus5.RConn(2),ph5.LConn(1),'autorouting','on');
            add_line('{model}',ph5.RConn(1),load5.LConn(1),'autorouting','on');
            assert(get_param(bus5.RConn(2),'Line') == get_param(ph5.LConn(1),'Line'));
            assert(get_param(load5.LConn(1),'Line') == get_param(ph5.RConn(1),'Line'));
        """, nargout=0)


def intake(fleet, cfg, reference):
    result = {}
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        deck = native.archived_deck(ROOT, Path(tmp))
        ref = ObservedReference.read_report(reference.read_bytes())
        plants = {s: stack.enter_context(fleet.plant(deck, ref, cfg, s)) for s in SITES}
        for site, p in plants.items():
            graph = PhaseGraph(p)
            base = p.last
            options = p.candidates()
            room = max(p.base[0]-r["pcc"][0] for r in options if not r["veto"])
            plates = {}
            for dev in [*p.storage["devices"], p.pv["device"]]:
                if dev.lower().startswith("storage."):
                    expected = {"kWRated":p.storage["kw"], "kWhRated":p.storage["kwh"], "%reserve":100*p.storage["reserve"],
                                "%EffDischarge":100*p.storage["eta"]}
                else:
                    expected = {"Pmpp":p.pv["kw"], "kVA":p.pv["kva"]}
                observed = {prop: float(native._prop(p.c, dev, prop)) for prop in expected}
                if any(abs(expected[k] - observed[k]) > 1.e-6 for k in expected):
                    raise ValueError(f"{site} {dev} device nameplate differs")
                plates[dev] = dict(bus=list(p.c.ActiveCktElement.BusNames), phases=p.c.ActiveCktElement.NumPhases,
                                   nameplate=observed)
            readings = []
            for idx in (0, 2, 4, 0):
                r = p.execute(idx)
                readings.append(dict(index=idx, pcc=r["pcc"], delivered_kw=r["delivered_kw"],
                                     voltage_range=[min(r["voltage"].values()), max(r["voltage"].values())],
                                     battery_kw=r["battery_kw"], pv_kw=r["pv_kw"], soc=r["soc_after"],
                                     time_s=p.s, power_residual=r["balance"], max_loading=r.get("max_loading")))
            if readings[1]["delivered_kw"] < 3 or abs(readings[-1]["delivered_kw"]) > .05:
                raise ValueError(f"{site} DER response or neutral return")
            # Standalone no-load diagnostic on the disposable plant, holding
            # settled taps and existing capacitor banks; clear every load and DER.
            for name in list(p.c.AllElementNames):
                if name.lower().split(".")[0] in ("load", "generator", "storage", "pvsystem"):
                    p.ctx.Text.Command = f"Disable {name}"
            p.c.Solution.SolveNoControl()
            if not p.c.Solution.Converged:
                raise ValueError("no-load solve")
            no_load = voltage(p.c, site)
            result[site] = dict(base_pcc=p.base, base_voltage=[min(base["voltage"].values()),max(base["voltage"].values())],
                                stock_voltage=getattr(p, "original_voltage", None), base_soc=base["soc"],
                                windings=getattr(p, "windings", {}), initial_headroom_kw=room,
                                nameplates=plates, graph=graph.summary, action_reads=readings, no_load_pcc=(-p.c.TotalPower).tolist(),
                                no_load_voltage=[min(no_load.values()),max(no_load.values())])
    return result


class PortProbe:
    """Identification sequence only. The training coordinator uses learned heads."""
    def __init__(self, active):
        self.active = active

    def initialize(self, plants, emit):
        self.emit = emit

    def dispatch(self, slot, now, freq_time, error, plants):
        target = {s: 4. if self.active and PULSES[s] <= slot < PULSES[s]+2 else 0. for s in plants}
        actions = {s: 2 if t else 0 for s,t in target.items()}
        self.emit(dict(phase="probe_dispatch", slot=slot, effective_s=now, target_kw=target, action=actions))
        return target, actions

    def receive(self, frame, plants):
        pass

    def meter_probe(self, slot, targets):
        # Independent VAR input pulse after the three metered battery interventions.
        for site, first in zip(SITES, (34, 37, 40)):
            if self.active and first <= slot < first+2:
                targets[site][1] += 4.
