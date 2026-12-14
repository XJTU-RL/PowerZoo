"""Native IEEE13 and three-wire IEEE37 local plants for the three-port experiment."""

import math

import numpy as np

from .ieee34 import Feeder
from .ieee37_voltage import read_ieee37_line_line
from .measurements import node, thermal_evidence


DESIGNS = {
    "IEEE13": dict(buses=["680"], pv_bus="675", kv=4.16, loadmult=0.6),
    "IEEE37": dict(buses=["701", "730"], pv_bus="709", kv=4.8, loadmult=0.6),
}


def phasors(raw):
    a = np.ascontiguousarray(raw)
    return a if np.iscomplexobj(a) else a.view(np.complex128)


def voltage(c, site):
    if site == "IEEE37":
        # The graph row for conductor 1/2/3 carries the outgoing AB/BC/CA
        # voltage magnitude. The graph's Yprim still uses individual conductors.
        ll = read_ieee37_line_line(c)["buses"]
        return {
            node(b, i): row["pairs"][pair]["magnitude_pu"]
            for b, row in ll.items()
            for i, pair in enumerate(("AB", "BC", "CA"), 1)
        }
    result = {}
    for name in c.AllBusNames:
        bus = c.Buses[name]
        for ph, v in zip(bus.Nodes, phasors(bus.puVoltages), strict=True):
            if ph in (1, 2, 3):
                result[node(name, ph)] = float(abs(v))
    return result


def tap_state(c):
    result = {}
    for reg in c.RegControls.AllNames:
        c.RegControls.Name = reg
        name, winding = c.RegControls.Transformer, c.RegControls.Winding
        c.Transformers.Name = name
        c.Transformers.Wdg = winding
        result[name] = [winding, c.RegControls.TapNumber, c.Transformers.Tap]
    return result


def inspect_delta(c):
    windings = {}
    for tr, terminals in {
        "reg1a": ["799.1.2", "799r.1.2"],
        "reg1c": ["799.3.2", "799r.3.2"],
        "subxf": ["sourcebus", "799"],
        "xfm1": ["709", "775"],
    }.items():
        c.Transformers.Name = tr
        e = c.ActiveCktElement
        if list(e.BusNames) != terminals:
            raise ValueError(f"incorrect IEEE37 transformer terminals: {tr}")
        windings[tr] = []
        for w in (1, 2):
            c.Transformers.Wdg = w
            if not c.Transformers.IsDelta:
                raise ValueError(f"incorrect IEEE37 winding connection: {tr}")
            windings[tr].append([terminals[w - 1], c.Transformers.kV, c.Transformers.kVA])
    for load in c.Loads.AllNames:
        c.Loads.Name = load
        if not c.Loads.IsDelta:
            raise ValueError("unexpected grounded load in three-wire IEEE37")
    return windings


class NativePlant(Feeder):
    def __init__(self, ctx, path, cfg, site):
        self.ctx, self.cfg, self.site = ctx, cfg, site
        spec = DESIGNS[site]
        self.s, self.previous, self.history = 0, 0.0, []
        ctx.Text.Command = f"Compile [{path}]"
        c = self.c = ctx.ActiveCircuit
        c.Solution.Solve()
        stock_volts = voltage(c, site).values()
        self.original_voltage = [min(stock_volts), max(stock_volts)]
        self.windings = inspect_delta(c) if site == "IEEE37" else {}
        ctx.Text.Command = f'Set LoadMult={spec["loadmult"]}'
        ctx.Text.Command = "Set tolerance=0.00000001 maxiterations=100"
        c.Solution.Solve()
        if not c.Solution.Converged or not c.Solution.ControlActionsDone:
            raise ValueError("unsettled distribution working point")
        self.taps = tap_state(c)
        ctx.Text.Command = "Set controlmode=off"
        c.Solution.StepSize = 1.0
        self.storage = dict(
            devices=[], kw=4.0 / len(spec["buses"]), kwh=8.0 / len(spec["buses"]), eta=0.95, reserve=0.1
        )
        st = self.storage
        for idx, bus in enumerate(spec["buses"], 1):
            dev = f"Storage.lfc{idx}"
            st["devices"].append(dev)
            ctx.Text.Command = (
                f"New {dev} phases=3 bus1={bus}.1.2.3 conn=delta kv={spec['kv']} "
                f"kWrated={st['kw']} kVA={st['kw']} kWhrated={st['kwh']} %stored=55 "
                "%reserve=10 %EffDischarge=95 %idlingkW=0 dispmode=external state=idling kvar=0"
            )
        self.pv = dict(device="PVSystem.lfc", kw=4.0, kva=5.0, base_kw=2.0)
        ctx.Text.Command = (
            f"New PVSystem.lfc phases=3 bus1={spec['pv_bus']}.1.2.3 conn=delta kv={spec['kv']} "
            "kVA=5 Pmpp=4 irradiance=1 %Pmpp=50 %cutin=0 %cutout=0 pf=1"
        )
        self.graph_ratings = {}
        self.expected_nodes = len(c.AllNodeNames)
        self.last = self.probe(0, observe=True)
        if self.last["veto"] or not all(abs(s - 0.55) < 1.0e-8 for s in self.soc()):
            raise ValueError(f"invalid {site} base: {self.last['veto']}")
        self.base = self.last["pcc"][:]

    def probe(self, idx, *, observe=False):
        b, v = self.action(idx)
        st = self.storage
        if b > st["kw"] * len(st["devices"]):
            return {"veto": ["inverter"]}
        reason = self.precheck(idx)
        if reason:
            return {"veto": [reason]}
        before = self.soc()
        for dev in st["devices"]:
            self.ctx.Text.Command = (
                f"Edit {dev} %discharge={100*b/(len(before)*st['kw'])} "
                f"state={'discharging' if b else 'idling'} kvar=0"
            )
        self.ctx.Text.Command = f"Edit PVSystem.lfc %Pmpp={25*(v+2)}"
        self.c.Solution.SolveNoControl()
        c = self.c
        if (
            not c.Solution.Converged
            or before != self.soc()
            or tap_state(c) != self.taps
            or abs(c.Solution.dblHour * 3600 - self.s) > 1.0e-7
        ):
            raise ValueError("preview changed time, SOC, taps or failed solve")
        volts = voltage(c, self.site)
        injections, terminal, total, loading = {}, {}, 0j, 0.0
        for full in c.AllElementNames:
            c.SetActiveElement(full)
            e = c.ActiveCktElement
            if not e.Enabled:
                continue
            name = full.lower()
            powers = phasors(e.Powers).reshape(e.NumTerminals, e.NumConductors)
            total += powers.sum()
            terminal[name] = powers[0].sum()
            if name.startswith("line."):
                loading = max(loading, abs(phasors(e.Currents)).max() / e.NormalAmps)
            elif name.startswith("transformer."):
                amps = abs(phasors(e.Currents)).reshape(powers.shape)
                for i, winding in enumerate(powers):
                    c.Transformers.Name = name.split(".")[1]
                    c.Transformers.Wdg = i + 1
                    kva, kv = c.Transformers.kVA, c.Transformers.kV
                    self.graph_ratings[f"{c.Transformers.Name}:{i+1}"] = (None, kva, kv)
                    rated_a = kva / (kv * (math.sqrt(3.0) if e.NumPhases == 3 else 1.0))
                    loading = max(loading, abs(winding.sum()) / kva, amps[i].max() / rated_a)
            elif observe and not name.startswith("vsource."):
                phases = np.asarray(e.NodeOrder).reshape(powers.shape)
                for bus, ns, pq in zip(e.BusNames, phases, powers, strict=True):
                    for ph, power in zip(ns, pq, strict=True):
                        if ph in (1, 2, 3):
                            k = node(bus, ph)
                            injections[k] = injections.get(k, 0j) + power
        if not np.isfinite([total.real, total.imag, loading, *volts.values()]).all() or abs(total) > 0.02:
            raise ValueError(f"nonfinite or unbalanced DSS result: {total}")
        batt = [-terminal[d.lower()].real for d in st["devices"]]
        pv = -terminal[self.pv["device"].lower()].real
        veto = []
        if min(volts.values()) < 0.95 or max(volts.values()) > 1.05:
            veto.append("voltage")
        if loading > 1.00001:
            veto.append("thermal")
        if (
            max(abs(p - b / len(before)) for p in batt) > 0.05
            or abs(pv - (2 + v)) > 0.05
            or any(abs(terminal[d.lower()]) > st["kw"] + 0.001 for d in st["devices"])
            or abs(terminal["pvsystem.lfc"]) > self.pv["kva"] + 0.001
        ):
            veto.append("terminal")
        # Preserve the candidate thermal veto. Meter the solved action separately for the study trace.
        thermal = thermal_evidence(c, detailed=self.s == 0) if observe else {"max_loading": float(loading)}
        return dict(
            veto=veto,
            soc=before,
            pcc=(-np.array(c.TotalPower)).tolist(),
            voltage=volts,
            battery_kw=batt,
            pv_kw=float(pv),
            balance=[total.real, total.imag],
            **thermal,
            phase_pq={k: [z.real, z.imag] for k, z in injections.items()},
        )

    def execute(self, idx):
        row = self.probe(idx, observe=True)
        if row["veto"]:
            raise ValueError(f"device action rejected: {row['veto']}")
        self.c.Solution.FinishTimeStep()
        self.s += 1
        after = self.soc()
        for u, w, power in zip(row["soc"], after, row["battery_kw"], strict=True):
            if (
                abs((w - u) * self.storage["kwh"] + power / (3600 * self.storage["eta"])) > 0.00005
                or w < self.storage["reserve"]
            ):
                raise ValueError("storage energy balance")
        if abs(self.c.Solution.dblHour * 3600 - self.s) > 1.0e-7 or tap_state(self.c) != self.taps:
            raise ValueError("physical feeder clock or regulator moved unexpectedly")
        self.previous = sum(self.cfg["actions_battery_pv_kw"][idx])
        self.history.append(idx)
        row.update(action=idx, end_local_s=self.s, soc_after=after, delivered_kw=self.base[0] - row["pcc"][0])
        self.last = row
        return row
