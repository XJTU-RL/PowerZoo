"""独立教学后端。三相平衡、恒功率、单段串联阻抗的前推回代。"""

from hashlib import sha256
import json
from powerzoo.contracts.distribution import DistributionBackend

BASE = 2400
Z = 0.42 + 0.31j
LOAD = 750 + 300j
PH = [1, 2, 3]
MODEL = sha256(repr((BASE, Z, LOAD)).encode()).hexdigest()


def pq(s):
    return [s.real, s.imag]


def element(kind, *buses, **args):
    return dict(
        kind=kind,
        parents=["Bus." + k for k in buses],
        nodes=PH * len(buses),
        buses=list(buses),
        phases=3,
        conductors=3,
        terminals=len(buses),
        enabled=True,
        open=[[False] * 3 for _ in buses],
        **args
    )


def measurement(amps, *ports):
    return dict(
        powers=list(map(pq, ports)),
        conductor_pq=[pq(s / 3) for s in ports for _ in PH],
        currents_a=[amps] * 3 * len(ports),
    )


def solve(mult):
    voltage = BASE
    load = LOAD * mult
    for _ in range(50):
        current = (load * 1000 / (3 * voltage)).conjugate()
        updated = BASE - Z * current
        if abs(updated - voltage) < 1e-10:
            break
        voltage = updated
    else:
        raise ValueError("前推回代未收敛")
    grid = 3 * BASE * current.conjugate() / 1000
    loss = grid - load
    pu = abs(updated) / BASE
    amps = abs(current)

    def bus(v):
        return dict(
            voltage=dict.fromkeys(PH, v),
            status=dict.fromkeys(PH, "低压" if v < 0.95 else "正常"),
            vuf_pct=0,
            line_voltage=dict.fromkeys((12, 23, 13), v),
        )

    rows = {
        "Bus.source": bus(1),
        "Bus.end": bus(pu),
        "Vsource.grid": measurement(amps, -grid),
        "Load.plant": measurement(amps, load),
        "Line.main": dict(
            measurement(amps, grid, -load),
            closed=True,
            losses=pq(loss),
            loading_pu=amps / 160,
            normal_amps=160,
        ),
    }
    request = dict(kw=load.real, kvar=load.imag)
    return dict(
        readings=rows,
        grid=pq(grid),
        load=load.real,
        losses=pq(loss),
        converged=True,
        mode="manual",
        values={"Load.plant": mult},
        nominal_kw=LOAD.real,
        demand_kw=load.real,
        trace={
            "Load.plant": dict(requested=request, applied=request, measured=request)
        },
        locked=[],
        decision=None,
        weather=None,
        interval=None,
        multipliers={},
        balance_kw=grid.real - load.real - loss.real,
        indicators=dict(
            min_pu=pu,
            max_pu=1,
            violations=3 * int(pu < 0.95),
            missing=0,
            loss_kw=loss.real,
        ),
    )


class Radial:
    def __init__(
        self,
        *,
        network="Radial",
        mode="manual",
        wind=False,
        weather=False,
        edition="research",
        plan=None
    ):
        if (
            network != "Radial"
            or mode != "manual"
            or wind
            or weather
            or edition != "research"
            or plan
        ):
            raise ValueError("示例只支持手动平衡网络")
        self.version = 0
        self.history = []
        self.run("reset")

    def description(self):
        scale = dict(min=0, max=2, step=0.01, initial=1, label="工厂倍率")
        devices = {
            "Bus." + k: dict(kind="Bus", xy=[x, 0], nodes=PH, base_kv=BASE / 1000)
            for k, x in (("source", 0), ("end", 150))
        }
        devices.update(
            {
                "Line.main": element(
                    "Line",
                    "source",
                    "end",
                    normal_a=160,
                    switch=False,
                    rating_grade="C",
                    rating_source="教学假设",
                ),
                "Load.plant": element(
                    "Load",
                    "end",
                    kw=LOAD.real,
                    kvar=LOAD.imag,
                    profile="工厂",
                    load_model="PQ",
                ),
                "Vsource.grid": element("Vsource", "source"),
            }
        )
        return dict(
            devices=devices,
            modes=["manual"],
            controls={"Load.*": scale, "Load.plant": scale},
            network="Radial",
            step=3600,
            preset="base",
            edition="research",
            sha=MODEL,
            master="radial",
            overlays=[],
            limits=[0.95, 1.05],
            solver=dict(name="Radial", version="1"),
            capabilities=[],
        )

    def run(self, op, **args):
        entries = self.history.copy()
        if op == "reset" and not args:
            entries = [(0, 1)]
        elif op == "undo" and not args and len(entries) > 1:
            entries.pop()
        elif op == "step" and not args:
            entries.append((entries[-1][0] + 3600, entries[-1][1]))
        elif (
            op == "preview"
            and args.keys() == {"key", "value"}
            and args["key"] in ("Load.*", "Load.plant")
        ):
            v = args["value"]
            if type(v) not in (float, int) or not 0 <= v <= 2 or v != round(v, 2):
                raise ValueError("无效负荷倍率")
            entries.append((entries[-1][0], v))
        else:
            raise ValueError("该后端不支持所选操作")
        t, m = entries[-1]
        f = solve(m)
        self.history = entries[-101:]
        self.version += 1
        rows = [
            dict(
                seconds=s,
                mode="manual",
                grid_kw=sol["grid"][0],
                soc={},
                **sol["indicators"]
            )
            for s, v in self.history
            for sol in [solve(v)]
        ]
        self.frame = dict(
            f,
            version=self.version,
            seconds=t,
            undo=len(rows) > 1,
            timeline=rows,
            case_hash=sha256(json.dumps([MODEL, t, m]).encode()).hexdigest(),
        )
        return self.frame

    def properties(self, key):
        return {
            k: [str(v), "平衡教学算例"]
            for k, v in self.description()["devices"][key].items()
        }

    def close(self):
        self.history.clear()


def connect(**options):
    if any(options.values()):
        raise ValueError("教学后端不加载外部资源")
    return DistributionBackend(
        "radial", ("Radial",), Radial, lambda: None, default_mode="manual"
    )
