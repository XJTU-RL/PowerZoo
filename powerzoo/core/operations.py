"""时段、可信度、控制与历史统计。只使用协议值。"""

from copy import deepcopy


def evidence(edit):
    item = edit.get(
        "evidence", dict(grade="C", document="本地实验参数", reviewer="未核验")
    )
    if (
        not isinstance(item, dict)
        or item.keys() != {"grade", "document", "reviewer"}
        or item["grade"] not in ("A", "B", "C")
        or not all(
            isinstance(v, str) and v.strip() and len(v) <= 200 and v.isprintable()
            for v in item.values()
        )
        or (
            item["grade"] in ("A", "B")
            and (
                item["reviewer"].strip() == "未核验"
                or item["document"].strip() == "本地实验参数"
            )
        )
    ):
        raise ValueError("参数需 A/B/C 来源分级，A/B 必须提供文档与核验人")
    return item


def audit(parameters, changes):
    rows = []
    fields = deepcopy(parameters)
    for item in changes:
        key = item.get("id")
        if not key:
            kind = item["kind"]
            key = (
                {"VariableLoad": "Load", "SVG": "Generator"}.get(kind, kind)
                + "."
                + item["name"]
            )
        values = item.get("values", {})
        if "kind" in item:
            values = {
                **{k: v for k, v in item.items() if k not in ("evidence", "values")},
                **values,
            }
        old = fields.setdefault(key, {})
        rows.append(
            dict(
                id=key,
                old={k: old.get(k) for k in values},
                new=values,
                **evidence(item)
            )
        )
        old.update(values)
    return rows


def schedule(events, specs, step, bounds):
    if not isinstance(events, list) or len(events) > 96:
        raise ValueError("最多 96 个事件")
    checked = []
    for ev in events:
        if (
            not isinstance(ev, dict)
            or ev.keys() != {"start", "end", "key", "value"}
            or any(type(ev[k]) is not int or ev[k] % step for k in ("start", "end"))
            or not 0 <= ev["start"] < ev["end"] <= 366 * 86400
            or not isinstance(ev["key"], str)
        ):
            raise ValueError("事件起止秒需与步长对齐")
        k, v = ev["key"], ev["value"]
        if k in specs and k.startswith("Load."):
            lo, hi = 0, 2
        elif k in bounds and k not in (
            "seed",
            "spread",
            "persistence",
            "sunrise",
            "sunset",
        ):
            lo, hi = bounds[k]
        else:
            raise ValueError("事件只接受可控负荷或气象量")
        if (
            type(v) not in (float, int)
            or not lo <= v <= hi
            or (k.startswith("Load.") and abs(v * 100 - round(v * 100)) > 1e-7)
        ):
            raise ValueError("事件数值或粒度超限")
        if any(
            k == e["key"] and ev["start"] < e["end"] and ev["end"] > e["start"]
            for e in checked
        ):
            raise ValueError("同一目标事件不得重叠")
        checked.append(ev.copy())
    return tuple(checked)


def active_events(point):
    return {
        ev["key"]: ev["value"]
        for ev in point.events
        if ev["start"] <= point.seconds < ev["end"]
    }


def effective_values(point, active):
    values = point.values.copy()
    for key in values:
        if key.startswith("Load."):
            values[key] = active.get(key, active.get("Load.*", values[key]))
    return values


def inputs(point):
    active = active_events(point)
    values = effective_values(point, active)
    w = point.weather.sample(int(point.seconds // 3600)) if point.weather else None
    changes = {k: v for k, v in active.items() if not k.startswith("Load.")}
    if changes:
        if w is None:
            raise ValueError("天气事件需启用气象输入")
        if "cloud" in changes and "sun" not in changes:
            w["sun"] *= (1 - 0.75 * (changes["cloud"] / 100) ** 3) / (
                1 - 0.75 * (w["cloud"] / 100) ** 3
            )
        w.update(changes, quality="scenario")
        w["panel"] = w["ambient"] + 0.03 * w["sun"]
    return values, w


def rule(point, frame, specs, devices):
    commands = {}
    # 相别按控制器实际节点取值。每次最多一档，物理时钟限制重动。
    for key, value in point.values.items():
        if not key.startswith(("RegControl.", "Capacitor.")):
            continue
        d = devices[key]
        phases = frame["readings"][d["parents"][0]]
        voltage = [
            v
            for n, v in phases["voltage"].items()
            if n in d["nodes"] and phases["status"][n] in ("正常", "低压", "高压")
        ]
        if not voltage:
            continue
        avg = sum(voltage) / len(voltage)
        target = 1.035 if d["kind"] == "RegControl" else 1
        band = 0.008 if d["kind"] == "RegControl" else 0.025
        delta = int(avg < target - band) - int(avg > target + band)
        if point.seconds - point.acted.get(key, -300) < 120:
            delta = 0
        commands[key] = min(specs[key]["max"], max(0, value + delta))
    return dict(commands=commands, delay_s=120)


def record(frame, point, op, ledger):
    lines = {
        key: row["powers"][0][0]
        for key, row in frame["readings"].items()
        if key.startswith("Line.") and row.get("powers")
    }
    return dict(
        seconds=frame["seconds"],
        mode=frame["mode"],
        grid_kw=frame["grid"][0],
        **frame["indicators"],
        soc=point.soc,
        operation=op,
        case_hash=frame["case_hash"],
        lines=lines,
        actions={k: v for k, v in point.values.items() if not k.startswith("Load.")},
        violation_s=point.violation_s,
        settled=ledger
    )
