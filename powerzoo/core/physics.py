"""可移植的空间环境场和一阶设备模型。参数全部是可审计的 C 级研究假设。"""

from math import cos, sin, radians, exp, sqrt, atan2, pi, log

# 默认、下界、上界。几何坐标通过显式的比例和参考点映射至米。
LIMITS = {
    "latitude": (40, -90, 90),
    "longitude": (-105, -180, 180),
    "utc_offset": (-7, -12, 14),
    "day": (172, 1, 366),
    "humidity": (55, 0, 100),
    "m_per_unit": (1, 0.00001, 10000),
    "cloud_x": (0, -1e6, 1e6),
    "cloud_y": (0, -1e6, 1e6),
    "radius_m": (450, 1, 1e6),
    "opacity": (50, 0, 100),
    "advection": (0.1, 0, 1),
    "shade": (5, 0, 100),
    "hub_m": (60, 10, 150),
    "wind_ref_m": (10, 1, 150),
    "wake": (10, 0, 70),
    "bearing": (270, 0, 360),
    "soil_km_w": (1.3, 0.1, 10),
    "burial_m": (1, 0.2, 10),
    "cable_j_mk": (2500, 100, 20000),
    "span_m": (80, 5, 500),
    "tension_kn": (8, 1, 50),
    "limit_c": (80, 60, 110),
    "hvac_target": (24, 16, 32),
    "motor_pct": (40, 0, 80),
    "arrival": (18, 0, 23),
    "departure": (7, 0, 23),
    "v2g_kw": (6, -100, 100),
}


def settings(raw, devices):
    if not isinstance(raw, dict) or raw.keys() - LIMITS.keys() - {
        "cable",
        "ev",
        "site",
        "humidity_series",
    }:
        raise ValueError("未知物理参数")
    out = {}
    for key, (default, low, high) in LIMITS.items():
        v = raw.get(key, default)
        if type(v) not in (int, float) or not low <= v <= high:
            raise ValueError(f"{key} 超出范围")
        out[key] = v
    for field, kind in (("cable", "Line"), ("ev", "Storage")):
        key = raw.get(field, "")
        if not isinstance(key, str) or (
            key
            and (
                key not in devices
                or devices[key]["kind"] != kind
                or not devices[key]["enabled"]
                or devices[key].get("switch")
            )
        ):
            raise ValueError("请选择在运电缆或 EV 储能")
        out[field] = key
    if "humidity_series" in raw:
        rows = raw["humidity_series"]
        if (
            not isinstance(rows, list)
            or not 2 <= len(rows) <= 169
            or not all(type(v) in (int, float) and 0 <= v <= 100 for v in rows)
        ):
            raise ValueError("湿度时序不合法")
        out["humidity_series"] = list(rows)
    site = raw.get("site", "示范站")
    if not isinstance(site, str) or not site.strip() or len(site) > 100:
        raise ValueError("站点名称无效")
    return dict(out, site=site)


def field(c, w, t, x_m, y_m):
    """与电气清单无关。风向从正北顺时针计，投影坐标东、北为正。"""
    humidity = c["humidity"]
    if "humidity_series" in c:
        if t // 3600 >= len(c["humidity_series"]):
            raise ValueError("湿度时序已结束")
        humidity = c["humidity_series"][int(t // 3600)]
    theta = radians(w["direction"])
    drift = w["speed"] * t * c["advection"]
    cx = c["cloud_x"] - sin(theta) * drift
    cy = c["cloud_y"] - cos(theta) * drift
    shadow = (
        c["opacity"]
        * 0.01
        * exp(-((x_m - cx) ** 2 + (y_m - cy) ** 2) / (2 * c["radius_m"] ** 2))
    )
    decl = radians(23.44) * sin(2 * pi * (284 + c["day"] + int(t // 86400)) / 365)
    lat = radians(c["latitude"])
    hour = w["hour"] + (t % 3600) / 3600 + (c["longitude"] / 15 - c["utc_offset"])
    elevation = max(
        0, sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(pi * (hour - 12) / 12)
    )
    # 外部 POA 已含太阳位置与降水，不对实测重复衰减。
    site_factor = 1 if "series" in w else elevation * exp(-0.008 * w["rain"])
    sun = w["sun"] * (1 - shadow) * (1 - 0.01 * c["shade"]) * site_factor
    air = w["ambient"]
    wind = w["speed"] * (c["hub_m"] / c["wind_ref_m"]) ** 0.14
    wind *= 1 - 0.01 * c["wake"] * max(0, cos(theta - radians(c["bearing"]))) ** 4
    return dict(
        x_m=x_m,
        y_m=y_m,
        cloud_x_m=cx,
        cloud_y_m=cy,
        shadow_pct=shadow * 100,
        sun=sun,
        panel=air + sun * 0.035 / (1 + 0.06 * w["speed"]),
        speed=wind,
        ambient=air,
        humidity=humidity,
        site=c["site"],
        quality=w["quality"],
        time_s=t,
    )


def position(d, devices, scale):
    points = [devices[k].get("xy") for k in d["parents"]]
    if not all(points):
        return None
    return tuple(scale * sum(values) / len(points) for values in zip(*points))


def climate(c, w, t, devices):
    result = {}
    for key, d in devices.items():
        if not d.get("enabled") or not d.get("parents"):
            continue
        xy = position(d, devices, c["m_per_unit"])
        result[key] = dict(field(c, w, t, *(xy or (0, 0))), located=bool(xy))
    return result


def relax(previous, target, seconds, tau):
    return target + (previous - target) * exp(-seconds / tau)


def thermal(c, w, d, key, devices, amps, prior, dt):
    air = w["ambient"]
    if key == c["cable"]:
        conductance = 2 * pi / (c["soil_km_w"] * log(2 * c["burial_m"] / 0.02))
        capacity = c["cable_j_mk"]
        solar = 0
    else:
        a, b = (devices[k].get("xy") for k in d["parents"][:2])
        bearing = atan2(b[0] - a[0], b[1] - a[1]) if a and b else 0
        cross = w["speed"] * abs(sin(bearing - radians(w["direction"])))
        conductance = 0.55 + 0.55 * sqrt(cross) + 0.04 * w["rain"]
        capacity = 900
        solar = 0.012 * w["sun"]
    # 各相阻抗矩阵最大对角元按明确长度单位折算。未知单位仅给研究假设。
    params = d.get("thermal_input", {})
    unit = {
        "mi": 1609.344,
        "kft": 304.8,
        "km": 1000,
        "m": 1,
        "ft": 0.3048,
        "in": 0.0254,
        "cm": 0.01,
        "mm": 0.001,
    }.get(params.get("units"))
    r20 = 0
    if unit:
        r20 = (
            max(
                params["Rmatrix"][n * (n + 1) // 2 - 1]
                for n in range(1, d["phases"] + 1)
            )
            / unit
        )
    assumed = r20 <= 0
    if assumed:
        r20 = 0.0002
    previous = prior.get("temperature_c", air)
    steady = air + (amps**2 * r20 * resistance(previous) + solar) / conductance
    temp = relax(previous, steady, dt, capacity / conductance)
    limit = sqrt(
        max(0, conductance * (c["limit_c"] - air) - solar)
        / (r20 * resistance(c["limit_c"]))
    )
    result = dict(
        temperature_c=temp,
        dynamic_a=limit,
        thermal_tau_s=capacity / conductance,
        r_ohm_m=r20,
        assumed_r=assumed,
    )
    if key != c["cable"]:
        result["sag_m"] = (
            10 * c["span_m"] ** 2 / (8000 * c["tension_kn"]) * (1 + 0.004 * (temp - 20))
        )
    return result


def resistance(temp):
    return 1 + 0.0039 * (temp - 20)


def cooling(c, air, temp, humidity):
    return min(
        0.35,
        max(
            0,
            0.025 * (temp - c["hvac_target"])
            + 0.005 * (air - 24)
            + 0.0015 * (humidity - 45),
        ),
    )


def evolve(point, frame, devices, dt):
    c = point.physics
    if not c:
        return {}
    result = {}
    for key, local in frame["field"].items():
        d = devices[key]
        row = frame["readings"][key]
        old = point.memory.get(key, {})
        air = local["ambient"]
        if d["kind"] == "Line" and not d["switch"] and row.get("currents_a"):
            result[key] = thermal(
                c,
                {**frame["weather"], "sun": local["sun"]},
                d,
                key,
                devices,
                max(row["currents_a"]),
                old,
                dt,
            )
        if d["kind"] == "Transformer" and row.get("windings"):
            load = max(
                (
                    w["loading_pu"]
                    for w in row["windings"]
                    if w["loading_pu"] is not None
                ),
                default=None,
            )
            if load is not None:
                hot = relax(old.get("hotspot_c", air), air + 75 * load**1.6, dt, 3600)
                result[key] = dict(
                    hotspot_c=hot,
                    equivalent_age_h=old.get("equivalent_age_h", 0)
                    + dt / 3600 * 2 ** min(40, (hot - 110) / 6),
                )
        if d["kind"] == "Storage":
            throughput = (
                old.get("throughput_kwh", 0) + abs(row["powers"][0][0]) * dt / 3600
            )
            cycles = throughput / (2 * d["max_kwh"])
            result[key] = dict(
                throughput_kwh=throughput,
                cycles=cycles,
                soh=max(0, 1 - 0.2 * cycles / 3000),
                wear_cost=throughput * 0.04,
            )
        if d["kind"] == "Load" and d["profile"] != "工厂":
            temp = old.get("indoor_c", c["hvac_target"])
            hvac = cooling(c, air, temp, local["humidity"])
            result[key] = dict(
                indoor_c=relax(temp, air + local["sun"] * 0.006 - 45 * hvac, dt, 14400),
                hvac_pu=hvac,
            )
    return result
