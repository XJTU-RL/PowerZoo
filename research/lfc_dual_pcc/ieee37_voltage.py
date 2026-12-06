"""Read the line-to-line voltage of a solved, unmodified IEEE37 model."""

from math import isclose, isfinite, sqrt
from numbers import Complex, Integral, Real


# Pinned 37Bus master: the 4.8 kV section includes the regulator output 799r.
# The separate boundary sourcebus and the XFM1 secondary 775 are not 4.8 kV.
_PRIMARY_BUSES = frozenset(
    """
701 702 703 704 705 706 707 708 709 710 711 712 713 714 718 720 722 724
725 727 728 729 730 731 732 733 734 735 736 737 738 740 741 742 744 799 799r
""".split()
)
_BASE_LL_KV = dict.fromkeys(_PRIMARY_BUSES, 4.8) | {"sourcebus": 230.0, "775": 0.48}
_PAIRS = (("AB", 1, 2), ("BC", 2, 3), ("CA", 3, 1))
_ABS_TOL_V = 1e-6
_ABS_TOL_PU = 1e-9


def _complex_values(raw, count, label):
    """Read DSS-Python complex arrays or classic interleaved Re/Im arrays."""
    values = list(raw)
    if len(values) == count and all(
        not isinstance(value, Real) and isinstance(value, Complex) for value in values
    ):
        values = [complex(value) for value in values]
    elif len(values) == count * 2 and all(
        isinstance(value, Real) and not isinstance(value, bool) for value in values
    ):
        values = [
            complex(real, imag)
            for real, imag in zip(values[::2], values[1::2], strict=True)
        ]
    else:
        raise ValueError(f"{label} 的相量数组形状不符")
    if not all(isfinite(value.real) and isfinite(value.imag) for value in values):
        raise ValueError(f"{label} 含非有限相量")
    return values


def _parts(value):
    return [value.real, value.imag]


def read_ieee37_line_line(circuit):
    """Compare named LL phasors with OpenDSS VLL and puVLL on the same solution.

    The caller verifies the pinned source files and solves the intended case.
    Node 0 is a reference, not a neutral measurement; no missing phase is
    filled. The pinned case expects 1/2/3 at every modeled bus, including the
    output of the open-delta bank. The legacy native LL API is not a reliable
    oracle for arbitrary two-node buses, so this check is deliberately strict.
    The only circuit state changed here is the active bus selection.
    """
    if not circuit.Solution.Converged:
        raise ValueError("IEEE37 未收敛，不能读取有效线间电压")
    names = [name.casefold() for name in circuit.AllBusNames]
    if len(names) != len(set(names)):
        raise ValueError("IEEE37 求解母线名称不唯一")
    actual, expected = set(names), set(_BASE_LL_KV)
    if actual != expected:
        raise ValueError(
            f"IEEE37 母线清单不符：缺失 {sorted(expected - actual)}，"
            f"额外 {sorted(actual - expected)}"
        )

    buses, groups = {}, {}
    max_error_v = max_error_pu = 0.0
    for name in sorted(names):
        if circuit.SetActiveBus(name) < 0:
            raise ValueError(f"IEEE37 无法定位母线 {name}")
        bus = circuit.ActiveBus
        if bus.Name.casefold() != name:
            raise ValueError(f"IEEE37 活动母线身份与 {name} 不符")
        raw_nodes = list(bus.Nodes)
        if (
            len(raw_nodes) != 3
            or not all(
                isinstance(node, Integral) and not isinstance(node, bool)
                for node in raw_nodes
            )
            or set(raw_nodes) != {1, 2, 3}
        ):
            raise ValueError(f"IEEE37 母线 {name} 缺相或节点标识异常：{raw_nodes}")
        nodes = [int(node) for node in raw_nodes]
        base_ll_kv = _BASE_LL_KV[name]
        native_base_ln_kv = float(bus.kVBase)
        if not isclose(
            native_base_ln_kv * sqrt(3), base_ll_kv, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError(
                f"IEEE37 母线 {name} 电压基准不符："
                f"原生 kVBase={native_base_ln_kv}，预期线间 {base_ll_kv} kV"
            )
        node_volts = dict(
            zip(
                nodes, _complex_values(bus.Voltages, 3, f"{name}.Voltages"), strict=True
            )
        )
        native_ll = _complex_values(bus.VLL, 3, f"{name}.VLL")
        native_pu = _complex_values(bus.puVLL, 3, f"{name}.puVLL")
        pairs = {}
        by_base = groups.setdefault(base_ll_kv, [])
        for (label, first, second), ref_v, ref_pu in zip(
            _PAIRS, native_ll, native_pu, strict=True
        ):
            voltage = node_volts[first] - node_volts[second]
            pu = voltage / (1000 * base_ll_kv)
            error_v, error_pu = abs(voltage - ref_v), abs(pu - ref_pu)
            if error_v > _ABS_TOL_V or error_pu > _ABS_TOL_PU:
                raise ValueError(
                    f"IEEE37 母线 {name}.{label} 原生线间相量不一致："
                    f"{error_v:.9g} V，{error_pu:.9g} p.u."
                )
            max_error_v = max(max_error_v, error_v)
            max_error_pu = max(max_error_pu, error_pu)
            pairs[label] = {
                "nodes": [first, second],
                "voltage_v": _parts(voltage),
                "magnitude_v": abs(voltage),
                "magnitude_pu": abs(pu),
                "native_voltage_v": _parts(ref_v),
                "native_voltage_pu": _parts(ref_pu),
            }
            by_base.append({"bus": name, "pair": label, "magnitude_pu": abs(pu)})
        buses[name] = {
            "nodes": nodes,
            "base_ll_kv": base_ll_kv,
            "native_base_ln_kv": native_base_ln_kv,
            "pairs": pairs,
        }

    def magnitude(row):
        return row["magnitude_pu"]

    return {
        "buses": buses,
        "summary_by_base": {
            f"{base:g}": {
                "bus_count": len({row["bus"] for row in rows}),
                "pair_count": len(rows),
                "min": min(rows, key=magnitude),
                "max": max(rows, key=magnitude),
            }
            for base, rows in sorted(groups.items())
        },
        "max_native_error_v": max_error_v,
        "max_native_error_pu": max_error_pu,
    }
