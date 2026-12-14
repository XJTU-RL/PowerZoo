"""风机物理内核与外部组件注册表纯单元测试（不依赖 OpenDSS）。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from envs.grid_common.components import (
    BETZ_LIMIT,
    AttachSpec,
    ComponentSpec,
    CsvWindProvider,
    ScenarioWindProvider,
    SyntheticWindProvider,
    WindPhysicsParams,
    WindSample,
    WindTurbineComponent,
    build_component,
    evaluate_aerodynamic,
    evaluate_power_curve,
    heier_cp,
    list_component_types,
    normalize_wind_speed_iec,
    register_component,
    unregister_component,
    wind_pq_request,
)


def test_heier_cp_matches_published_benchmark_and_respects_bounds():
    cp_peak = heier_cp(8.10, pitch_deg=0.0)
    assert math.isclose(cp_peak, 0.4800, abs_tol=1e-3)
    assert cp_peak < BETZ_LIMIT
    # 随桨距角增大峰值单调衰减，且低速/大桨距角不出现负值
    cp_5 = heier_cp(8.10, pitch_deg=5.0)
    cp_10 = heier_cp(8.10, pitch_deg=10.0)
    assert cp_peak > cp_5 > cp_10 >= 0.0
    assert heier_cp(0.0, pitch_deg=0.0) == 0.0
    # 高叶尖速比 + 大桨距角下原始解析项为负，须被钳位为 0
    assert heier_cp(15.0, pitch_deg=25.0) == 0.0


def test_iec_air_density_normalization_matches_high_altitude_case():
    # 高海拔 ρ=1.05 kg/m³、v=8.0 m/s -> 等效风速约 7.599 m/s
    v_norm = normalize_wind_speed_iec(8.0, 1.05, ref_air_density=1.225)
    assert math.isclose(v_norm, 7.599, abs_tol=2e-3)
    assert math.isclose(normalize_wind_speed_iec(8.0, 1.225), 8.0, rel_tol=1e-12)


def test_power_curve_four_region_state_machine_and_table_interpolation():
    params = WindPhysicsParams(
        rated_kw=500.0,
        rated_kva=550.0,
        cut_in_ms=3.0,
        rated_ms=11.4,
        cut_out_ms=25.0,
    )
    assert evaluate_power_curve(params, WindSample(2.5)) == (0.0, "stopped")
    kw_mid, state_mid = evaluate_power_curve(params, WindSample(8.0))
    assert state_mid == "partial" and 0.0 < kw_mid < 500.0
    assert evaluate_power_curve(params, WindSample(14.0)) == (500.0, "rated")
    assert evaluate_power_curve(params, WindSample(25.0)) == (0.0, "cut_out")

    # 高海拔低密度在部分负荷区显著降低可用有功
    kw_high_alt, _ = evaluate_power_curve(params, WindSample(8.0, air_density_kg_m3=1.05))
    assert kw_high_alt < kw_mid

    # 厂商二维功率曲线查表插值
    table_params = WindPhysicsParams(
        rated_kw=500.0,
        rated_kva=550.0,
        cut_in_ms=3.0,
        rated_ms=11.0,
        cut_out_ms=25.0,
        power_curve=((3.0, 0.0), (7.0, 180.0), (11.0, 500.0)),
    )
    kw_interp, state_interp = evaluate_power_curve(table_params, WindSample(9.0))
    assert state_interp == "partial"
    assert math.isclose(kw_interp, 340.0, abs_tol=1e-6)


def test_aerodynamic_l2_model_with_yaw_loss_and_shear():
    base = WindPhysicsParams(
        rated_kw=5000.0,
        rated_kva=5500.0,
        cut_in_ms=3.0,
        rated_ms=11.4,
        cut_out_ms=25.0,
        physics_level="aerodynamic",
        rotor_diameter_m=126.0,
        hub_height_m=90.0,
        ref_height_m=90.0,
        drivetrain_efficiency=0.90,
    )
    kw_aligned, state = evaluate_aerodynamic(base, WindSample(8.0))
    assert state == "partial"
    # 126 m 风轮 8 m/s 下约 1.6-1.8 MW 级并网出力
    assert 1400.0 < kw_aligned < 2000.0

    yawed = WindPhysicsParams(
        rated_kw=5000.0,
        rated_kva=5500.0,
        cut_in_ms=3.0,
        rated_ms=11.4,
        cut_out_ms=25.0,
        physics_level="aerodynamic",
        rotor_diameter_m=126.0,
        hub_height_m=90.0,
        ref_height_m=90.0,
        drivetrain_efficiency=0.90,
        yaw_misalignment_deg=20.0,
        yaw_loss_exponent=1.88,
    )
    kw_yawed, _ = evaluate_aerodynamic(yawed, WindSample(8.0))
    expected_ratio = math.cos(math.radians(20.0)) ** 1.88
    assert math.isclose(kw_yawed / kw_aligned, expected_ratio, rel_tol=1e-6)


def test_wind_pq_capacity_circle_and_zero_p_statcom_mode():
    params = WindPhysicsParams(rated_kw=500.0, rated_kva=550.0)
    # 满发有功时，无功受限于 sqrt(550^2 - 500^2)
    req = wind_pq_request(params, available_kw=500.0, p_fraction=1.0, q_command=1.0)
    assert math.isclose(req["kw"], 500.0, abs_tol=1e-9)
    assert math.isclose(req["kvar"], math.sqrt(550.0**2 - 500.0**2), rel_tol=1e-9)
    assert req["kw"] ** 2 + req["kvar"] ** 2 <= 550.0**2 + 1e-6

    # 零有功时允许在额定容量内发出/吸收无功
    req_zero = wind_pq_request(params, available_kw=0.0, p_fraction=1.0, q_command=-0.5)
    assert req_zero["kw"] == 0.0
    assert math.isclose(req_zero["kvar"], -275.0, rel_tol=1e-9)


def test_independent_wind_providers_synthetic_csv_and_scenario(tmp_path):
    p1 = SyntheticWindProvider(mean_ms=8.5, std_ms=1.5, seed=7)
    p2 = SyntheticWindProvider(mean_ms=8.5, std_ms=1.5, seed=7)
    p1.reset(episode_seed=11)
    p2.reset(episode_seed=11)
    s1 = [p1.sample(i * 60.0, i).wind_speed_ms for i in range(10)]
    s2 = [p2.sample(i * 60.0, i).wind_speed_ms for i in range(10)]
    assert s1 == s2

    csv_file = tmp_path / "wind.csv"
    csv_file.write_text(
        "wind_speed_ms,air_density_kg_m3\n5.0,1.20\n12.0,1.15\n", encoding="utf-8"
    )
    csv_provider = CsvWindProvider(csv_file)
    assert csv_provider.sample(0.0, 0) == WindSample(5.0, 1.20)
    assert csv_provider.sample(60.0, 1) == WindSample(12.0, 1.15)

    sc_provider = ScenarioWindProvider()
    assert sc_provider.sample(0.0, 0, {"wind_speed_ms": 9.2}) == WindSample(9.2, 1.225)
    with pytest.raises(KeyError):
        sc_provider.sample(0.0, 0, {})


def test_component_registry_supports_custom_extension_without_modifying_core():
    assert "wind_turbine" in list_component_types()
    spec = ComponentSpec(
        id="wtg_680",
        type="wind_turbine",
        attach=AttachSpec(bus="680", kv=4.16, phases=3),
        params={"rated_kw": 500.0, "rated_kva": 550.0},
        exogenous={"kind": "synthetic", "mean_ms": 8.0, "seed": 1},
    )
    comp = build_component(spec)
    assert isinstance(comp, WindTurbineComponent)
    comp.reset(episode_seed=0)
    comp.step_exogenous(0.0, 0)
    obs = comp.observe()
    assert len(obs) == 7 and np.isfinite(obs).all()

    class DummyComponent:
        def __init__(self, s: ComponentSpec):
            self.spec = s

    register_component("dummy_unit", DummyComponent)
    try:
        assert "dummy_unit" in list_component_types()
        dummy = build_component(
            {"id": "d1", "type": "dummy_unit", "dss_element": "Load.d1"}
        )
        assert isinstance(dummy, DummyComponent)
    finally:
        unregister_component("dummy_unit")
