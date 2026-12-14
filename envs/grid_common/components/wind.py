"""独立于场景的并网风力发电机组（WTG）物理内核与组件封装。

分层设计：
- 纯物理层（零 OpenDSS / Gym 依赖）：
  - IEC 61400-12-1 主动变桨机组空气密度立方根归一化；
  - L1 功率曲线模型（PowerCurvePhysics，含四段状态机与可选厂商查表插值）；
  - L2 气动曲面模型（AerodynamicPhysics，风切变折算 + Heier Cp(λ,β) 解析曲面 + 综合效率）；
  - 有功优先容量圆 P² + Q² <= S_rated² 限幅。
- 组件层（WindTurbineComponent）：
  - 组合纯物理策略 + GeneratorPort + 独立 WindProvider，可挂载至任意 DSSSession 场景。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from envs.grid_common.components.exogenous import DEFAULT_AIR_DENSITY, build_wind_provider
from envs.grid_common.components.ports import GeneratorPort
from envs.grid_common.components.protocol import ComponentSpec, WindSample

BETZ_LIMIT = 16.0 / 27.0
DEFAULT_HEIER_COEFFS = (0.5176, 116.0, 0.4, 5.0, 21.0, 0.0068, 0.08, 0.035)

# 运行状态编码（进入标准化观测与状态字典）
STATE_CODES = {
    "stopped": 0.0,
    "partial": 0.5,
    "rated": 1.0,
    "cut_out": -1.0,
}


def normalize_wind_speed_iec(
    wind_speed_ms: float,
    air_density_kg_m3: float,
    ref_air_density: float = DEFAULT_AIR_DENSITY,
) -> float:
    """IEC 61400-12-1 主动变桨变速机组风速空气密度立方根归一化。"""
    if not math.isfinite(wind_speed_ms) or wind_speed_ms < 0:
        raise ValueError(f"风速必须为非负有限值：{wind_speed_ms}")
    if not math.isfinite(air_density_kg_m3) or air_density_kg_m3 <= 0:
        raise ValueError(f"空气密度必须为正有限值：{air_density_kg_m3}")
    if not math.isfinite(ref_air_density) or ref_air_density <= 0:
        raise ValueError(f"参考空气密度必须为正有限值：{ref_air_density}")
    return float(wind_speed_ms * (air_density_kg_m3 / ref_air_density) ** (1.0 / 3.0))


def heier_cp(
    tip_speed_ratio: float,
    pitch_deg: float = 0.0,
    coeffs: Sequence[float] = DEFAULT_HEIER_COEFFS,
) -> float:
    """Heier 解析风能利用系数 Cp(λ, β)，强制非负钳位并校验贝茨极限。"""
    if len(coeffs) != 8:
        raise ValueError("Heier Cp 参数组必须包含 8 个系数")
    if not math.isfinite(tip_speed_ratio) or tip_speed_ratio <= 0:
        return 0.0
    if not math.isfinite(pitch_deg):
        raise ValueError(f"桨距角必须为有限值：{pitch_deg}")
    c1, c2, c3, c4, c5, c6, c7, c8 = (float(c) for c in coeffs)
    denom = tip_speed_ratio + c7 * pitch_deg
    if denom <= 1e-9:
        return 0.0
    inv_lambda_i = 1.0 / denom - c8 / (pitch_deg**3 + 1.0)
    if inv_lambda_i <= 0:
        return 0.0
    cp = c1 * (c2 * inv_lambda_i - c3 * pitch_deg - c4) * math.exp(-c5 * inv_lambda_i) + c6 * tip_speed_ratio
    return float(min(BETZ_LIMIT, max(0.0, cp)))


def wind_shear_speed(
    ref_speed_ms: float,
    hub_height_m: float,
    ref_height_m: float,
    shear_exponent: float,
) -> float:
    """指数律垂直风廓线折算至轮毂高度风速。"""
    if ref_speed_ms <= 0:
        return 0.0
    return float(ref_speed_ms * (hub_height_m / ref_height_m) ** shear_exponent)


@dataclass(frozen=True)
class WindPhysicsParams:
    """并网风电机组物理铭牌与运行边界参数（单位统一采用 SI / kW / kVA）。"""

    rated_kw: float
    rated_kva: float
    cut_in_ms: float = 3.0
    rated_ms: float = 11.4
    cut_out_ms: float = 25.0
    kvar_max: Optional[float] = None
    kvar_max_abs: Optional[float] = None
    ref_air_density: float = DEFAULT_AIR_DENSITY
    physics_level: str = "power_curve"  # power_curve (L1) | aerodynamic (L2)
    # L1 可选厂商功率曲线点：[(v_ms, p_kw), ...]
    power_curve: Optional[tuple[tuple[float, float], ...]] = None
    # L2 气动参数
    rotor_diameter_m: Optional[float] = None
    hub_height_m: float = 60.0
    ref_height_m: float = 60.0
    shear_exponent: float = 0.20
    design_tsr: float = 8.10
    pitch_deg: float = 0.0
    drivetrain_efficiency: float = 0.90
    yaw_misalignment_deg: float = 0.0
    yaw_loss_exponent: float = 1.88
    heier_coeffs: tuple[float, ...] = DEFAULT_HEIER_COEFFS

    def __post_init__(self) -> None:
        if not math.isfinite(self.rated_kw) or self.rated_kw <= 0:
            raise ValueError("rated_kw 必须为正有限值")
        if not math.isfinite(self.rated_kva) or self.rated_kva < self.rated_kw:
            raise ValueError("rated_kva 必须为有限值且 >= rated_kw")
        if not (
            math.isfinite(self.cut_in_ms)
            and math.isfinite(self.rated_ms)
            and math.isfinite(self.cut_out_ms)
            and 0.0 < self.cut_in_ms < self.rated_ms < self.cut_out_ms
        ):
            raise ValueError("风速边界须满足 0 < cut_in_ms < rated_ms < cut_out_ms")
        if not math.isfinite(self.ref_air_density) or self.ref_air_density <= 0:
            raise ValueError("ref_air_density 必须为正有限值")
        if self.physics_level not in ("power_curve", "aerodynamic"):
            raise ValueError(f"physics_level 仅支持 power_curve 或 aerodynamic：{self.physics_level!r}")
        for qname in ("kvar_max", "kvar_max_abs"):
            qval = getattr(self, qname)
            if qval is not None and (not math.isfinite(qval) or qval < 0):
                raise ValueError(f"{qname} 必须为非负有限值")
        if self.power_curve is not None:
            if len(self.power_curve) < 2:
                raise ValueError("power_curve 至少需要 2 个 (风速, 功率) 控制点")
            prev_v = -1.0
            for v, p in self.power_curve:
                if not (math.isfinite(v) and math.isfinite(p) and v >= 0 and 0 <= p <= self.rated_kw * (1 + 1e-6)):
                    raise ValueError(f"power_curve 含非法点：({v}, {p})")
                if v <= prev_v:
                    raise ValueError("power_curve 风速序列必须严格递增")
                prev_v = v
        if self.physics_level == "aerodynamic":
            if self.rotor_diameter_m is None or not math.isfinite(self.rotor_diameter_m) or self.rotor_diameter_m <= 0:
                raise ValueError("aerodynamic 模式需要正有限的 rotor_diameter_m")
            if not (math.isfinite(self.hub_height_m) and self.hub_height_m > 0 and math.isfinite(self.ref_height_m) and self.ref_height_m > 0):
                raise ValueError("hub_height_m 与 ref_height_m 必须为正有限值")
            if not (0.0 < self.drivetrain_efficiency <= 1.0):
                raise ValueError("drivetrain_efficiency 必须位于 (0, 1]")

    @property
    def effective_kvar_max(self) -> float:
        return self.rated_kva if self.kvar_max is None else min(self.rated_kva, self.kvar_max)

    @property
    def effective_kvar_max_abs(self) -> float:
        return self.rated_kva if self.kvar_max_abs is None else min(self.rated_kva, self.kvar_max_abs)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "WindPhysicsParams":
        data = dict(raw)
        if "power_curve" in data and data["power_curve"] is not None:
            data["power_curve"] = tuple((float(v), float(p)) for v, p in data["power_curve"])
        if "heier_coeffs" in data and data["heier_coeffs"] is not None:
            data["heier_coeffs"] = tuple(float(c) for c in data["heier_coeffs"])
        return cls(**data)


def evaluate_power_curve(params: WindPhysicsParams, sample: WindSample) -> tuple[float, str]:
    """L1 静态功率曲线评估：IEC 空气密度立方根归一化 + 四段运行状态机。"""
    v_norm = normalize_wind_speed_iec(
        sample.wind_speed_ms, sample.air_density_kg_m3, params.ref_air_density
    )
    if v_norm < params.cut_in_ms:
        return 0.0, "stopped"
    if v_norm >= params.cut_out_ms:
        return 0.0, "cut_out"
    if v_norm >= params.rated_ms:
        return float(params.rated_kw), "rated"
    if params.power_curve is not None:
        xs = [pt[0] for pt in params.power_curve]
        ys = [pt[1] for pt in params.power_curve]
        kw = float(np.interp(v_norm, xs, ys))
        return float(np.clip(kw, 0.0, params.rated_kw)), "partial"
    # 缺省三次爬坡特征曲线（切入点 0 kW，额定点 rated_kw）
    frac = (v_norm**3 - params.cut_in_ms**3) / (params.rated_ms**3 - params.cut_in_ms**3)
    return float(np.clip(frac * params.rated_kw, 0.0, params.rated_kw)), "partial"


def evaluate_aerodynamic(params: WindPhysicsParams, sample: WindSample) -> tuple[float, str]:
    """L2 气动曲面评估：风切变折算 + Heier Cp(λ, β) + 偏航损失 + 综合传动变流效率。"""
    v_hub = wind_shear_speed(
        sample.wind_speed_ms, params.hub_height_m, params.ref_height_m, params.shear_exponent
    )
    if v_hub < params.cut_in_ms:
        return 0.0, "stopped"
    if v_hub >= params.cut_out_ms:
        return 0.0, "cut_out"
    assert params.rotor_diameter_m is not None
    area = math.pi * (0.5 * params.rotor_diameter_m) ** 2
    cp = heier_cp(params.design_tsr, params.pitch_deg, params.heier_coeffs)
    yaw_rad = math.radians(params.yaw_misalignment_deg)
    yaw_factor = max(0.0, math.cos(yaw_rad)) ** params.yaw_loss_exponent
    p_mech_kw = 0.5 * sample.air_density_kg_m3 * area * (v_hub**3) * cp * yaw_factor / 1000.0
    p_elec_kw = p_mech_kw * params.drivetrain_efficiency
    if v_hub >= params.rated_ms or p_elec_kw >= params.rated_kw:
        return float(params.rated_kw), "rated"
    return float(max(0.0, p_elec_kw)), "partial"


def evaluate_available_kw(params: WindPhysicsParams, sample: WindSample) -> tuple[float, str]:
    if params.physics_level == "aerodynamic":
        return evaluate_aerodynamic(params, sample)
    return evaluate_power_curve(params, sample)


def wind_pq_request(
    params: WindPhysicsParams,
    available_kw: float,
    p_fraction: float,
    q_command: float,
) -> dict[str, float]:
    """有功优先模式下的风电动作（p_fraction∈[0,1], q_command∈[-1,1]）→ 物理 kW/kvar。"""
    p_frac = float(np.clip(p_fraction, 0.0, 1.0))
    q_cmd = float(np.clip(q_command, -1.0, 1.0))
    kw = float(np.clip(p_frac * max(0.0, available_kw), 0.0, min(params.rated_kw, params.rated_kva)))
    headroom = math.sqrt(max(0.0, params.rated_kva**2 - kw**2))
    q_limit = min(
        headroom,
        params.effective_kvar_max if q_cmd >= 0.0 else params.effective_kvar_max_abs,
    )
    return {"kw": kw, "kvar": q_cmd * q_limit}


class WindTurbineComponent:
    """独立于场景的并网风电机组组件：组合纯物理内核、GeneratorPort 与 WindProvider。"""

    def __init__(self, spec: ComponentSpec) -> None:
        self._spec = spec
        self.params = WindPhysicsParams.from_mapping(spec.params)
        self.provider = build_wind_provider(spec.exogenous)
        self.port = GeneratorPort(
            component_id=spec.id,
            rated_kva=self.params.rated_kva,
            dss_element=spec.dss_element,
            attach=spec.attach,
        )
        self.wind_speed_ms: float = 0.0
        self.air_density_kg_m3: float = self.params.ref_air_density
        self.available_kw: float = 0.0
        self.operating_state: str = "stopped"
        self.p_fraction: float = 1.0
        self.q_command: float = 0.0
        self.applied_kw: float = 0.0
        self.applied_kvar: float = 0.0

    @property
    def id(self) -> str:
        return self._spec.id

    @property
    def kind(self) -> str:
        return "wind_turbine"

    @property
    def control_mode(self) -> str:
        return self._spec.control_mode

    @property
    def action_mode(self) -> str:
        return self._spec.action_mode

    @property
    def dss_element(self) -> str:
        return self.port.dss_element

    @property
    def bus(self) -> str:
        return self.port.bus

    def attach_or_bind(self, session: Any) -> None:
        self.port.attach_or_bind(session)

    def reset(self, episode_seed: int = 0) -> None:
        self.provider.reset(episode_seed)
        self.wind_speed_ms = 0.0
        self.air_density_kg_m3 = self.params.ref_air_density
        self.available_kw = 0.0
        self.operating_state = "stopped"
        self.p_fraction = 1.0
        self.q_command = 0.0
        self.applied_kw = 0.0
        self.applied_kvar = 0.0

    def step_exogenous(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> dict[str, float]:
        sample = self.provider.sample(time_s, step_idx, context)
        self.wind_speed_ms = sample.wind_speed_ms
        self.air_density_kg_m3 = sample.air_density_kg_m3
        self.available_kw, self.operating_state = evaluate_available_kw(self.params, sample)
        return {
            "wind_speed_ms": self.wind_speed_ms,
            "air_density_kg_m3": self.air_density_kg_m3,
            "available_kw": self.available_kw,
        }

    def action_space(self) -> Any:
        if self.control_mode == "fixed":
            return None
        import gymnasium as gym

        dim = 1 if self.action_mode == "q_only" else 2
        return gym.spaces.Box(-1.0, 1.0, (dim,), dtype=np.float32)

    def compute_request(self, action: Any = None) -> tuple[dict[str, float], float]:
        if self.control_mode == "fixed" or action is None:
            p_frac, q_cmd = 1.0, 0.0
        else:
            arr = np.atleast_1d(np.asarray(action, dtype=float))
            if self.action_mode == "q_only":
                if arr.size != 1:
                    raise ValueError(f"风机 {self.id} q_only 模式需要 1 维动作")
                p_frac, q_cmd = 1.0, float(arr[0])
            else:
                if arr.size != 2:
                    raise ValueError(f"风机 {self.id} pq 模式需要 2 维动作")
                p_frac = (float(arr[0]) + 1.0) / 2.0
                q_cmd = float(arr[1])
        request = wind_pq_request(self.params, self.available_kw, p_frac, q_cmd)
        diff = abs(self.p_fraction - p_frac) + abs(self.q_command - q_cmd)
        self.p_fraction, self.q_command = float(np.clip(p_frac, 0.0, 1.0)), float(np.clip(q_cmd, -1.0, 1.0))
        return request, float(diff)

    def build_commands(self, request: Mapping[str, float]) -> tuple[list[str], dict[str, float]]:
        allowed = {"kw", "kvar"}
        if set(request) != allowed:
            raise ValueError(f"风机 {self.id} 物理请求必须同时包含 kw 与 kvar")
        kw = float(np.clip(float(request["kw"]), 0.0, min(self.params.rated_kw, self.params.rated_kva)))
        headroom = math.sqrt(max(0.0, self.params.rated_kva**2 - kw**2))
        q = float(
            np.clip(
                float(request["kvar"]),
                -min(self.params.effective_kvar_max_abs, headroom),
                min(self.params.effective_kvar_max, headroom),
            )
        )
        applied = {"kw": kw, "kvar": q}
        self.applied_kw, self.applied_kvar = kw, q
        return self.port.build_commands(applied), applied

    def observe(self) -> list[float]:
        """固定 7 维归一化特征，天然对齐 DeviceControlEnv 的 CTDE 7 槽设备状态。"""
        return [
            float(self.available_kw / self.params.rated_kw),
            float(self.applied_kw / self.params.rated_kw),
            float(self.applied_kvar / self.params.rated_kva),
            float(self.p_fraction),
            float(self.q_command),
            float(self.wind_speed_ms / self.params.cut_out_ms),
            float(STATE_CODES[self.operating_state]),
        ]

    def state_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "dss_element": self.dss_element,
            "bus": self.bus,
            "control_mode": self.control_mode,
            "action_mode": self.action_mode,
            "wind_speed_ms": self.wind_speed_ms,
            "air_density_kg_m3": self.air_density_kg_m3,
            "available_kw": self.available_kw,
            "applied_kw": self.applied_kw,
            "applied_kvar": self.applied_kvar,
            "p_fraction": self.p_fraction,
            "q_command": self.q_command,
            "operating_state": self.operating_state,
        }
