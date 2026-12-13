"""手动天气和可重演的逐区间扰动。参数均为沙盘实验假设。"""

from dataclasses import asdict, dataclass
from random import Random
from math import pi, sin

WIND = "Generator.wind"
PV = "PVSystem.solar"
BOUNDS = {
    "sun": (0, 1200),
    "ambient": (-20, 50),
    "speed": (0, 35),
    "spread": (0, 100),
    "seed": (0, 999999),
}


@dataclass(frozen=True)
class Weather:
    sun: float = 800
    ambient: float = 24
    speed: float = 9
    spread: float = 0
    seed: int = 34
    schedule: bool = False
    cycle: bool = False
    start_hour: int = 12

    def __post_init__(self):
        for name, (low, high) in BOUNDS.items():
            value = getattr(self, name)
            if type(value) not in (float, int) or not low <= value <= high:
                raise ValueError(f"{name} 超出天气范围 {low} 至 {high}")
        if (
            type(self.cycle) is not bool
            or type(self.start_hour) is not int
            or not 0 <= self.start_hour < 24
        ):
            raise ValueError("昼夜开关须为布尔值，起始小时须为 0–23 整数")
        if type(self.seed) is not int or type(self.schedule) is not bool:
            raise ValueError("随机种子应为整数，负荷时段开关应为布尔值")

    def sample(self, index):
        rng = Random(f"{self.seed}:{index}")

        def draw(name, width):
            low, high = BOUNDS[name]
            center = getattr(self, name)
            margin = width * self.spread / 100
            return min(high, max(low, center + rng.triangular(-margin, margin, 0)))

        sun = draw("sun", 400)
        hour = (self.start_hour + index) % 24
        if self.cycle:
            sun *= sin(pi * (hour - 6) / 12) if 6 < hour < 18 else 0
        ambient = draw("ambient", 6)
        speed = draw("speed", 6)
        return dict(
            settings=asdict(self),
            sun=sun,
            ambient=ambient,
            speed=speed,
            panel=ambient + 0.03 * sun,
            index=index,
            hour=hour,
        )


def wind_fraction(speed):
    if speed < 3 or speed >= 25:
        return 0
    return min(1, (speed**3 - 3**3) / (12**3 - 3**3))


# 类别、相对本馈线最大单台铭牌的比例下界、夜间/白天/晚间倍率、超过 25°C 后每升高一度的附加倍率。
PROFILES = (
    ("工厂", 0.35, (0.62, 1.08, 0.8), 0.003),
    ("办公楼", 0.13, (0.32, 1.04, 0.48), 0.012),
    ("商铺", 0.05, (0.25, 0.94, 1.12), 0.009),
    ("住宅", 0, (0.7, 0.74, 1.15), 0.008),
)


def load_profile(kw, peak_kw):
    return next(name for name, low, _, _ in PROFILES if kw >= low * peak_kw)


def factors(weather):
    if not weather or not weather["settings"]["schedule"]:
        return {}
    hour = weather["hour"]
    period = 0 if hour < 7 or hour >= 22 else 1 if hour < 18 else 2
    return {
        name: base[period] + max(0, weather["ambient"] - 25) * slope
        for name, _, base, slope in PROFILES
    }


def apply_generation(session, weather, capacity):
    session.set_pv_conditions(weather["sun"] / 1000, weather["panel"])
    kw = capacity * wind_fraction(weather["speed"])
    weather["wind_kw"] = kw
    return kw
