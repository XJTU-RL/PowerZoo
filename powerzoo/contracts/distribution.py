"""配电后端 1.x。协议层只描述能力、传输数据和生命周期。"""

from dataclasses import dataclass
from typing import Callable, Protocol

VERSION = 1
ENTRY_POINT = "powerzoo.distribution.v1"


class DistributionSession(Protocol):
    @property
    def version(self) -> int: ...

    @property
    def frame(self) -> dict: ...

    def description(self) -> dict: ...
    def run(self, op: str, **args) -> dict: ...
    def properties(self, key: str) -> dict: ...
    def export_weather(self) -> dict: ...
    def climate_input(self) -> dict | None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class DistributionBackend:
    name: str
    networks: tuple[str, ...]
    create: Callable[..., DistributionSession]
    close: Callable[[], None]
    diagnose: Callable | None = None
    experiment: Callable | None = None
    version: int = VERSION
    default_mode: str = "native"

    def __post_init__(self):
        if (
            type(self.version) is not int
            or self.version != VERSION
            or not self.networks
            or not callable(self.create)
            or self.default_mode not in ("manual", "native")
        ):
            raise ValueError("后端协议版本或网络清单不兼容")


def check_session(session: DistributionSession):
    model = session.description()
    frame = session.frame
    if (
        session.version != frame["version"]
        or not frame["converged"]
        or model["step"] <= 0
        or model["devices"].keys() != frame["readings"].keys()
        or frame["mode"] not in model["modes"]
    ):
        raise ValueError("后端初始帧、控制权或设备清单不一致")
