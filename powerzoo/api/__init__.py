"""Versioned research entry points. Importing this module starts no simulator."""

from .experiment import Experiment, PairedAlgorithm, check_physical_pair
from .replay import export_case, export_paper, replay, save_episode

API_VERSION = 1


def open_distribution(backend="opendss", **options):
    """显式打开配电会话工厂，不改变既有科研环境或训练器。"""
    if backend != "opendss":
        raise ValueError(f"未知内置配电后端 {backend!r}")
    from powerzoo.backends.opendss import connect
    return connect(**options)


def make_env(name, **options):
    """Construct the supported native environment without starting MATLAB."""
    if name != "lfc/multifeeder-v1":
        raise ValueError(f"Unknown research environment: {name!r}")
    from .lfc import MultiFeederEnv

    return MultiFeederEnv(**options)


__all__ = [
    "API_VERSION",
    "make_env",
    "open_distribution",
    "Experiment",
    "PairedAlgorithm",
    "check_physical_pair",
    "export_case",
    "export_paper",
    "replay",
    "save_episode",
]
