"""OpenDSS 实现，只在选中该后端时加载。"""

from contextlib import ExitStack
from functools import partial

from powerzoo.contracts.distribution import DistributionBackend


def connect(*, data_root=None, happo=None, ppo=None):
    from .factory import NETWORKS, create
    from .diagnosis import diagnose
    from .experiment import experiment

    policies = {}
    with ExitStack() as stack:
        for mode, path in (("happo", happo), ("ppo", ppo)):
            if path:
                from .policy import Controller

                policies[mode] = Controller(mode, path.resolve())
                stack.callback(policies[mode].close)
        return DistributionBackend(
            name="opendss",
            networks=tuple(NETWORKS),
            create=partial(create, policies=policies, data_root=data_root),
            close=stack.pop_all().close,
            diagnose=diagnose,
            experiment=experiment,
        )
