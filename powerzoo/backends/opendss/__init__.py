"""OpenDSS 实现，只在选中该后端时加载。"""

from contextlib import ExitStack
from functools import partial

from powerzoo.contracts.distribution import DistributionBackend


def connect(*, data_root=None, happo=None, ppo=None, controllers=None):
    from .factory import NETWORKS, create
    from .diagnosis import diagnose
    from .experiment import experiment

    policies = {}
    entries = {"13Bus": {"ppo": ppo, "happo": happo}}
    if controllers:
        import json

        if happo or ppo:
            raise ValueError("请选择清单或单个权重")
        spec = json.loads(controllers.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or spec.keys() - NETWORKS.keys():
            raise ValueError("未知策略网络")
        entries = {}
        for network, files in spec.items():
            if not isinstance(files, dict) or files.keys() - {"happo", "ppo"}:
                raise ValueError("未知策略类型")
            entries[network] = {
                key: controllers.parent / value for key, value in files.items()
            }
    with ExitStack() as stack:
        for network, files in entries.items():
            for mode, path in files.items():
                if path:
                    from .policy import Controller

                    policies[network, mode] = Controller(mode, path.resolve(), network)
                    stack.callback(policies[network, mode].close)
        return DistributionBackend(
            name="opendss",
            networks=tuple(NETWORKS),
            create=partial(create, policies=policies, data_root=data_root),
            close=stack.pop_all().close,
            diagnose=diagnose,
            experiment=experiment,
        )
