"""只从本机安装的 v1 入口或平台公共 API 获取后端。浏览器无权指定提供方。"""

from importlib.metadata import entry_points
from importlib.util import find_spec

from powerzoo.contracts.distribution import ENTRY_POINT, DistributionBackend


def connect(name, **options):
    target = "opendss" if name == "auto" else name
    choices = tuple(entry_points(group=ENTRY_POINT, name=target))
    if len(choices) > 1:
        raise ValueError("多个已安装后端重名，请检查安装环境")
    if choices:
        backend = choices[0].load()(**options)
    elif (
        target == "opendss"
        and find_spec("powerzoo.api") is not None
        and find_spec("powerzoo.backends") is not None
    ):
        from powerzoo.api import open_distribution

        backend = open_distribution(target, **options)
    elif name == "auto" and not any(options.values()):
        return None
    else:
        raise ValueError(f"未找到已安装的配电后端 {target!r}")
    if not isinstance(backend, DistributionBackend) or backend.name != target:
        raise ValueError("配电后端声明不匹配")
    return backend
