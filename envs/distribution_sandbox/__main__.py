"""兼容原沙盘 CLI 和会话工厂。推荐使用 python -m studio。"""

from functools import partial

from studio.__main__ import main
from studio.adapters.powerzoo import NETWORKS, create
from studio.backend import WEB, Sessions as _Sessions, LocalServer as _Server

Sessions = partial(_Sessions, networks=NETWORKS)


def LocalServer(port, factory, replay=None):
    return _Server(port, factory, NETWORKS, replay)


if __name__ == "__main__":
    main()
