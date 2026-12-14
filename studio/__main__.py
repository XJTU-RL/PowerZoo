"""python -m studio [--offline] [--replay FILE]"""

import argparse
from contextlib import ExitStack
from functools import partial
from .workspace import Workspace
from importlib.util import find_spec
from pathlib import Path

from .asset_pack import read_pack
from .backend import LocalServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--offline", action="store_true", help="仅回放，完全不加载 PowerZoo"
    )
    parser.add_argument(
        "--replay", type=Path, help="受信任的 eval.py --sandbox 导出文件"
    )
    parser.add_argument("--compare-replay", type=Path, help="第二份同工况检查点录制")
    parser.add_argument("--assets", type=Path, help="本地 PowerZoo Assets 数据包")
    parser.add_argument("--workspace", type=Path, help="启用参数方案双向同步的本地目录")
    parser.add_argument("--happo", type=Path, help="受信任的 13Bus HAPPO 检查点目录")
    parser.add_argument("--ppo", type=Path, help="受信任的 13Bus SB3 PPO zip")
    args = parser.parse_args()
    with ExitStack() as resources:
        serve(args, resources)


def serve(args, resources):
    experiment = diagnose = None
    factory, networks = None, ()
    if not args.offline and find_spec("studio.adapters") is not None:
        from .adapters.diagnosis import diagnose
        from .adapters.experiment import experiment
        from .adapters.powerzoo import NETWORKS, create

        policies = {}
        for mode in ("happo", "ppo"):
            path = getattr(args, mode)
            if path:
                from .adapters.policy import Controller

                policies[mode] = Controller(mode, path.resolve())
                resources.callback(policies[mode].close)
        factory, networks = partial(create, policies=policies), NETWORKS
    with LocalServer(
        args.port,
        factory,
        networks,
        args.replay,
        args.compare_replay,
        experiment,
        diagnose,
        Workspace(args.workspace) if args.workspace and factory else None,
    ) as server:
        if args.assets:
            server.assets = read_pack(args.assets)
        print(f"PowerZoo Studio http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
