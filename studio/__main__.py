"""python -m studio [--offline] [--replay FILE]"""

import argparse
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
    args = parser.parse_args()
    experiment = diagnose = None
    factory, networks = None, ()
    if not args.offline and find_spec("studio.adapters") is not None:
        from .adapters.diagnosis import diagnose
        from .adapters.experiment import experiment
        from .adapters.powerzoo import NETWORKS, create

        factory, networks = create, NETWORKS
    with LocalServer(
        args.port,
        factory,
        networks,
        args.replay,
        args.compare_replay,
        experiment,
        diagnose,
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
