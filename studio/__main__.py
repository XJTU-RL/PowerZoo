"""python -m studio [--offline] [--replay FILE]"""

import argparse
from importlib.util import find_spec
from pathlib import Path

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
    args = parser.parse_args()
    factory, networks = None, ()
    if not args.offline and find_spec("studio.adapters") is not None:
        from .adapters.powerzoo import NETWORKS, create

        factory, networks = create, NETWORKS
    with LocalServer(args.port, factory, networks, args.replay) as server:
        print(f"PowerZoo Studio http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
