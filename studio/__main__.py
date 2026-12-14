"""python -m studio [--offline] [--replay FILE]"""

import argparse
from contextlib import ExitStack
from .providers import connect
from .workspace import Workspace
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
    parser.add_argument(
        "--backend", default="auto", help="opendss 或已安装的 v1 后端名"
    )
    parser.add_argument(
        "--data-root", type=Path, help="后端算例目录，内含 configs 与 node_systems"
    )
    parser.add_argument("--controllers", type=Path, help="受信任的多网络 JSON 权重索引")
    args = parser.parse_args()
    with ExitStack() as resources:
        serve(args, resources)


def serve(args, resources):
    experiment = diagnose = backend = None
    factory, networks = None, ()
    if not args.offline:
        backend = connect(
            args.backend,
            data_root=args.data_root,
            happo=args.happo,
            ppo=args.ppo,
            **({"controllers": args.controllers} if args.controllers else {}),
        )
        if backend:
            resources.callback(backend.close)
            factory, networks = backend.create, backend.networks
            experiment, diagnose = backend.experiment, backend.diagnose
    with LocalServer(
        args.port,
        factory,
        networks,
        args.replay,
        args.compare_replay,
        experiment,
        diagnose,
        Workspace(args.workspace) if args.workspace and factory else None,
        default_mode=getattr(backend, "default_mode", "native"),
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
