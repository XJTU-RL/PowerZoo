"""无界面天气对照。输入输出遵循 RESEARCH.md，在线工厂只在入口装配。"""

from contextlib import closing
from pathlib import Path
import argparse
import json

from .scenarios import Weather, digest, generate


def intervals(box, series, commands):
    """只保留区间左端完整帧和该区间结算值。最后一个边界不额外积分。"""
    current = box.run("scenario", series=series)
    count = current["weather"]["series"]["intervals"]
    if commands is not None and (
        not isinstance(commands, list) or len(commands) != count
    ):
        raise ValueError("动作序列必须逐区间对齐")
    for index in range(count):
        if commands is not None:
            actions = commands[index]
            if not isinstance(actions, dict) or (
                "Load.*" in actions
                and any(k.startswith("Load.") and k != "Load.*" for k in actions)
            ):
                raise ValueError("每行须为设备映射，全网负荷不能和单负荷同时设置")
            for key, value in sorted(actions.items()):
                current = box.run("preview", key=key, value=value)
        after = box.run("step")
        yield dict(
            frame=dict(current, interval=None),
            settlement=after["interval"],
            end_s=after["seconds"],
        )
        current = after


def study(factory, networks, series, plan=None, commands=None):
    for network in networks:
        with closing(factory(network=network, weather=True, plan=plan)) as box:
            model = box.description()
            yield dict(
                schema="powerzoo.study/1",
                record="case",
                network=network,
                model_sha256=model["sha"],
                weather_sha256=digest(series),
                commands=commands,
                model=model,
                series=series,
            )
            for data in intervals(box, series, commands):
                yield dict(record="interval", network=network, **data)


def main():
    from importlib.util import find_spec

    if find_spec("studio.adapters") is None:
        raise SystemExit("批量求解需要在 PowerZoo 源码环境运行")
    from .adapters.powerzoo import NETWORKS, create

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=NETWORKS, nargs="+", default=list(NETWORKS))
    parser.add_argument("--weather", type=Path, help="版本 1 天气序列 JSON")
    parser.add_argument(
        "--commands", type=Path, help="每区间一个设备指令映射，缺省保持上一次指令"
    )
    parser.add_argument("--plan", type=Path, help="单个风光算例的模型方案")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.plan and len(args.case) != 1:
        parser.error("模型方案只能绑定一个算例")
    series = (
        json.loads(args.weather.read_text(encoding="utf-8"))
        if args.weather
        else generate(
            Weather(cycle=True, schedule=True, spread=35, persistence=50, start_hour=0)
        )
    )
    plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
    commands = (
        json.loads(args.commands.read_text(encoding="utf-8")) if args.commands else None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for record in study(create, args.case, series, plan, commands):
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.write(
            json.dumps(
                dict(
                    record="complete", networks=args.case, weather_sha256=digest(series)
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
