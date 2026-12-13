"""独立资源构建器。只打包明确列入目录的声明数据，不扫描工作区。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def build(data):
    if (
        data.keys() != {"schema", "id", "version", "source", "palettes", "presets"}
        or data["schema"] != 1
    ):
        raise ValueError("资源结构版本无效")
    if (
        not re.fullmatch(r"[a-z0-9.-]+", data["id"])
        or not re.fullmatch(r"\d+\.\d+\.\d+", data["version"])
        or not data["source"].strip()
    ):
        raise ValueError("包标识、版本或来源无效")
    names = set()
    for item in data["palettes"] + data["presets"]:
        name = item["name"]
        if not name.strip() or name in names:
            raise ValueError("资源名称必须非空且唯一")
        names.add(name)
    for item in data["palettes"]:
        if item.keys() != {"name", "roofs", "offices"}:
            raise ValueError("配色字段无效")
        for colors in (item["roofs"], item["offices"]):
            if not 1 <= len(colors) <= 16 or any(
                not re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors
            ):
                raise ValueError("颜色必须是六位十六进制")
    for item in data["presets"]:
        if (
            item.keys() != {"name", "kind", "values"}
            or not item["values"]
            or not item["kind"].isidentifier()
        ):
            raise ValueError("设备模板无效")
        for key, value in item["values"].items():
            if (
                not re.fullmatch(r"%?[A-Za-z][A-Za-z0-9]*", key)
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise ValueError("仅接受有限数值属性")
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("catalog.json")
    )
    parser.add_argument("--output", type=Path, help="生成单文件 JSON 和 SHA-256 校验值")
    args = parser.parse_args()
    payload = build(json.loads(args.input.read_text(encoding="utf-8")))
    digest = hashlib.sha256(payload).hexdigest()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        args.output.with_suffix(args.output.suffix + ".sha256").write_text(
            digest + "  " + args.output.name + "\n", encoding="utf-8"
        )
    print("资源校验通过", digest)


if __name__ == "__main__":
    main()
