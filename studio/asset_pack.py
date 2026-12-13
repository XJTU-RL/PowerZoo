"""外部资源只接受声明数据。设备数值仍交给模型事务逐项校验。"""

from hashlib import sha256
import json
import math
import re


def read_pack(path):
    if path.stat().st_size > 256 * 1024:
        raise ValueError("资源包超过 256 KiB")
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    check = path.with_suffix(path.suffix + ".sha256")
    if check.exists() and check.read_text(encoding="utf-8").split()[:1] != [digest]:
        raise ValueError("资源校验值不一致")
    data = json.loads(payload)
    if data.get("schema") != 1 or not all(
        isinstance(data[k], str) and data[k] for k in ("id", "version", "source")
    ):
        raise ValueError("资源版本或元数据无效")
    for item in data["palettes"]:
        for key in ("roofs", "offices"):
            if not 1 <= len(item[key]) <= 16 or any(
                not re.fullmatch("#[0-9a-fA-F]{6}", v) for v in item[key]
            ):
                raise ValueError("配色无效")
    for item in data["presets"]:
        if (
            not isinstance(item["kind"], str)
            or not item["values"]
            or any(
                type(v) not in (float, int) or not math.isfinite(v)
                for v in item["values"].values()
            )
        ):
            raise ValueError("模板参数无效")
    return dict(
        id=data["id"],
        version=data["version"],
        digest=digest,
        palettes=data["palettes"],
        presets=data["presets"],
    )
