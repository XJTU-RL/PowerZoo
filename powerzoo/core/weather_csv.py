"""气象 CSV 导入 v1：校验、单位转换并映射为 powerzoo.weather/1。

仅依赖 Python 标准库与 studio.scenarios，可独立运行于离线/无 site-packages 环境。
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
import re

from powerzoo.core.scenarios import BOUNDS, COLUMNS, FORMAT, KINDS, WeatherSeries

REQUIRED_FIELDS = ("timestamp", "poa_w_m2", "air_c", "wind_m_s")
VISUAL_FIELDS = ("wind_from_deg", "cloud_pct", "rain_mm_h")
VISUAL_DEFAULTS = {"wind_from_deg": 270.0, "cloud_pct": 0.0, "rain_mm_h": 0.0}
MISSING_TOKENS = {"", "-", "na", "n/a", "null", "nan", "none"}
TZ_RE = re.compile(r"^(?:Z|z|([+-])(\d{2}):(\d{2}))$")
LIMITS = dict(BOUNDS, panel_c=(-50, 110))

# 列名 -> (目标协议字段, 原单位, 转换函数)
COLUMN_SPECS = {
    "timestamp": ("timestamp", "ISO-8601", None),
    "poa_w_m2": ("poa_w_m2", "W/m^2", lambda v: v),
    "poa_kw_m2": ("poa_w_m2", "kW/m^2", lambda v: v * 1000.0),
    "air_c": ("air_c", "degC", lambda v: v),
    "air_k": ("air_c", "K", lambda v: v - 273.15),
    "air_f": ("air_c", "degF", lambda v: (v - 32.0) * 5.0 / 9.0),
    "wind_m_s": ("wind_m_s", "m/s", lambda v: v),
    "wind_km_h": ("wind_m_s", "km/h", lambda v: v / 3.6),
    "wind_mph": ("wind_m_s", "mph", lambda v: v * 0.44704),
    "panel_c": ("panel_c", "degC", lambda v: v),
    "panel_k": ("panel_c", "K", lambda v: v - 273.15),
    "panel_f": ("panel_c", "degF", lambda v: (v - 32.0) * 5.0 / 9.0),
    "wind_from_deg": ("wind_from_deg", "deg", lambda v: v),
    "cloud_pct": ("cloud_pct", "%", lambda v: v),
    "rain_mm_h": ("rain_mm_h", "mm/h", lambda v: v),
    "quality": ("quality", "label", None),
}

FIELD_LIMIT_KEY = {
    "poa_w_m2": "sun",
    "air_c": "ambient",
    "wind_m_s": "speed",
    "wind_from_deg": "direction",
    "cloud_pct": "cloud",
    "rain_mm_h": "rain",
    "panel_c": "panel_c",
}


def parse_tz_offset(raw):
    """解析显式时区偏移（例如 '+08:00'、'-05:00' 或 'Z'）。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("时区偏移不能为空")
    text = raw.strip()
    match = TZ_RE.fullmatch(text)
    if not match:
        raise ValueError(f"不支持的时区偏移格式 {raw!r}，请使用 ±HH:MM 或 Z")
    if text.upper() == "Z":
        return timezone.utc
    sign, hh, mm = match.groups()
    hours, minutes = int(hh), int(mm)
    if hours > 23 or minutes > 59:
        raise ValueError(f"时区偏移超出有效范围: {raw!r}")
    delta = timedelta(hours=hours, minutes=minutes)
    return timezone(delta if sign == "+" else -delta)


def parse_timestamp(raw, row_no, explicit_tz=None):
    """解析可复现的整点 ISO-8601 时间戳，禁止静默猜测时区。"""
    text = raw.strip()
    if not text:
        raise ValueError(f"第 {row_no} 行 timestamp 不能为空")
    normalized = text[:-1] + "+00:00" if text[-1] in ("Z", "z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"第 {row_no} 行时间戳格式无效: {raw!r}") from exc
    if dt.tzinfo is None:
        if explicit_tz is None:
            raise ValueError(
                f"第 {row_no} 行时间戳 {raw!r} 缺少时区偏移；禁止静默猜时区，请附带 ±HH:MM/Z 或显式传入 tz_offset"
            )
        dt = dt.replace(tzinfo=explicit_tz)
    elif explicit_tz is not None and dt.utcoffset() != explicit_tz.utcoffset(dt):
        raise ValueError(
            f"第 {row_no} 行时间戳 {raw!r} 时区偏移与显式指定的 tz_offset 不一致"
        )
    if dt.minute or dt.second or dt.microsecond:
        raise ValueError(f"第 {row_no} 行时间戳 {raw!r} 必须为整点（分/秒需为 00）")
    return dt


def _parse_number(raw, row_no, col_name):
    text = raw.strip()
    if text.lower() in MISSING_TOKENS:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"第 {row_no} 行 {col_name} 数值格式无效: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"第 {row_no} 行 {col_name} 数值不可为 NaN 或 Inf")
    return value


def _interpolate_column(values, col_name, missing_mode):
    n = len(values)
    interpolated_indices = set()
    for i, val in enumerate(values):
        if val is not None:
            continue
        if missing_mode == "reject":
            raise ValueError(
                f"第 {i + 2} 行 {col_name} 缺测；缺测不会自动填零或标成实测，请补齐或显式选择线性插补"
            )
        if i == 0 or i == n - 1:
            raise ValueError(
                f"第 {i + 2} 行（边界行）{col_name} 缺测，禁止首末外推或自动填零"
            )
    if missing_mode == "reject":
        return values, interpolated_indices
    out = list(values)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        left = i - 1
        right = i + 1
        while right < n and out[right] is None:
            right += 1
        span = right - left
        v_left, v_right = out[left], out[right]
        for j in range(left + 1, right):
            out[j] = v_left + (v_right - v_left) * (j - left) / span
            interpolated_indices.add(j)
        i = right
    return out, interpolated_indices


def parse_weather_csv(
    csv_text,
    *,
    site,
    source,
    kind="synthetic",
    tz_offset=None,
    missing="reject",
    settings=None,
):
    """把气象 CSV 文本解析、校验并转换为 powerzoo.weather/1 字典及导入报告。"""
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("CSV 内容不能为空")
    if kind not in KINDS:
        raise ValueError(f"不支持的数据类型 {kind!r}，仅支持 {', '.join(KINDS)}")
    for label, val in (("site", site), ("source", source)):
        if not isinstance(val, str) or not 1 <= len(val.strip()) <= 160:
            raise ValueError(f"缺少有效的 {label}")
    if missing not in ("reject", "interpolate"):
        raise ValueError("missing 仅支持 'reject' 或 'interpolate'")

    explicit_tz = parse_tz_offset(tz_offset) if tz_offset else None
    text = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV 缺少表头")

    raw_headers = [h.strip() if h is not None else "" for h in reader.fieldnames]
    if any(not h for h in raw_headers):
        raise ValueError("CSV 表头存在空列名")
    if len(set(raw_headers)) != len(raw_headers):
        raise ValueError("CSV 表头存在重复列名")
    reader.fieldnames = raw_headers

    col_map = {}
    conversions = {}
    for col in raw_headers:
        spec = COLUMN_SPECS.get(col)
        if spec is None:
            supported = ", ".join(COLUMN_SPECS)
            raise ValueError(f"不支持的列或单位 {col!r}；当前仅支持: {supported}")
        target, unit, conv = spec
        if target in col_map:
            raise ValueError(
                f"物理量 {target} 存在多个重复列（{col_map[target][0]} 与 {col}）"
            )
        col_map[target] = (col, unit, conv)
        if conv is not None and col != target:
            conversions[col] = f"{col} -> {target} ({unit})"

    missing_req = [req for req in REQUIRED_FIELDS if req not in col_map]
    if missing_req:
        raise ValueError(f"CSV 缺少必填列: {', '.join(missing_req)}")

    raw_rows = list(reader)
    if not 2 <= len(raw_rows) <= 169:
        raise ValueError(
            "CSV 需要 2–169 行有效整点记录（1–168 个有效小时区间 + 1 行终点预览）"
        )

    timestamps = []
    columns_data = {
        target: [] for target in col_map if target not in ("timestamp", "quality")
    }
    raw_quality = [] if "quality" in col_map else None

    for idx, row in enumerate(raw_rows):
        row_no = idx + 2
        if None in row:
            raise ValueError(f"第 {row_no} 行列数多于表头")
        if any(row[h] is None for h in raw_headers):
            raise ValueError(f"第 {row_no} 行列数少于表头")
        cleaned = {h: row[h] for h in raw_headers}

        ts_col = col_map["timestamp"][0]
        dt = parse_timestamp(cleaned[ts_col], row_no, explicit_tz)
        if idx > 0:
            if dt.utcoffset() != timestamps[0].utcoffset():
                raise ValueError(f"第 {row_no} 行时区偏移与首行不一致")
            diff = (dt - timestamps[-1]).total_seconds()
            if diff == 0:
                raise ValueError(f"第 {row_no} 行时间戳重复: {dt.isoformat()}")
            if diff < 0:
                raise ValueError(f"第 {row_no} 行时间戳未按递增排列: {dt.isoformat()}")
            if diff != 3600:
                raise ValueError(
                    f"第 {row_no} 行与上一行间隔为 {int(diff)} s，必须严格为 3600 s 连续整点"
                )
        timestamps.append(dt)

        for target, (col_name, _, conv) in col_map.items():
            if target in ("timestamp", "quality"):
                continue
            num = _parse_number(cleaned[col_name], row_no, col_name)
            columns_data[target].append(conv(num) if num is not None else None)

        if raw_quality is not None:
            q_col = col_map["quality"][0]
            q_val = cleaned[q_col].strip()
            if q_val.lower() in MISSING_TOKENS:
                raw_quality.append(None)
            elif q_val not in (kind, "imputed"):
                raise ValueError(
                    f"第 {row_no} 行 quality={q_val!r} 无效；仅允许 {kind!r} 或 'imputed'"
                )
            else:
                raw_quality.append(q_val)

    interpolated_rows = set()
    for target, vals in list(columns_data.items()):
        col_name = col_map[target][0]
        filled, idxs = _interpolate_column(vals, col_name, missing)
        columns_data[target] = filled
        interpolated_rows.update(idxs)

    # 区间边界值域校验
    for target, vals in columns_data.items():
        low, high = LIMITS[FIELD_LIMIT_KEY[target]]
        col_name = col_map[target][0]
        for idx, val in enumerate(vals):
            if not low <= val <= high:
                raise ValueError(
                    f"第 {idx + 2} 行 {col_name} 转换后数值 {val:.4g} 超出允许范围 [{low}, {high}]"
                )

    derived_panel = "panel_c" not in columns_data
    if derived_panel:
        columns_data["panel_c"] = [
            air + 0.03 * poa
            for air, poa in zip(columns_data["air_c"], columns_data["poa_w_m2"])
        ]

    visual_defaults = []
    for v_field in VISUAL_FIELDS:
        if v_field not in columns_data:
            columns_data[v_field] = [VISUAL_DEFAULTS[v_field]] * len(raw_rows)
            visual_defaults.append(v_field)

    qualities = []
    for idx in range(len(raw_rows)):
        if idx in interpolated_rows:
            qualities.append("imputed")
        elif raw_quality is not None:
            if raw_quality[idx] is None:
                raise ValueError(
                    f"第 {idx + 2} 行 quality 缺失；未插补行不得省略 quality 标记"
                )
            qualities.append(raw_quality[idx])
        else:
            qualities.append(kind)

    samples = []
    for idx in range(len(raw_rows)):
        samples.append(
            [
                idx * 3600,
                columns_data["poa_w_m2"][idx],
                columns_data["air_c"][idx],
                columns_data["wind_m_s"][idx],
                columns_data["wind_from_deg"][idx],
                columns_data["cloud_pct"][idx],
                columns_data["rain_mm_h"][idx],
                columns_data["panel_c"][idx],
                qualities[idx],
            ]
        )

    series = dict(
        schema=FORMAT,
        kind=kind,
        site=site.strip(),
        source=source.strip(),
        start=timestamps[0].isoformat(),
        step_s=3600,
        columns=COLUMNS.copy(),
        samples=samples,
        settings=dict(settings or {}),
    )
    # 复用既有协议入口校验连续时间、来源、值域和质量标签
    checked = WeatherSeries(series, 3600)
    report = dict(
        rows=len(samples),
        intervals=len(samples) - 1,
        sha256=checked.sha,
        tz_applied=explicit_tz.tzname(timestamps[0]) if explicit_tz else None,
        conversions=conversions,
        imputed_rows=[i + 2 for i in sorted(interpolated_rows)],
        derived_panel=derived_panel,
        visual_only_defaults=visual_defaults,
    )
    return checked.data, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_file", type=Path, help="输入气象 CSV 路径")
    parser.add_argument("--site", required=True, help="站点名称")
    parser.add_argument("--source", required=True, help="数据来源声明")
    parser.add_argument("--kind", default="synthetic", choices=KINDS)
    parser.add_argument("--tz", dest="tz_offset", help="显式时区偏移，例如 +08:00 或 Z")
    parser.add_argument(
        "--missing", default="reject", choices=("reject", "interpolate")
    )
    parser.add_argument(
        "--schedule", action="store_true", help="启用分时与温度负荷响应"
    )
    parser.add_argument("--cycle", action="store_true", help="启用日照时段图标显示")
    parser.add_argument(
        "-o", "--output", type=Path, help="输出 powerzoo.weather/1 JSON"
    )
    args = parser.parse_args(argv)
    settings = {}
    if args.schedule:
        settings["schedule"] = True
    if args.cycle:
        settings["cycle"] = True
    data, report = parse_weather_csv(
        args.csv_file.read_text(encoding="utf-8"),
        site=args.site,
        source=args.source,
        kind=args.kind,
        tz_offset=args.tz_offset,
        missing=args.missing,
        settings=settings,
    )
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"已导出 {report['intervals']} 个小时区间至 {args.output}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
