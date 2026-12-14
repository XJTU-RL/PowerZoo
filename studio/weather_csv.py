"""旧入口兼容层。"""

from powerzoo.core.weather_csv import (
    REQUIRED_FIELDS,
    VISUAL_FIELDS,
    VISUAL_DEFAULTS,
    MISSING_TOKENS,
    TZ_RE,
    LIMITS,
    COLUMN_SPECS,
    FIELD_LIMIT_KEY,
    parse_tz_offset,
    parse_timestamp,
    parse_weather_csv,
    main,
)

__all__ = [
    "REQUIRED_FIELDS",
    "VISUAL_FIELDS",
    "VISUAL_DEFAULTS",
    "MISSING_TOKENS",
    "TZ_RE",
    "LIMITS",
    "COLUMN_SPECS",
    "FIELD_LIMIT_KEY",
    "parse_tz_offset",
    "parse_timestamp",
    "parse_weather_csv",
    "main",
]

if __name__ == "__main__":
    main()
