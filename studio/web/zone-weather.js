// 气象时间是距带时区的 start 的秒数，与回放对齐由调用方决定。
const bounds = {
  cloud_pct: [0, 100],
  wind_mps: [0, 150],
  wind_deg: [0, 360],
  gust_mps: [0, 150],
  poa_wm2: [0, 2000],
  temp_c: [-100, 80],
  pv_kw: [0, Infinity],
  wind_kw: [0, Infinity],
};
const fields = Object.keys(bounds);

function check(ok, message) {
  if (!ok) throw new Error(message);
}
function record(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
function readings(row, limits, path) {
  check(record(row), path + " 需要气象记录");
  const result = {};
  for (const field of fields) {
    const value = row[field] ?? null;
    const [min, max] = bounds[field];
    check(
      value === null ||
        (Number.isFinite(value) &&
          value >= min &&
          value <= (limits[field] ?? max)),
      path + " 的 " + field + " 超出范围或格式错误",
    );
    result[field] = field === "wind_deg" && value === 360 ? 0 : value;
  }
  check(
    result.gust_mps === null ||
      result.wind_mps === null ||
      result.gust_mps >= result.wind_mps,
    path + " 的阵风低于风速",
  );
  return result;
}

function parseStation(name, station) {
  check(
    record(station) && Array.isArray(station.samples) && station.samples.length,
    name + " 缺少气象样本",
  );
  const { pv_capacity_kw, wind_capacity_kw } = station;
  const limits = { pv_kw: pv_capacity_kw, wind_kw: wind_capacity_kw };
  check(
    Object.values(limits).every((v) => Number.isFinite(v) && v >= 0),
    name + " 的风光容量无效",
  );
  let previous = -1;
  const samples = station.samples.map((row, i) => {
    const path = name + " 第 " + (i + 1) + " 个样本";
    const t_s = row?.t_s;
    check(
      Number.isFinite(t_s) && t_s >= 0 && t_s > previous,
      path + " 的 t_s 须非负且严格递增",
    );
    previous = t_s;
    return {
      t_s,
      ...readings(row, limits, path),
      forecast:
        row.forecast == null
          ? null
          : readings(row.forecast, limits, path + " 预测"),
    };
  });
  return { pv_capacity_kw, wind_capacity_kw, samples };
}

export function parseWeather(raw) {
  check(raw?.schema === "powerzoo.zone-weather.v1", "分区气象文件版本不匹配");
  const { schema, source, start, seed } = raw;
  check(["synthetic", "observed"].includes(source), "气象来源无效");
  check(seed === undefined || Number.isSafeInteger(seed), "随机种子必须为整数");
  const iso =
    /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})$/;
  check(
    typeof start === "string" &&
      iso.test(start) &&
      Number.isFinite(Date.parse(start)) &&
      new Date(start.slice(0, 10)).toISOString().slice(0, 10) ===
        start.slice(0, 10),
    "start 需要带时区的 ISO 日期时间",
  );
  check(
    record(raw.stations) && Object.keys(raw.stations).length,
    "分区气象文件缺少站点",
  );
  const stations = {};
  for (const [name, station] of Object.entries(raw.stations)) {
    check(["IEEE34", "IEEE13", "IEEE37"].includes(name), "气象站点不匹配");
    stations[name] = parseStation(name, station);
  }
  return {
    schema,
    source,
    start,
    ...(seed === undefined ? {} : { seed }),
    stations,
  };
}

function interpolate(a, b, fraction) {
  if (!a || !b) return null;
  const values = {};
  for (const key of fields) {
    const x = a[key],
      y = b[key];
    if (x === null || y === null) values[key] = null;
    else if (key === "wind_deg") {
      const arc = ((y - x + 540) % 360) - 180;
      values[key] = (x + arc * fraction + 360) % 360;
    } else values[key] = x + (y - x) * fraction;
  }
  return values;
}

export function weatherAt(data, name, t) {
  const rows = data?.stations?.[name]?.samples;
  if (!rows || !Number.isFinite(t) || t < rows[0].t_s || t > rows.at(-1).t_s)
    return null;
  let lo = 0,
    hi = rows.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].t_s < t) lo = mid + 1;
    else hi = mid;
  }
  const b = rows[lo];
  if (b.t_s === t) return b;
  const a = rows[lo - 1],
    f = (t - a.t_s) / (b.t_s - a.t_s);
  return {
    t_s: t,
    ...interpolate(a, b, f),
    forecast: interpolate(a.forecast, b.forecast, f),
  };
}
