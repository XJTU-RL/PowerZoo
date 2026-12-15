// IEEE 9 Bus 独立量测。支路键 a-b 的正方向为 a 到 b。
const machines = ["G1", "G2", "G3"];
const fields = ["p_mw", "q_mvar", "speed_pu", "hz"];
const branches = [
  "4-5",
  "4-6",
  "5-7",
  "6-9",
  "7-8",
  "8-9",
  "1-4",
  "2-7",
  "3-9",
];

function check(ok, message) {
  if (!ok) throw new Error(message);
}

function record(value) {
  return value && typeof value === "object" && !Array.isArray(value);
}

function mapKeys(keys, fn) {
  return Object.fromEntries(keys.map((key) => [key, fn(key)]));
}

function measurements(values, keys, path) {
  if (values != null)
    check(
      record(values) && Object.keys(values).every((k) => keys.includes(k)),
      path + " 量测键无效",
    );
  return mapKeys(keys, (key) => {
    const v = values?.[key] ?? null;
    check(
      v === null ||
        (Number.isFinite(v) &&
          (!(key === "speed_pu" || key === "hz") || v >= 0)),
      path + " " + key + " 无效",
    );
    return v;
  });
}

export function parseGrid(raw) {
  check(raw?.schema === "powerzoo.ieee9.v1", "主网量测版本不匹配");
  check(
    ["synthetic", "observed", "simulation"].includes(raw.source),
    "主网量测来源无效",
  );
  check(Array.isArray(raw.samples) && raw.samples.length, "主网量测为空");
  let previous = -1;
  const samples = raw.samples.map((row, i) => {
    const path = "主网第 " + (i + 1) + " 帧";
    const t = row?.t_s;
    check(
      Number.isFinite(t) && t >= 0 && t > previous,
      path + " 时间应严格递增",
    );
    previous = t;
    const g = row.generators;
    if (g != null)
      check(
        record(g) && Object.keys(g).every((id) => machines.includes(id)),
        path + " 机组编号无效",
      );
    return {
      t_s: t,
      generators: mapKeys(machines, (id) =>
        measurements(g?.[id], fields, path + " " + id),
      ),
      flows: measurements(row.flows, branches, path),
    };
  });
  return { schema: raw.schema, source: raw.source, samples };
}

export function gridAt(data, t) {
  const rows = data?.samples;
  if (
    !rows?.length ||
    !Number.isFinite(t) ||
    t < rows[0].t_s ||
    t > rows.at(-1).t_s
  )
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
    r = (t - a.t_s) / (b.t_s - a.t_s);
  const mix = (x, y) => (x == null || y == null ? null : x * (1 - r) + y * r);
  return {
    t_s: t,
    generators: mapKeys(machines, (id) =>
      mapKeys(fields, (k) => mix(a.generators[id][k], b.generators[id][k])),
    ),
    flows: mapKeys(branches, (k) => mix(a.flows[k], b.flows[k])),
  };
}

// 仅随合成演示启用。三机同频，按固定比例承担 Bus6 脉冲，Q 仅作示意。
// 假设环线无损且电抗与长度成正比，按节点守恒和环路相角差之和为零分流。
export function demoGrid(frame) {
  if (!frame?.synthetic) return null;
  const pulse = (12 * (60 - frame.hz)) / 0.09;
  const [load8, load6, load5] = frame.sites.map(
    (s, i) => [100, 90 + pulse, 125][i] - s.delivered / 1000,
  );
  const extra = load5 + load6 + load8 - 315;
  const p1 = 67 + extra * 0.4,
    p2 = 163 + extra * 0.35,
    p3 = 85 + extra * 0.25;
  const machine = (p_mw, q_mvar) => ({
    p_mw,
    q_mvar,
    speed_pu: frame.hz / 60,
    hz: frame.hz,
  });
  // 环路 4→5→7→8→9→6→4，每段偏移为沿途累计注入。
  const offsets = [
    0,
    -load5,
    p2 - load5,
    p2 - load5 - load8,
    p2 - load5 - load8 + p3,
    -p1,
  ];
  const lengths = [50, 100, 50, 100, 100, 50];
  const f45 = -offsets.reduce((s, v, i) => s + v * lengths[i], 0) / 450;
  return {
    t_s: frame.t,
    disturbance_mw: pulse,
    demand_kw: frame.sites.reduce((sum, site) => sum + site.request, 0),
    generators: {
      G1: machine(p1, 27 + extra * 0.1),
      G2: machine(p2, 7 + extra * 0.08),
      G3: machine(p3, -11 + extra * 0.05),
    },
    flows: {
      "1-4": p1,
      "2-7": p2,
      "3-9": p3,
      "4-5": f45,
      "4-6": p1 - f45,
      "5-7": f45 + offsets[1],
      "7-8": f45 + offsets[2],
      "8-9": f45 + offsets[3],
      "6-9": -(f45 + offsets[4]),
    },
  };
}
