// 与 powerzoo.contracts.visualization 对齐。只验证原件，不填补缺测或执行求解。
const ports = {
  Bus: 0,
  Line: 2,
  Transformer: 2,
  Load: 1,
  Vsource: 1,
  Storage: 1,
  PVSystem: 1,
  Generator: 1,
  Capacitor: 1,
};
const weather = {
  cloud_pct: [0, 100],
  wind_deg: [0, 360],
  wind_mps: [0],
  temp_c: [],
  poa_wm2: [0],
  pv_kw: [0],
  wind_kw: [0],
};

function check(ok, path) {
  if (!ok) throw Error("可视化协议字段无效：" + path);
}
function record(value, path) {
  check(
    value !== null && typeof value === "object" && !Array.isArray(value),
    path,
  );
  return value;
}
function identifier(value, path) {
  check(
    typeof value === "string" &&
      value.trim() &&
      !["__proto__", "prototype", "constructor"].includes(value),
    path,
  );
}
function number(value, path, min = -Infinity, max = Infinity) {
  if (value != null)
    check(Number.isFinite(value) && value >= min && value <= max, path);
}
function topology(network, name) {
  const entries = Object.entries(record(network.devices, name + ".devices"));
  check(entries.length && entries.length <= 1024, name + ".devices");
  const buses = new Set(),
    folded = new Set(),
    counts = new Map();
  for (const [id, d] of entries) {
    const path = name + "." + id;
    const { kind } = record(d, path);
    check(
      typeof kind === "string" &&
        Object.hasOwn(ports, kind) &&
        id.startsWith(kind + ".") &&
        id.slice(kind.length + 1).trim(),
      path,
    );
    check(!folded.has(id.toLowerCase()), path);
    folded.add(id.toLowerCase());
    for (const k of ["max_kw", "max_kwh", "ramp_kw_s"])
      number(d[k], path + "." + k, 0);
    counts.set(id, ports[kind]);
    if (kind === "Bus") buses.add(id);
  }
  check(buses.size && buses.size <= 256, name + ".Bus");
  for (const [id, { parents = [] }] of entries) {
    check(
      Array.isArray(parents) &&
        parents.length === counts.get(id) &&
        parents.every((key) => buses.has(key)) &&
        new Set(parents).size === parents.length,
      name + "." + id + ".parents",
    );
  }
  return counts;
}
function reading(row, count, path) {
  if (row.powers != null) {
    check(
      Array.isArray(row.powers) && row.powers.length === count,
      path + ".powers",
    );
    for (const [i, pair] of row.powers.entries()) {
      const port = path + ".powers[" + i + "]";
      check(Array.isArray(pair) && pair.length === 2, port);
      for (const v of pair) number(v, port);
    }
  }
  for (const field of ["target_kw", "set_kw", "set_kvar"])
    number(row[field], path + "." + field);
  number(row.available_kw, path + ".available_kw", 0);
  number(row.soc, path + ".soc", 0, 1);
  number(row.loading_pu, path + ".loading_pu", 0);
  for (const field of ["active", "closed", "enabled", "state"])
    check(
      row[field] == null || typeof row[field] === "boolean",
      path + "." + field,
    );
  if (row.agent_id != null) identifier(row.agent_id, path + ".agent_id");
  if (row.voltage_pu != null) {
    for (const [phase, v] of Object.entries(
      record(row.voltage_pu, path + ".voltage_pu"),
    )) {
      identifier(phase, path);
      number(v, path + ".voltage_pu." + phase, 0);
    }
  }
}
function networkFrame(
  { readings, weather: sample, agents = {} },
  counts,
  path,
) {
  for (const [key, row] of Object.entries(
    record(readings, path + ".readings"),
  )) {
    const device = path + ".readings." + key;
    check(counts.has(key), device);
    reading(record(row, device), counts.get(key), device);
  }
  if (sample != null) {
    record(sample, path + ".weather");
    for (const [k, limits] of Object.entries(weather))
      number(sample[k], path + ".weather." + k, ...limits);
  }
  for (const [key, row] of Object.entries(record(agents, path + ".agents"))) {
    const agent = path + ".agents." + key;
    identifier(key, agent);
    record(row, agent);
    for (const k of ["reward", "credit"]) number(row[k], agent + "." + k);
    for (const k of ["observation", "action"]) {
      for (const v of Array.isArray(row[k]) ? row[k] : [row[k]])
        number(v, agent + "." + k);
    }
  }
}
export function validateVisualization(doc) {
  check(doc?.schema === "powerzoo.visualization.v1", "schema");
  const networks = Object.entries(record(doc.networks, "networks"));
  check(networks.length && networks.length <= 32, "networks");
  const models = new Map();
  for (const [key, model] of networks) {
    identifier(key, "networks");
    models.set(key, topology(record(model, key), key));
  }
  check(
    Array.isArray(doc.runs) && doc.runs.length && doc.runs.length <= 4,
    "runs",
  );
  const ids = new Set(),
    clock = [];
  for (const [i, run] of doc.runs.entries()) {
    const path = "runs[" + i + "]";
    const { id, frames, source } = record(run, path);
    identifier(id, path + ".id");
    check(!ids.has(id), path + ".id");
    ids.add(id);
    check(
      ["simulation", "observed", "synthetic"].includes(source),
      path + ".source",
    );
    check(
      Array.isArray(frames) &&
        frames.length &&
        (!i || frames.length === clock.length),
      path + ".frames",
    );
    for (const [j, frame] of frames.entries()) {
      const pos = path + ".frames[" + j + "]";
      const {
        t_s: t,
        issued_s,
        received_s,
        networks: states,
      } = record(frame, pos);
      check(
        Number.isFinite(t) &&
          t >= 0 &&
          (i ? t === clock[j] : !j || t > clock[j - 1]),
        pos + ".t_s",
      );
      if (!i) clock.push(t);
      number(issued_s, pos + ".issued_s", -Infinity, t);
      number(received_s, pos + ".received_s", t);
      check(
        Object.keys(record(states, pos + ".networks")).length === models.size,
        pos + ".networks",
      );
      for (const [name, counts] of models) {
        check(Object.hasOwn(states, name), pos + ".networks");
        networkFrame(record(states[name], name), counts, pos + "." + name);
      }
    }
  }
  return doc;
}
