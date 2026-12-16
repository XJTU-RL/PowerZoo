import { livePhases } from "./analysis.js";
import { catalogs as feeders } from "./feeder-catalog.js";
import { unitCatalog, feederProfile } from "./feeder-protocol.js";
// 数据入口负责拓扑、端口符号和来源。图层与时序组件只读当前投影。
import { validateVisualization } from "./visualization-contract.js";
import { pairedStats } from "./experiment-diff.js";
import { stations, storageState } from "./holds.js";

const finite = Number.isFinite;
export const fmt = (v) =>
  !finite(v)
    ? "缺测"
    : v !== 0 && Math.abs(v) < 1e-5
      ? v.toExponential(2)
      : String(+v.toFixed(5));
export const sources = {
  synthetic: "合成示例",
  observed: "文件声明实测",
  simulation: "仿真",
};
const sourceDevice = (kind) =>
  ["Storage", "PVSystem", "Vsource", "Generator"].includes(kind);
const injection = (r, i) =>
  finite(r?.powers?.[0]?.[i]) ? -r.powers[0][i] : null;
export function owner(row) {
  if (row?.agent_id === null) return "规则控制";
  return row?.agent_id ?? "控制者缺测";
}
function index(networks, runs, layoutName = "auto") {
  const times = runs[0].frames.map((f) => f.t_s);
  const catalogs = new Map();
  for (const [network, { devices }] of Object.entries(networks)) {
    const marked = new Set();
    for (const run of runs)
      for (const frame of run.frames)
        for (const [id, row] of Object.entries(
          frame.networks[network].readings,
        ))
          if (row.agent_id) marked.add(id);
    const catalog = {};
    for (const [id, d] of Object.entries(devices)) {
      catalog[id] = {
        kind: d.kind,
        parents: d.parents ?? [],
        nodes: [],
        max_kw: d.max_kw,
        max_kwh: d.max_kwh,
        ramp_kw_s: d.ramp_kw_s,
        ...(layoutName !== "auto" ? d : {}),
        groupMarker:
          marked.has(id) && !["Bus", "Line", "Transformer"].includes(d.kind),
      };
    }
    catalogs.set(network, catalog);
  }
  return { catalogs, runs, times, layoutName };
}

export function adaptVisualization(raw) {
  const { networks, runs } = validateVisualization(raw);
  return index(networks, runs);
}

// 仅接受 Studio 自身经 Contracts 核验的 /replay.json，保留原图的绕组和控制元件。
export function adaptRecording(data) {
  const { network, devices } = data.model;
  const runs = [];
  for (const arm of ["candidate", "hold", "alternate"]) {
    if (!data[arm]) continue;
    const meta = arm === "alternate" ? data.alternate_meta : data.meta;
    const id =
      arm === "hold"
        ? "保持基线"
        : (arm === "candidate" ? "模型" : "对照") +
          " · " +
          meta.algo.toUpperCase();
    const frames = data[arm].map((f) => {
      const readings = Object.fromEntries(
        Object.entries(f.readings).map(([key, r]) => {
          const ctrl = f.trace?.[key];
          return [
            key,
            {
              ...r,
              voltage_pu: Object.fromEntries(livePhases(r)),
              target_kw: ctrl?.requested?.kw,
              set_kw: ctrl?.applied?.kw,
              set_kvar: ctrl?.applied?.kvar,
            },
          ];
        }),
      );
      return { t_s: f.seconds, networks: { [network]: { readings } } };
    });
    runs.push({ id, source: "simulation", frames });
  }
  if (
    runs.some(
      (r) =>
        r.frames.length !== runs[0].frames.length ||
        r.frames.some(
          (f, i) =>
            f.t_s !== runs[0].frames[i].t_s ||
            (i && f.t_s <= r.frames[i - 1].t_s),
        ),
    )
  )
    throw Error("单网录制执行时刻不一致");
  return index({ [network]: { devices } }, runs, network);
}

// 调频适配仅转换有设备端口读回的记录。订单和实交不进入设备端口。
export function adaptMeteredRuns(runs, { branchAt, agentAt, weatherAt } = {}) {
  if (!runs.length || runs.some((r) => !feederProfile(r.frames.meta).terminal))
    throw Error("当前实验未记录设备端口，请使用原调频回放");
  const networks = Object.fromEntries(
    stations.map((name, i) => {
      const units = new Map(
        runs[0].frames[0].sites[i].devices.map((d) => ["Unit." + d.id, d]),
      );
      const devices = unitCatalog(feeders[name], units);
      if (Object.values(devices).some((d) => d.unplaced))
        throw Error(name + " 存在未定位设备，保留原视图");
      return [name, { devices }];
    }),
  );
  const kw = (v, sign = 1) => (finite(v) ? sign * v * 1000 : null);
  const adapted = runs.map(({ frames, label }) => {
    const profile = feederProfile(frames.meta);
    return {
      id: label,
      source: "simulation",
      increment: true,
      note: profile.label + " · 无支援外部频率，非闭环 · 代表馈线",
      frames: frames.map((f, i) => ({
        t_s: f.device,
        issued_s: f.issued,
        received_s: f.receive,
        networks: Object.fromEntries(
          stations.map((name, j) => {
            const site = f.sites[j],
              readings = { ...branchAt?.(frames, f, name) },
              agents = Object.create(null);
            const pcc = f.actual?.[name]?.pcc;
            if (Array.isArray(pcc))
              readings["Vsource.source"] = {
                powers: [pcc.map((v) => (finite(v) ? -v : null))],
              };
            for (const d of site.devices) {
              const id = "Unit." + d.id,
                bus = "Bus." + d.bus;
              if (networks[name].devices[id]?.parents[0] !== bus)
                throw Error("执行段设备接线发生变化");
              readings[id] = {
                powers: [[kw(d.terminal_p_mw, -1), kw(d.terminal_q_mvar, -1)]],
                target_kw: kw(d.target_mw),
                set_kw: kw(d.p_mw),
                set_kvar: kw(d.q_mvar),
                soc: d.soc,
                available_kw: kw(d.available_mw),
                active: d.active,

                agent_id: d.agent_id,
              };
              if (d.voltage_pu) readings[bus] = { voltage_pu: d.voltage_pu };
              const agent = d.agent_id && agentAt?.(frames, i, d.agent_id);
              if (agent) agents[d.agent_id] = agent;
            }
            return [
              name,
              {
                readings,
                agents,
                weather: weatherAt?.(frames, name, f.device),
                order: site.request,
                delivered: site.delivered,
              },
            ];
          }),
        ),
      })),
    };
  });
  return index(networks, adapted, "feeder");
}
export function projectMap(catalog, frame, network, switches) {
  const { readings, weather } = frame.networks[network];
  const rows = new Map(),
    loading = {},
    voltages = new Map();
  for (const [id, row] of Object.entries(readings)) {
    const kind = catalog[id].kind;
    const p = injection(row, 0),
      q = sourceDevice(kind) ? injection(row, 1) : row.powers?.[0]?.[1];
    const info = [
      kind === "Storage" ? storageState(p) : "",
      finite(row.soc) ? fmt(row.soc * 100) + "%" : "",
      "Q " + fmt(q) + " kvar",
    ]
      .filter(Boolean)
      .join(" · ");
    rows.set(id, {
      powers: row.powers ?? [],
      closed: row.closed,
      enabled: typeof row.enabled === "boolean" ? row.enabled : undefined,
      state: [0, 1, true, false].includes(row.state) ? row.state : undefined,
      info,
    });
    if (finite(row.loading_pu)) loading[id.toLowerCase()] = row.loading_pu;
    if (kind === "Bus")
      for (const v of Object.values(row.voltage_pu ?? {})) {
        if (
          finite(v) &&
          (!voltages.has(id) ||
            Math.abs(v - 1) > Math.abs(voltages.get(id) - 1))
        )
          voltages.set(id, v);
      }
  }
  return {
    rows,
    loading,
    voltages: switches.heat ? voltages : null,
    flow: switches.flow,
    values: switches.values,
    weather: switches.weather ? weather : null,
    weatherTime: frame.t_s,
    time: frame.t_s,
    controller: (id) => (switches.agents ? owner(readings[id]) : ""),
    role: (id) => {
      const d = catalog[id],
        r = readings[id],
        p = sourceDevice(d.kind) ? injection(r, 0) : r?.powers?.[0]?.[0];
      const name =
        d.kind === "Storage" ? "储能" : d.kind === "PVSystem" ? "光伏" : d.kind;
      return [
        name + " " + id.slice(id.indexOf(".") + 1) + " · " + fmt(p) + " kW",
        !finite(p)
          ? "#506277"
          : d.kind === "PVSystem"
            ? "#a45305"
            : p < 0
              ? "#2369ac"
              : "#007969",
      ];
    },
    detail: (id) => readingText(readings[id]),
  };
}

export function readingText(r) {
  if (!r) return "本拍缺测";
  const text = [];
  if (typeof r.closed === "boolean") text.push(r.closed ? "合闸" : "断开");
  for (const [phase, v] of Object.entries(r.voltage_pu ?? {}))
    text.push(phase + " " + fmt(v) + " pu");
  r.powers?.forEach(([p, q], i) =>
    text.push(
      "端口 " + (i + 1) + " · P " + fmt(p) + " kW · Q " + fmt(q) + " kvar",
    ),
  );
  if (finite(r.loading_pu))
    text.push("负载率 " + fmt(100 * r.loading_pu) + "%");
  if (finite(r.soc)) text.push("SOC " + fmt(100 * r.soc) + "%");
  if (finite(r.tap)) text.push("档位 " + fmt(r.tap));
  if ([0, 1, true, false].includes(r.state)) text.push("状态 " + r.state);
  return text.join(" · ") || "本拍缺测";
}

export function unitSeries(run, network, id, device) {
  if (!["Storage", "PVSystem"].includes(device.kind)) return null;
  const samples = run.frames.map((frame) => {
    const r = frame.networks[network].readings[id];
    const mw = (v) => (finite(v) ? v / 1000 : null);
    return {
      t: frame.t_s,
      p_mw: mw(injection(r, 0)),
      q_mvar: mw(injection(r, 1)),
      soc: r?.soc,
      controller: owner(r),
      rated_mw: mw(device.max_kw),
      energy_mwh: mw(device.max_kwh),
      ramp_mw_s: mw(device.ramp_kw_s),
      available_mw: mw(r?.available_kw),
    };
  });
  return {
    samples,
    station: network,
    id,
    kind: device.kind === "Storage" ? "battery" : "pv",
    bus: device.parents[0].slice(4),
    source: run.source,
    timeUnit: "s",
  };
}

// 不规则采样按执行时刻逐点找峰值，不把最后一拍延长为未知持续时间。
export function comparison(data, network, id, a, b) {
  const { times, runs } = data;
  const inject = sourceDevice(data.catalogs.get(network)[id].kind);
  const label = inject ? "向母线注入" : "端口 1 流入";
  const readPort = (r, j) => (inject ? injection(r, j) : r?.powers?.[0]?.[j]);
  const fields = [
    ["p", label + " P", "kW", (r) => readPort(r, 0)],
    ["q", label + " Q", "kvar", (r) => readPort(r, 1)],
    [
      "target",
      runs[a].increment ? "有功增量指令" : "有功指令",
      "kW",
      (r) => r?.target_kw,
    ],
    ["set", "执行设定 P", "kW", (r) => r?.set_kw],
    ["setQ", "执行设定 Q", "kvar", (r) => r?.set_kvar],
    ["soc", "荷电状态", "%", (r) => (finite(r?.soc) ? r.soc * 100 : null)],
    [
      "loading",
      "负载率",
      "%",
      (r) => (finite(r?.loading_pu) ? r.loading_pu * 100 : null),
    ],
  ];
  const readings = (i) =>
    runs[i].frames.map((f) => f.networks[network].readings[id]);
  const x = readings(a),
    y = readings(b);
  if (data.catalogs.get(network)[id].parents.length > 1) {
    fields.push(
      ["p2", "端口 2 流入 P", "kW", (r) => r?.powers?.[1]?.[0]],
      ["q2", "端口 2 流入 Q", "kvar", (r) => r?.powers?.[1]?.[1]],
    );
  }
  const phases = new Set();
  for (const list of [x, y])
    for (const r of list)
      for (const k of Object.keys(r?.voltage_pu ?? {})) phases.add(k);
  for (const phase of phases)
    fields.push([
      "voltage." + phase,
      phase + " 电压",
      "pu",
      (r) => r?.voltage_pu?.[phase],
    ]);
  const weights = times.map(() => 1);
  const rows = [];
  for (const [key, name, unit, read] of fields) {
    const left = x.map(read),
      values = y.map(read);
    if (!left.some(finite) && !values.some(finite)) continue;
    const { peak } = pairedStats(left, values, weights);
    rows.push({ key, name, unit, left, values, peak });
  }
  // 两侧控制者可能不同，保留各自文件中的记录，不用设备功率估算信用。
  for (const [key, name] of [
    ["reward", "奖励"],
    ["credit", "信用"],
  ]) {
    const valuesFor = (run) =>
      run.frames.map((f) => {
        const s = f.networks[network],
          agent = s.readings[id]?.agent_id;
        return agent && Object.hasOwn(s.agents ?? {}, agent)
          ? s.agents[agent][key]
          : null;
      });
    const left = valuesFor(runs[a]),
      values = valuesFor(runs[b]);
    if (!left.some(finite) && !values.some(finite)) continue;
    rows.push({
      key,
      name,
      unit: "",
      left,
      values,
      peak: pairedStats(left, values, weights).peak,
    });
  }
  return rows.length
    ? { times, first: 0, last: times.length - 1, rows, allOnly: true }
    : null;
}
