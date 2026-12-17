// 原件经过各自的解析器校验后，视图只读取这里声明的能力。
// 旧矩阵没有 protocol，只有这类记录才允许按来源区分控制方式。
const base = Object.freeze({
  label: "",
  external: false,
  transfer: false,
  agentPreference: false,
  terminal: false,
  operatingBounds: false,
  mechanical: false,
  windowed: false,
  frozenSwap: false,
  matchedOrders: false,
  preferenceTime: null,
});
const bidding = Object.freeze({ ...base, label: "R5.5" });
const externalSource = "external-bus8";
const transfer = Object.freeze({
  ...base,
  label: "R5.6",
  external: true,
  transfer: true,
});
const agents = Object.freeze({
  ...base,
  label: "R5.7",
  external: true,
  terminal: true,
  agentPreference: true,
});
const windowed = Object.freeze({
  ...base,
  label: "R5.9",
  external: true,
  terminal: true,
  operatingBounds: true,
  mechanical: true,
  windowed: true,
  preferenceTime: 30.6,
});
const profiles = new Map([
  ["r57", agents],
  ["r59", windowed],
  [
    "r511",
    Object.freeze({
      ...windowed,
      label: "R5.11",
      frozenSwap: true,
      matchedOrders: true,
    }),
  ],
  ["r510", Object.freeze({ ...windowed, label: "R5.10", frozenSwap: true })],
]);

export function feederProfile(meta) {
  const protocol = typeof meta === "string" ? meta : meta?.protocol;
  if (protocol != null) return profiles.get(protocol) ?? base;
  if (meta?.source === externalSource) return transfer;
  return meta?.matrix ? bidding : base;
}

export const isDeviceProtocol = (protocol) => feederProfile(protocol).windowed;
export const hasTerminal = (protocol) => feederProfile(protocol).terminal;

export function preferenceAt(meta, time, before = "选择前") {
  const t = feederProfile(meta).preferenceTime;
  if (!Number.isFinite(t) || !Number.isFinite(time)) return "缺测";
  return time >= t ? "沿用 " + t + " s 选择" : before;
}

export function frequencyLabel(meta) {
  if (feederProfile(meta).external)
    return externalSource + " · 无支援外部输入 · 非闭环";
  if (meta?.matrix) return "无支援输入 · 非闭环";
  if (!meta) return "主网采样频率";
  if (meta.frequency_source === "bus8") return "原生 Bus8";
  if (meta.frequency_source === "coi") return "三机等值 · 惯量中心 COI";
  return "测频来源未提供";
}

export function protocolLabel(meta) {
  const p = feederProfile(meta);
  if (p.windowed) {
    const name = p.matchedOrders
      ? "同订单对照 · " + meta.policyLabel
      : p.frozenSwap
        ? "冻结互换 · " + meta.policyLabel
        : meta.arm + " · " + meta.plan;
    const end = +(meta.duration_s - meta.hold_s).toFixed(9);
    return (
      p.label +
      " · " +
      name +
      " · " +
      meta.step_mw +
      " MW · 工况 " +
      meta.case +
      " · " +
      externalSource +
      " 无支援外部输入 · 执行 " +
      meta.start_s +
      "–" +
      end +
      " s，到账窗口 [" +
      meta.event.start_s +
      ", " +
      meta.event.stop_s +
      ") s"
    );
  }
  if (p.external)
    return p.label + " · " + externalSource + " 外部输入 · 无闭环频率";
  if (p === bidding) return p.label + " · 固定输入诊断 · 无闭环频率";
  return meta?.frequency_source === "coi"
    ? "三机等值 COI"
    : frequencyLabel(meta);
}

// 同类馈线聚合单元只借用接线目录中的母线，绝不套用旧单机位置。
export function unitCatalog(base, units) {
  if (!units) return base;
  const catalog = Object.fromEntries(
    Object.entries(base).filter(
      ([, d]) => d.kind !== "Storage" && d.kind !== "PVSystem",
    ),
  );
  for (const [id, u] of units) {
    const parent = "Bus." + u.bus;
    catalog[id] = {
      kind: u.kind === "battery" ? "Storage" : "PVSystem",
      parents: [parent],
      unplaced: base[parent]?.kind !== "Bus",
      max_kw: Number.isFinite(u.rated_mw) ? u.rated_mw * 1000 : null,
      max_kwh: Number.isFinite(u.energy_mwh) ? u.energy_mwh * 1000 : null,
      ramp_kw_s: Number.isFinite(u.ramp_mw_s) ? u.ramp_mw_s * 1000 : null,
    };
  }
  return catalog;
}

// 合并视图以端口读回绘曲线，原始执行设定另存；两者不得互相补缺。
export function unitSample(row, t, protocol) {
  if (!row) return { t };
  if (!hasTerminal(protocol)) return { ...row, t };
  return {
    ...row,
    t,
    set_p_mw: row.p_mw,
    set_q_mvar: row.q_mvar,
    p_mw: row.terminal_p_mw ?? null,
    q_mvar: row.terminal_q_mvar ?? null,
    controller: feederProfile(protocol).mechanical
      ? "设备策略（未记录独立 ID）"
      : row.agent_id === null
        ? "规则执行"
        : (row.agent_id ?? "控制者缺测"),
  };
}
