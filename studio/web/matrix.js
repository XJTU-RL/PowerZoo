// R5.5 / R5.6 的外部输入诊断。文件只有派单与执行，不含闭环频率。
import { stations } from "./holds.js";

export const matrixOrder = ["IEEE13", "IEEE37", "IEEE34"];
const weights = [7, 6, 2];
const pairs = matrixOrder.flatMap((from) =>
  matrixOrder.filter((to) => to !== from).map((to) => [from, to]),
);
export function transferAction(action) {
  const [from, to] =
    action > 0 ? pairs[Math.floor((action - 1) / 2)] : [null, null];
  return {
    action,
    from,
    to,
    fraction: action > 0 ? (action % 2 ? 0.5 : 1) : null,
  };
}

const limit = 64 * 1024 * 1024;
function check(ok, what) {
  if (!ok) throw new Error("固定输入轨迹：" + what);
}
function kw(v) {
  check(Number.isFinite(v * 1000) && Number.isFinite(v), "功率无效");
  return v * 1000;
}
function ratio(v) {
  return Number.isFinite(v) && v >= 0 && v <= 1;
}

function metadata(data) {
  const { policy, step_mw, reserve_mw, ledger, source } = data;
  const external = source === "external-bus8";
  check(source === undefined || external, "不支持的输入来源");
  if (external) check(reserve_mw === 10, "合同总量应为 10 MW");
  const policies = external
    ? /^(original|legacy|fixed|reported|greedy|(credit|ppo|response)-[0-9]+)$/
    : /^(fixed|capacity|old_ports|no_q|(credit|ppo)-[0-9]+)$/;
  check(
    typeof policy === "string" && policies.test(policy),
    "不支持的控制策略",
  );
  check(
    Number.isFinite(step_mw) &&
      step_mw > 0 &&
      Number.isFinite(reserve_mw) &&
      reserve_mw > 0 &&
      Number.isInteger(data.case),
    "工况或备用容量无效",
  );
  const feeder_copies = {};
  for (const [i, name] of stations.entries()) {
    const site = ledger?.[name];
    check(
      site?.spec?.site === name &&
        site.bus === [8, 6, 5][i] &&
        Number.isSafeInteger(site.spec.copies) &&
        site.spec.copies > 0,
      "站点或馈线份数无效",
    );
    feeder_copies[name] = site.spec.copies;
  }
  return {
    matrix: true,
    source,
    arm: policy,
    case: data.case,
    contract_mw: reserve_mw,
    step_mw,
    feeder_copies,
    nominal_hz: 50,
    hold_s: 0.1,
    measurement_s: 0.02,
    dispatch_s: 0.2,
    uplink_s: 0.04,
    gain_mw_per_hz: 80,
    deadband_hz: 0.05,
    duration_s: 100,
    event: { bus: 6, start_s: 30, stop_s: 60 },
  };
}

function contract(request, cap, i) {
  return (Math.max(-cap, Math.min(cap, request)) * weights[i]) / 15;
}

// 数字动作须与订单一致。规则可能未分完系统请求，单独按原订单展示。
function checkTransfer(d, cap) {
  if (d.action === null) return;
  const expected = weights.map((_, i) => contract(d.request, cap, i));
  if (d.action > 0 && d.request > 0 && d.request < cap) {
    const { from, to, fraction } = transferAction(d.action);
    const i = matrixOrder.indexOf(from),
      j = matrixOrder.indexOf(to);
    const moved =
      fraction * Math.min(expected[i], contract(cap, cap, j) - expected[j]);
    expected[i] -= moved;
    expected[j] += moved;
  }
  check(
    expected.every((v, i) => Math.abs(v - d.orders[i]) < 1e-8),
    "站间转移动作与订单不匹配",
  );
}

function dispatch(rows, external, cap) {
  check(Array.isArray(rows) && rows.length === 350, "派单不完整");
  const records = new Map();
  rows.forEach((d, j) => {
    check(
      d?.index === 300 + 2 * j &&
        Number.isFinite(d.request) &&
        (external
          ? !Object.hasOwn(d, "bid") &&
            (d.action === null ||
              (Number.isInteger(d.action) && d.action >= 0 && d.action <= 12))
          : !Object.hasOwn(d, "action") &&
            Number.isInteger(d.bid) &&
            d.bid >= 0 &&
            d.bid < 8),
      "派单时刻、转移动作或出价掩码无效",
    );
    for (const a of [d.orders, d.offers])
      check(
        Array.isArray(a) && a.length === 3 && a.every(Number.isFinite),
        "三站上报或分配无效",
      );
    if (external) checkTransfer(d, cap);
    records.set(d.index, d);
  });
  return records;
}

function station(raw, i, issued, external) {
  check(
    Array.isArray(raw?.devices) && raw.devices.length && ratio(raw.soc),
    "站级量测无效",
  );
  check(
    (raw.delivered_mvar == null || Number.isFinite(raw.delivered_mvar)) &&
      (raw.q_used == null || typeof raw.q_used === "boolean"),
    "无功量测或校正标记无效",
  );
  if (external)
    check(
      [0, 1, 2].includes(raw.mode) &&
        Number.isFinite(raw.battery_target_mw) &&
        Number.isFinite(raw.pv_target_mw),
      "站内模式或目标功率无效",
    );
  const ids = new Set();
  let total = 0,
    count = 0;
  for (const d of raw.devices) {
    check(
      typeof d?.id === "string" &&
        d.id.length &&
        !ids.has(d.id) &&
        typeof d.bus === "string" &&
        d.bus.length &&
        ["battery", "pv"].includes(d.kind),
      "设备编号、类型或母线无效",
    );
    ids.add(d.id);
    check(
      Number.isFinite(d.p_mw) &&
        Number.isFinite(d.q_mvar) &&
        Number.isFinite(d.ramp_mw_s) &&
        d.ramp_mw_s >= 0 &&
        typeof d.ramp_limited === "boolean" &&
        (d.kind === "battery" ? ratio(d.soc) : d.soc == null),
      "设备量测无效",
    );
    if (d.kind === "pv") {
      total += d.p_mw;
      count++;
    }
  }
  if (issued)
    check(
      Math.abs(issued.orders[i] - raw.pcc_order_mw) < 1e-8,
      "执行分配与派单不一致",
    );
  return {
    raw,
    devices: raw.devices,
    request: kw(raw.pcc_order_mw),
    delivered: kw(raw.delivered_mw),
    battery: kw(raw.battery_mw),
    pv: count ? kw(total) : null,
    pvDelta: kw(raw.pv_delta_mw),
    soc: raw.soc,
    offer: issued ? kw(issued.offers[i]) : null,
    bid: !external && issued ? (issued.bid >> i) & 1 : null,
  };
}

export async function readMatrix(file) {
  check(
    /\.json(\.gz)?$/i.test(file.name) && file.size <= limit,
    "文件类型或大小无效",
  );
  let stream = file.stream();
  if (/\.gz$/i.test(file.name))
    stream = stream.pipeThrough(new DecompressionStream("gzip"));
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let size = 0,
    text = "";
  for await (const chunk of stream) {
    size += chunk.length;
    check(size <= limit, "解压后超过 64 MiB");
    text += decoder.decode(chunk, { stream: true });
  }
  const data = JSON.parse(text + decoder.decode());
  const meta = metadata(data);
  const external = meta.source === "external-bus8";
  const decisions = dispatch(data.decisions, external, meta.contract_mw);
  check(Array.isArray(data.rows) && data.rows.length === 1000, "执行段不完整");
  let issued = null;
  const frames = data.rows.map((row, i) => {
    // 当前派单从下一执行段开始生效，直到下一条指令到达。
    if (decisions.has(i - 1)) issued = decisions.get(i - 1);
    check(
      row?.index === i &&
        row.issued === (issued?.index ?? null) &&
        Array.isArray(row.sites) &&
        row.sites.length === 3,
      "执行段或派单引用错位",
    );
    const actual = {};
    const sites = stations.map((name) => {
      const j = matrixOrder.indexOf(name),
        raw = row.sites[j];
      const site = station(raw, j, issued, external);
      if (external) {
        // 规则派单可少分配，不用理论可转量反推历史订单。
        const cap = meta.contract_mw;
        site.baseMW = issued ? contract(issued.request, cap, j) : null;
        if (issued) {
          const delta = issued.orders[j] - site.baseMW;
          site.shiftMW = Math.abs(delta) < 1e-12 ? 0 : delta;
        } else site.shiftMW = null;
      }
      const meter = {};
      if (Number.isFinite(raw.p_mw) && Number.isFinite(raw.q_mvar))
        meter.pcc = [kw(raw.p_mw), kw(raw.q_mvar)];
      if (Number.isFinite(raw.loading)) meter.max_loading = raw.loading;
      actual[name] = meter;
      return site;
    });
    return {
      t: i / 10,
      device: i / 10,
      end: (i + 1) / 10,
      receive: (i + 1) / 10,
      issued: issued ? issued.index / 10 : null,
      transfer: external && issued ? transferAction(issued.action) : null,
      systemRequest: issued ? kw(issued.request) : null,
      decision: decisions.get(i) ?? null,
      aggregate: true,
      actual,
      sites,
      hz: null,
      sampleTime: null,
    };
  });
  frames.trace = Array.from({ length: 5001 }, (_, i) => [i / 50, null]);
  frames.meta = meta;
  return frames;
}
