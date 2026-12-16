import { isDeviceProtocol } from "./feeder-protocol.js";
import { parse59 } from "./matrix59.js";
// R5.5–R5.7 的外部输入诊断。文件只有派单与执行，不含闭环频率。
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

function hierarchy(policy, controller) {
  const [name, seed] = policy.split("-");
  const upper = ["original", "reported", "ppo", "cross"].includes(name)
    ? name
    : "contract";
  const lower = ["original", "zero", "simultaneous"].includes(name)
    ? name
    : "happo";
  check(
    controller?.upper === upper &&
      controller.lower === lower &&
      controller.seed === (seed == null ? null : Number(seed)),
    "上下层控制器与策略不一致",
  );
}

function metadata(data) {
  const { policy, step_mw, reserve_mw, ledger, source } = data;
  const external = source === "external-bus8";
  check(source === undefined || external, "不支持的输入来源");
  if (external) check(reserve_mw === 10, "合同总量应为 10 MW");
  const r57 = data.protocol === "r57";
  check(data.protocol === undefined || (external && r57), "不支持的协议");
  const policies = r57
    ? /^(original|zero|(happo|simultaneous|reported|ppo|cross)-[0-9]+)$/
    : external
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
  if (r57) hierarchy(policy, data.controller);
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
    ...(r57 && { protocol: data.protocol, controller: data.controller }),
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

function dispatch(rows, external, cap, r57) {
  check(Array.isArray(rows) && rows.length === 350, "派单不完整");
  const records = new Map();
  rows.forEach((d, j) => {
    check(
      d?.index === 300 + 2 * j &&
        Number.isFinite(d.request) &&
        (r57
          ? !Object.hasOwn(d, "bid") &&
            !Object.hasOwn(d, "action") &&
            (d.z === null ||
              (Array.isArray(d.z) &&
                d.z.length === 2 &&
                d.z.every(Number.isFinite)))
          : external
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
    if (external && !r57) checkTransfer(d, cap);
    records.set(d.index, d);
  });
  return records;
}

function meter(d, name, controller) {
  const agent = ["happo", "simultaneous"].includes(controller.lower)
    ? name + "/" + d.id
    : null;
  check(
    (d.agent_id === agent || d.agent_id === undefined) &&
      (d.active == null || typeof d.active === "boolean") &&
      (!d.active || agent !== null),
    "设备控制者或有功偏好状态不匹配",
  );
  check(
    (d.available_mw == null || Number.isFinite(d.available_mw)) &&
      Number.isFinite(d.target_mw) &&
      (d.base_mw == null || Number.isFinite(d.base_mw)),
    "设备目标或基态无效",
  );
  check(
    [d.terminal_p_mw, d.terminal_q_mvar].every(
      (v) => v == null || Number.isFinite(v),
    ) && ["opendss_initial", "opendss_solve"].includes(d.meter_source),
    "设备端口量测或来源无效",
  );
  const phases = name === "IEEE37" ? ["AB", "BC", "CA"] : ["A", "B", "C"];
  const volts = d.voltage_pu;
  check(
    volts == null ||
      (typeof volts === "object" &&
        !Array.isArray(volts) &&
        Object.entries(volts).every(
          ([phase, v]) =>
            phases.includes(phase) && (v == null || Number.isFinite(v)),
        )),
    "接入点电压无效",
  );
}

function terminalTotal(devices, kind, delta = false) {
  const rows = devices.filter((d) => d.kind === kind);
  if (
    !rows.length ||
    rows.some((d) => d.terminal_p_mw == null || (delta && d.base_mw == null))
  )
    return null;
  return kw(
    rows.reduce(
      (sum, d) => sum + (d.terminal_p_mw - (delta ? d.base_mw : 0)),
      0,
    ),
  );
}

function station(raw, i, issued, external, controller) {
  check(
    Array.isArray(raw?.devices) && raw.devices.length && ratio(raw.soc),
    "站级量测无效",
  );
  check(
    (raw.delivered_mvar == null || Number.isFinite(raw.delivered_mvar)) &&
      (raw.q_used == null || typeof raw.q_used === "boolean"),
    "无功量测或校正标记无效",
  );
  if (controller)
    check(
      [
        raw.battery_target_mw,
        raw.pv_target_mw,
        raw.battery_mw,
        raw.pv_delta_mw,
      ].every((v) => v == null || Number.isFinite(v)),
      "站级目标无效",
    );
  else if (external)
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
    if (controller) meter(d, matrixOrder[i], controller);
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
    battery: controller
      ? terminalTotal(raw.devices, "battery")
      : kw(raw.battery_mw),
    pv: controller
      ? terminalTotal(raw.devices, "pv")
      : count
        ? kw(total)
        : null,
    pvDelta: controller
      ? terminalTotal(raw.devices, "pv", true)
      : kw(raw.pv_delta_mw),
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
  if (isDeviceProtocol(data.protocol)) return parse59(data);
  const meta = metadata(data);
  const external = meta.source === "external-bus8";
  const decisions = dispatch(
    data.decisions,
    external,
    meta.contract_mw,
    meta.protocol === "r57",
  );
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
      const site = station(raw, j, issued, external, meta.controller);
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
      transfer:
        external && meta.protocol !== "r57" && issued
          ? transferAction(issued.action)
          : null,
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
