// R5.9 / R5.10 / R5.11 只归档扰动窗口内的执行与到账。时标和站序由协议规定，
// 不把单次联合偏好当作每次派单，也不从分配总量反推系统请求。
import { feederProfile } from "./feeder-protocol.js";
import { stations } from "./holds.js";

const order = ["IEEE13", "IEEE37", "IEEE34"];
const banks = {
  IEEE13: ["reg1,reg2,reg3", "cap2"],
  IEEE37: ["creg1a,creg1c", null],
  IEEE34: ["creg1a,creg1b,creg1c", "c844"],
};
const start = 299,
  count = 300,
  stride = 5,
  offset = start * stride;
const finite = Number.isFinite;
function check(ok, why) {
  if (!ok) throw Error("R5.9 / R5.10 / R5.11 " + why);
}
function vector(a, n) {
  return Array.isArray(a) && a.length === n && a.every(finite);
}
function kw(value) {
  check(finite(value) && finite(value * 1000), "功率无效");
  return value * 1000;
}
// 两位编码在不同协议中含义不同。核对真实策略来源后才允许配对。
function pqLabel({ arm, seed, upper, lower, step }) {
  if (upper !== "both-" + seed || !Array.isArray(lower) || lower.length !== 2)
    return null;
  const source =
    step === 33 && /^[01]{2}$/.test(arm)
      ? [...arm].map((bit) => (bit === "0" ? "random" : "both"))
      : step === 32.5 && ["parent", "joint", "split"].includes(arm)
        ? Array(2).fill(arm === "parent" ? "both" : arm)
        : null;
  if (!source || source.some((name, i) => lower[i] !== name + "-" + seed))
    return null;
  return arm + " · 有功 " + source[0] + " / 无功 " + source[1];
}

export function inputName(step) {
  return "step" + String(step).replace(".", "_") + ".csv";
}

export function swapLabel(data) {
  const { arm, seed, upper, lower } = data;
  if (
    typeof arm !== "string" ||
    !Number.isSafeInteger(seed) ||
    seed < 0 ||
    ![1, 4].includes(data.case)
  )
    return null;
  if (feederProfile(data).matchedOrders) return pqLabel(data);
  if (!/^[01]{2}$/.test(arm) || ![32, 33, 34].includes(data.step)) return null;
  const origin = (bit) => (bit === "0" ? "random-" : "both-") + seed;
  if (upper !== origin(arm[0]) || lower !== origin(arm[1])) return null;
  const mode = (bit) => (bit === "0" ? "基线" : "改革");
  return arm + " · 主网" + mode(arm[0]) + " / 设备" + mode(arm[1]);
}
function identity(data) {
  if (feederProfile(data).frozenSwap) {
    const label = swapLabel(data);
    check(
      label && vector(data.metrics?.returns, 3),
      "分层策略、工况或站点回报无效",
    );
    return {
      arm: data.arm,
      seed: data.seed,
      upper: data.upper,
      lower: data.lower,
      policyLabel: label + " · 种子 " + data.seed,
      scenario: "p" + data.step + "-c" + data.case,
      step_mw: data.step,
      case: data.case,
      metrics: data.metrics,
      returns: data.metrics.returns,
    };
  }
  check(data.protocol === "r59", "无效协议");
  const parts =
    typeof data.scenario === "string" &&
    /^p(30|32|34|35)-c(1|4)$/.exec(data.scenario);
  check(parts && ["base", ...order].includes(data.plan), "工况或扩容方案无效");
  check(
    typeof data.label === "string" &&
      /^(random|physics|pair|both)-\d+$/.test(data.label),
    "策略标签无效",
  );
  for (const digest of [data.policy, data.demand])
    check(
      typeof digest === "string" && /^[0-9a-f]{64}$/.test(digest),
      "策略或输入指纹无效",
    );
  check(vector(data.returns, 3), "站点回报无效");
  return {
    arm: data.label,
    plan: data.plan,
    step_mw: Number(parts[1]),
    case: Number(parts[2]),
    scenario: data.scenario,
    policy: data.policy,
    demand: data.demand,
    returns: data.returns,
  };
}
function metadata(data) {
  check(data?.source === "external-bus8", "轨迹来源无效");
  const fields = identity(data);
  check(
    Array.isArray(data.action) &&
      data.action.length === 22 &&
      data.action.every((v) => vector(v, 2)),
    "联合偏好无效",
  );
  for (const i of [5, 13, 20])
    check(
      [-1, 0, 1].includes(data.action[i][0]) && data.action[i][1] === 0,
      "分接头偏好无效",
    );
  for (const i of [6, 21])
    check(
      [0, 1].includes(data.action[i][0]) && data.action[i][1] === 0,
      "电容偏好无效",
    );
  return {
    ...fields,
    protocol: data.protocol,
    matrix: true,
    source: data.source,
    action: data.action,
    start_s: start / 10,
    duration_s: (start + count) / 10,
    hold_s: 0.1,
    dispatch_s: 0.2,
    measurement_s: 0.02,
    nominal_hz: 50,
    uplink_s: 0.04,
    gain_mw_per_hz: 80,
    deadband_hz: 0.05,
    contract_mw: 10,
    event: { bus: 6, start_s: 30, stop_s: 60 },
  };
}
function station(row, name, index, action, j) {
  check(row?.site === name && row.index === index, "站点或执行时刻错位");
  check(
    row.order_mw === row.pcc_order_mw &&
      row.order_mw >= 0 &&
      (index >= 301 || row.order_mw === 0),
    "站点订单无效",
  );
  check(
    finite(row.soc) &&
      row.soc >= 0 &&
      row.soc <= 1 &&
      finite(row.delivered_mvar) &&
      finite(row.loading) &&
      finite(row.loss_mw),
    "站级读数无效",
  );
  check(
    row.tap_request === (index === 456 ? action[[5, 13, 20][j]][0] : 0) &&
      row.cap_request ===
        (index === 506 && j !== 1 ? action[j === 0 ? 6 : 21][0] : 0),
    "机械指令与延迟不符",
  );
  check(
    row.tap_name === banks[name][0] &&
      row.cap_name === banks[name][1] &&
      (row.cap_name !== null ||
        (row.cap_state === null && row.cap_ops === 0)) &&
      [row.raw_violation, row.vmin, row.vmax, row.upper_mw, row.lower_mw].every(
        (x) => x == null || finite(x),
      ) &&
      Array.isArray(row.tap_state) &&
      row.tap_state.length === row.tap_name.split(",").length &&
      row.tap_state.every(Number.isInteger) &&
      [null, 0, 1].includes(row.cap_state) &&
      typeof row.rejected === "boolean" &&
      [0, 1].includes(row.tap_ops) &&
      [0, 1].includes(row.cap_ops),
    "机械状态无效",
  );
  const devices = row.devices;
  check(
    Array.isArray(devices) && devices.length === [4, 6, 6][j],
    "设备数量无效",
  );
  const phases = name === "IEEE37" ? ["AB", "BC", "CA"] : ["A", "B", "C"];
  const ids = new Set();
  let battery = 0,
    pv = 0,
    delta = 0;
  devices.forEach((d, i) => {
    const storage = i < devices.length - 2;
    check(
      typeof d?.id === "string" &&
        d.id &&
        !ids.has(d.id) &&
        typeof d.bus === "string" &&
        d.bus &&
        d.kind === (storage ? "battery" : "pv"),
      "设备标识或顺序无效",
    );
    ids.add(d.id);
    check(
      d.meter_source === "opendss_solve" &&
        [
          d.terminal_p_mw,
          d.terminal_q_mvar,
          d.p_mw,
          d.q_mvar,
          d.base_mw,
          d.target_mw,
          d.target_mvar,
          d.rated_mw,
          d.ramp_mw_s,
          d.available_mw,
          d.cap_mw,
          d.next_upper_mw,
          d.next_lower_mw,
        ].every(finite) &&
        d.next_lower_mw <= d.next_upper_mw + 1e-9 &&
        typeof d.ramp_limited === "boolean",
      "设备目标、边界或读回缺测",
    );
    check(
      phases.every((k) => finite(d.voltage_pu?.[k])) &&
        Object.keys(d.voltage_pu).length === 3,
      "接入点电压相别或数值无效",
    );
    check(
      storage ? finite(d.soc) && d.soc >= 0 && d.soc <= 1 : d.soc === null,
      "设备电量无效",
    );
    if (storage) battery += d.terminal_p_mw;
    else {
      pv += d.terminal_p_mw;
      delta += d.terminal_p_mw - d.base_mw;
    }
  });
  return {
    raw: row,
    devices,
    request: kw(row.pcc_order_mw),
    delivered: kw(row.delivered_mw),
    offer: kw(row.offer_mw),
    soc: row.soc,
    battery: kw(battery),
    pv: kw(pv),
    pvDelta: kw(delta),
  };
}

export function parse59(data) {
  const meta = metadata(data);
  check(
    Array.isArray(data.sites) &&
      data.sites.length === order.length &&
      data.sites.every((rows) => Array.isArray(rows) && rows.length === count),
    "站点执行段不完整",
  );
  const preferenceTime = feederProfile(meta).preferenceTime;
  const frames = Array.from({ length: count }, (_, k) => {
    const i = start + k,
      t = i / 10,
      receive = (i + 1) / 10;
    const actual = {};
    const sites = stations.map((name) => {
      const j = order.indexOf(name);
      const site = station(data.sites[j][k], name, i, data.action, j);
      // 槽 0 属于上层。各站的光储动作后紧跟机械动作，不能跨站连续编号。
      site.devices = site.devices.map((unit, h) => {
        const first = data.sites[j][0].devices[h];
        check(
          first.id === unit.id && first.bus === unit.bus,
          "设备动作槽位变化",
        );
        const pair =
          t >= preferenceTime ? meta.action[[1, 7, 14][j] + h] : null;
        return {
          ...unit,
          preference_p: pair?.[0] ?? null,
          preference_q: pair?.[1] ?? null,
        };
      });
      const r = site.raw;
      actual[name] = {
        pcc: [kw(r.p_mw), kw(r.q_mvar)],
        max_loading: r.loading,
      };
      return site;
    });
    // 30.0 派单对应 30.1 与 30.2 两个执行段。此处仅重建确定的时戳。
    const issued = i < 301 ? null : (Math.floor((i - 1) / 2) * 2) / 10;
    return {
      t,
      device: t,
      receive,
      end: receive,
      issued,
      decision: null,
      systemRequest: null,
      aggregate: true,
      sites,
      actual,
      hz: null,
      sampleTime: null,
    };
  });
  frames.meta = meta;
  frames.trace = Array.from({ length: count * stride + 1 }, (_, i) => [
    (offset + i) / 50,
    null,
  ]);
  return frames;
}

export async function readInput59(file, frames) {
  const meta = frames.meta;
  check(
    file.name === inputName(meta.step_mw) && file.size <= 1024 * 1024,
    "请选择对应的 " + inputName(meta.step_mw),
  );
  const bytes = await file.arrayBuffer();
  // 冻结策略原件不含输入指纹。目录可通过 design.json 校验，单独加载仍核对时钟和订单。
  if (!feederProfile(meta).frozenSwap) {
    check(globalThis.crypto?.subtle, "请通过 localhost 或 HTTPS 校验输入");
    const hash = Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
      (v) => v.toString(16).padStart(2, "0"),
    ).join("");
    check(hash === meta.demand, "无支援输入 SHA-256 与回放不一致");
  }
  const lines = new TextDecoder().decode(bytes).trim().split(/\r?\n/);
  check(lines.length === 5001, "原始输入须含 5001 个频率点");
  const trace = lines.map((line, i) => {
    const parts = line.split(",");
    const [t, hz] = parts.map(Number);
    check(
      parts.length === 2 &&
        parts.every((s) => s.trim()) &&
        Math.abs(t - i / 50) < 1e-7 &&
        finite(hz) &&
        hz > 0,
      "频率时间轴或测值无效",
    );
    return [i / 50, hz];
  });
  for (const f of frames) {
    if (f.issued === null) continue;
    const hz =
      trace[Math.round((f.issued - meta.uplink_s) / meta.measurement_s)][1];
    const expected = Math.min(
      meta.contract_mw,
      Math.max(0, meta.nominal_hz - hz - meta.deadband_hz) *
        meta.gain_mw_per_hz,
    );
    const total = f.sites.reduce((v, s) => v + s.request / 1000, 0);
    check(Math.abs(total - expected) < 1e-7, "频率输入与延迟订单不一致");
  }
  return trace.slice(offset, offset + count * stride + 1);
}
