import { feederProfile, preferenceAt } from "./feeder-protocol.js";
import { stations, controllers } from "./holds.js";
import {
  policyName,
  modeName,
  transferLabel,
  deviceTeam,
} from "./matrix-input.js";
import { preferenceLabel } from "./unit-series.js";

const finite = Number.isFinite;
const dict = (v) => v != null && typeof v === "object" && !Array.isArray(v);
const check = (condition, message) => {
  if (!condition) throw Error(message);
};
const text = (v) => typeof v === "string" && v.trim().length > 0;
const metrics = {
  observation: "观测",
  action: "动作",
  mask: "动作掩码",
  probabilities: "动作概率",
  constraints: "约束",
  reward: "即时奖励",
  return: "回报",
  value: "V",
  q: "Q",
  advantage: "优势",
  credit: "信用",
};
const vector = (v) =>
  Array.isArray(v) && v.length > 0 && v.every((x) => x === null || finite(x));
const field = (v) =>
  finite(v) ||
  typeof v === "string" ||
  typeof v === "boolean" ||
  vector(v) ||
  v === null;

// 外部决策与物理轨迹分别索引。仅允许精确对齐执行帧，不插值、不延用上一条。
export function parseDecisions(raw, frames, digest) {
  check(
    raw?.schema === "powerzoo.decisions.v1" &&
      text(raw.run_id) &&
      Array.isArray(raw.records) &&
      raw.records.length,
    "需要 powerzoo.decisions.v1、run_id 和非空 records",
  );
  const bound = Object.hasOwn(raw, "trace_sha256");
  if (bound) {
    check(
      typeof raw.trace_sha256 === "string" &&
        /^[a-f0-9]{64}$/i.test(raw.trace_sha256),
      "轨迹指纹格式错误",
    );
    check(digest, "请先加载对应的本地轨迹文件");
    check(
      raw.trace_sha256.toLowerCase() === digest.toLowerCase(),
      "决策记录与当前轨迹的 SHA-256 不一致",
    );
  }
  const index = new Map(frames.map((f, i) => [f.t, i]));
  const agents = new Map();
  for (const row of raw.records) {
    check(
      text(row?.agent_id) && finite(row.t_s) && index.has(row.t_s),
      "控制者或执行帧时间无效",
    );
    const i = index.get(row.t_s);
    if (!agents.has(row.agent_id)) agents.set(row.agent_id, new Map());
    const records = agents.get(row.agent_id);
    check(!records.has(i), "同一控制者同一执行帧有重复记录");
    check(row.role == null || text(row.role), "控制角色无效");
    for (const k of ["observation", "action", "constraints"]) {
      const value = row[k];
      if (value != null)
        check(
          field(value) || (dict(value) && Object.values(value).every(field)),
          k + " 需要标量、向量或字段表",
        );
    }
    for (const k of ["reward", "return", "value", "advantage", "credit", "q"]) {
      if (row[k] != null)
        check(finite(row[k]) || (k === "q" && vector(row[k])), k + " 数值无效");
    }
    const { mask, probabilities: p } = row;
    if (mask != null)
      check(
        Array.isArray(mask) &&
          mask.length &&
          mask.every((x) => typeof x === "boolean" || x === 0 || x === 1),
        "动作掩码无效",
      );
    if (p != null)
      check(
        Array.isArray(p) &&
          p.every((x) => finite(x) && x >= 0 && x <= 1) &&
          Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-6 &&
          (!mask || p.length === mask.length),
        "动作概率或维度无效",
      );
    records.set(i, row);
  }
  return { run: raw.run_id, agents, bound };
}

const show = (v) =>
  v == null ? "缺测" : typeof v === "object" ? JSON.stringify(v) : String(v);
const mw = (kw) => (finite(kw) ? (kw / 1000).toFixed(4) + " MW" : "缺测");
function measure(v, unit) {
  if (!finite(v)) return "缺测";
  const value =
    v !== 0 && Math.abs(v) < 1e-5 ? v.toExponential(3) : v.toFixed(5);
  return value + " " + unit;
}
const flag = (v) => (typeof v === "boolean" ? (v ? "是" : "否") : "缺测");
const stamp = (v) => (finite(v) ? +v.toFixed(6) + " s" : "未记录");
const scope = (sites, key) =>
  sites.every((s) => finite(s[key]))
    ? sites.reduce((sum, s) => sum + s[key], 0)
    : null;

// 站级偏差只由生效订单和并网点实交确定，单位从 kW 转为 MW。
export function siteDeviation(site) {
  if (!finite(site.request) || !finite(site.delivered))
    return { shortfall: null, surplus: null };
  const gap = (site.request - site.delivered) / 1000;
  return { shortfall: Math.max(0, gap), surplus: Math.max(0, -gap) };
}

// 上层仅展示当前执行所依据的订单，绝不把同时刻新派单混入。
export function decisionSnapshot(frames, index, selected, unitId) {
  const f = frames[index],
    meta = frames.meta;
  const i = selected === "grid" ? -1 : Number(selected);
  const site = f.sites[i],
    sites = site ? [site] : f.sites;
  // 旧版只记录站级响应，不把写入时间用作设备独立执行时刻。
  if (!meta?.matrix) {
    const power = (kw) => (meta ? mw(kw) : measure(kw, "kW"));
    const control =
      meta?.arm === "none"
        ? "无支援"
        : meta?.arm === "droop"
          ? "本地下垂"
          : "调度指令";
    return {
      title: site ? stations[i] : "三站合计",
      policy: meta
        ? controllers.get(meta.arm)
        : f.synthetic
          ? "合成演示 · 未求解"
          : "逐秒回放",
      cards: [
        [
          control,
          stamp(f.issued),
          [
            ["系统请求", power(f.systemRequest)],
            ["站级请求", power(scope(sites, "request"))],
          ],
        ],
        [
          "站级执行",
          stamp(f.device),
          [
            ["储能实发", power(scope(sites, "battery"))],
            ["光伏实发（含基态）", power(scope(sites, "pv"))],
          ],
        ],
        [
          "并网点写入",
          stamp(f.t),
          [
            ["PCC 实交", power(scope(sites, "delivered"))],
            ["频率采样时刻", stamp(f.sampleTime)],
          ],
        ],
      ],
    };
  }
  const unit = site?.devices?.find((u) => u.id === unitId);
  if (feederProfile(meta).windowed) {
    const sum = (key) =>
      sites.every((s) => finite(s.raw[key]))
        ? sites.reduce((sum, s) => sum + s.raw[key], 0)
        : null;
    const execution = unit
      ? [
          ["聚合单元", unit.id],
          ["有功增量指令", measure(unit.target_mw, "MW")],
          ["无功指令", measure(unit.target_mvar, "Mvar")],
          [
            "执行设定 P / Q",
            measure(unit.p_mw, "MW") + " / " + measure(unit.q_mvar, "Mvar"),
          ],
          [
            "端口读回 P / Q",
            measure(unit.terminal_p_mw, "MW") +
              " / " +
              measure(unit.terminal_q_mvar, "Mvar"),
          ],
        ]
      : [
          ["1 秒可持续目标上限", measure(sum("offer_mw"), "MW")],
          ["下拍增量下界", measure(sum("lower_mw"), "MW")],
          ["下拍增量上界", measure(sum("upper_mw"), "MW")],
        ];
    execution.push(["设备偏好", preferenceAt(meta, f.device)]);
    if (unit)
      execution.push(
        ["有功分配偏好", show(unit.preference_p)],
        ["无功偏好", show(unit.preference_q)],
      );
    const deviation = site && siteDeviation(site);
    return {
      title: site ? stations[i] : "三站合计",
      policy: meta.policyLabel ?? meta.arm + " · " + meta.plan,
      cards: [
        [
          "上层派单（协议时刻）",
          stamp(f.issued),
          [
            ["生效订单", mw(scope(sites, "request"))],
            [
              "上层偏好",
              f.issued == null ? "未派单" : preferenceAt(meta, f.issued),
            ],
          ],
        ],
        ["设备执行", stamp(f.device), execution],
        [
          "PCC 到账",
          stamp(f.receive),
          [
            ["PCC 实交", mw(scope(sites, "delivered"))],
            ["站内网损", measure(sum("loss_mw"), "MW")],
            ...(site
              ? [
                  ["本站欠交", measure(deviation.shortfall, "MW")],
                  ["本站超交", measure(deviation.surplus, "MW")],
                ]
              : []),
          ],
        ],
      ],
    };
  }
  const issued = finite(f.issued)
    ? frames[Math.round(f.issued / meta.hold_s)]?.decision
    : null;
  const role = feederProfile(meta).agentPreference
    ? meta.controller.lower
    : feederProfile(meta).external
      ? "站级分配"
      : "固定执行器";
  const upper = [
    ["系统请求", mw(f.systemRequest)],
    ["上报", mw(scope(sites, "offer"))],
    ["生效分配", mw(scope(sites, "request"))],
  ];
  if (feederProfile(meta).agentPreference)
    upper.push(["分配潜变量 z", issued?.z == null ? "无" : show(issued.z)]);
  else if (feederProfile(meta).external)
    upper.push(["订单转移", transferLabel(f)]);
  else upper.push(["出价掩码", show(issued?.bid)]);
  const lower = [];
  if (site?.raw.mode != null) lower.push(["本拍模式", modeName(site.raw.mode)]);
  if (unit) {
    const terminal = feederProfile(meta).terminal;
    lower.push(
      ["设备", stations[i] + " / " + unit.id],
      ["控制者", terminal ? preferenceLabel(unit) : role],
    );
    if (terminal)
      lower.push(
        [
          "动作潜变量",
          unit.agent_id === null
            ? "规则执行"
            : unit.active === false
              ? "本拍无偏好选择"
              : show(unit.latent),
        ],
        ["增量指令", measure(unit.target_mw, "MW")],
      );
    lower.push(
      ["执行设定 P", measure(unit.p_mw, "MW")],
      ["执行设定 Q", measure(unit.q_mvar, "Mvar")],
      ["爬坡上限", measure(unit.ramp_mw_s, "MW/s")],
      ["指令超爬坡上限", flag(unit.ramp_limited)],
    );
  } else {
    const devices = sites.flatMap((s) => s.devices);
    const limited = devices.filter((d) => d.ramp_limited).length;
    lower.push(
      ["设备单元", String(devices.length)],
      ["指令超爬坡上限", limited + " / " + devices.length],
    );
    if (feederProfile(meta).agentPreference) {
      lower.push(["有功分配偏好", deviceTeam({ devices })]);
    }
  }
  const delivery = [];
  // 端口读回对应当前执行，不能解释为稍后到账的 PCC 交付。
  if (unit && feederProfile(meta).terminal)
    lower.push(
      ["设备端口 P", measure(unit.terminal_p_mw, "MW")],
      ["设备端口 Q", measure(unit.terminal_q_mvar, "Mvar")],
    );
  if (unit?.kind === "battery")
    lower.push([
      "执行后 SOC",
      finite(unit.soc) ? measure(unit.soc * 100, "%") : "缺测",
    ]);
  if (unit?.kind === "pv")
    lower.push(["光伏可用出力", measure(unit.available_mw, "MW")]);
  delivery.push([
    site ? "本站 PCC 实交" : "三站 PCC 实交",
    mw(scope(sites, "delivered")),
  ]);
  if (site)
    delivery.push(
      ["并网点增量 Q", measure(site.raw.delivered_mvar, "Mvar")],
      ["网络裁剪", flag(site.raw.clipped_by_network)],
      ["无功校正", flag(site.raw.q_used)],
    );
  return {
    title: site ? stations[i] : "三站合计",
    cards: [
      ["上层派单", stamp(f.issued), upper],
      ["设备执行", stamp(f.device), lower],
      ["PCC 到账", stamp(f.receive), delivery],
    ],
    policy: policyName(meta.arm, meta.source, meta) + " · " + role,
  };
}

function add(root, tag, value, cls) {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  if (cls) el.className = cls;
  root.append(el);
  return el;
}
function button(root, label, click) {
  const b = add(root, "button", label);
  b.type = "button";
  b.onclick = click;
  return b;
}
function entries(root, rows) {
  const dl = add(root, "dl");
  for (const [title, value] of rows) {
    add(dl, "dt", title);
    add(dl, "dd", value);
  }
}

const recordsByTrace = new WeakMap();
export const agentRecord = (frames, index, id) =>
  recordsByTrace.get(frames)?.parsed.agents.get(id)?.get(index);
export const decisionFile = (frames) => recordsByTrace.get(frames)?.file;
export async function bindDecisionFile(
  file,
  frames,
  traceDigest,
  current = () => true,
) {
  check(file.size <= 16 * 1024 * 1024, "文件超过 16 MiB");
  const raw = JSON.parse(await file.text());
  if (!current()) return null;
  const digest =
    raw && Object.hasOwn(raw, "trace_sha256")
      ? await traceDigest?.(frames)
      : null;
  if (!current()) return null;
  const parsed = parseDecisions(raw, frames, digest);
  recordsByTrace.set(frames, { file, parsed });
  return parsed;
}
// 其他回放器可替换决策快照、派单索引和控制者映射，无须改动面板。
export function createDecisionView(
  root,
  seek,
  {
    snapshot = decisionSnapshot,
    traceDigest = null,
    supports = (frames) => !!frames[0]?.sites?.length,
    issuesFor = (data) =>
      data.flatMap((f, j) =>
        finite(f.issued) && f.issued !== data[j - 1]?.issued ? [j] : [],
      ),
    controllerAt = (f, key, id) =>
      f?.sites?.[key]?.devices?.find((d) => d.id === id)?.agent_id,
  } = {},
) {
  root.classList.add("dv-panel");
  const header = add(root, "div", null, "dv-head");
  add(header, "h2", "智能体决策追踪");
  const info = add(header, "b");
  const prior = button(header, "上一单生效", () => jump(-1));
  const next = button(header, "下一单生效", () => jump(1));
  const input = add(header, "input");
  input.type = "file";
  input.accept = ".json";
  input.hidden = true;
  button(header, "导入决策记录", () => input.click());
  const clear = button(header, "清除记录", () => {
    revision++;
    recordsByTrace.delete(frames);
    external = null;
    agent.replaceChildren();
    message.textContent = "";
    showRecords();
  });
  const message = add(root, "p", null, "dv-error");
  message.setAttribute("role", "alert");
  const cards = add(root, "div", null, "dv-cards");
  const note = add(root, "p");
  const extra = add(root, "div");
  const toolbar = add(extra, "div", null, "dv-head");
  const agent = add(toolbar, "select");
  agent.setAttribute("aria-label", "外部记录控制者");
  const provenance = add(toolbar, "b");
  const back = button(toolbar, "上一记录", () => jump(-1, true));
  const forward = button(toolbar, "下一记录", () => jump(1, true));
  const values = add(extra, "div", null, "dv-extra");
  let frames,
    index,
    selected,
    unitId,
    external,
    revision = 0,
    issues = [],
    recordIndices = [];
  function jump(direction, records = false) {
    const list = records ? recordIndices : issues;
    const target =
      direction === 1
        ? list.find((i) => i > index)
        : list.findLast((i) => i < index);
    if (target != null) seek(target);
  }
  function showRecords() {
    clear.hidden = !external;
    extra.hidden = !external;
    values.replaceChildren();
    if (!external) return;
    const linked = controllerAt(frames[index], selected, unitId);
    if (unitId && linked !== agent.value) {
      provenance.textContent =
        "当前设备没有匹配的外部记录，已隐藏其他控制者的值";
      back.disabled = forward.disabled = true;
      return;
    }
    const records = external.agents.get(agent.value);
    const row = records.get(index);
    back.disabled = index <= recordIndices[0];
    forward.disabled = index >= recordIndices.at(-1);
    provenance.textContent =
      "外部记录 · " +
      external.run +
      " · " +
      stamp(frames[index].t) +
      (external.bound
        ? " · 轨迹指纹一致，来源未核验"
        : " · 未绑定轨迹指纹，来源未核验");
    if (!row) {
      add(values, "p", "所选控制者在本帧没有记录");
      return;
    }
    entries(values, [
      ["角色", show(row.role)],
      ...Object.entries(metrics).map(([k, label]) => [label, show(row[k])]),
    ]);
    add(
      values,
      "p",
      "奖励、优势和信用沿用文件定义；策略相关性不能单独证明因果贡献。",
    );
    if (row.probabilities?.length) {
      const strip = add(values, "div", null, "dv-distribution");
      row.probabilities.forEach((v, i) => {
        const line = add(strip, "div");
        const available = row.mask == null ? null : Boolean(row.mask[i]);
        add(
          line,
          "span",
          "动作 " +
            i +
            (available === false ? " · 屏蔽" : available ? " · 可选" : ""),
        );
        const meter = add(line, "meter");
        meter.min = 0;
        meter.max = 1;
        meter.value = v;
        add(line, "b", (v * 100).toFixed(2) + "%");
      });
    }
  }
  function chooseAgent() {
    recordIndices = [...external.agents.get(agent.value).keys()].sort(
      (a, b) => a - b,
    );
    showRecords();
  }
  function populate(parsed) {
    external = parsed;
    agent.replaceChildren();
    for (const id of parsed.agents.keys()) agent.add(new Option(id, id));
    const id = controllerAt(frames[index], selected, unitId);
    if (parsed.agents.has(id)) agent.value = id;
    chooseAgent();
  }
  agent.onchange = chooseAgent;
  input.onchange = async () => {
    const file = input.files[0];
    input.value = "";
    if (!file) return;
    const token = ++revision;
    try {
      const parsed = await bindDecisionFile(
        file,
        frames,
        traceDigest,
        () => token === revision,
      );
      if (!parsed || token !== revision) return;
      populate(parsed);
      message.textContent = "";
    } catch (err) {
      if (token === revision)
        message.textContent = "决策导入失败，保留原记录。" + err.message;
    }
  };
  return (data, i, key, id) => {
    if (data === frames && i === index && key === selected && id === unitId)
      return;
    const selectionChanged =
      key !== selected ||
      id !== unitId ||
      controllerAt(data[i], key, id) !==
        controllerAt(frames?.[index], selected, unitId);
    const changed = data !== frames;
    if (changed) {
      frames = data;
      external = null;
      revision++;
      message.textContent = "";
      agent.replaceChildren();
      issues = supports(data) ? issuesFor(data) : [];
      prior.hidden = next.hidden = !issues.length;
    }
    index = i;
    selected = key;
    unitId = id;
    prior.disabled = index <= issues[0];
    next.disabled = index >= issues.at(-1);
    cards.replaceChildren();
    cards.hidden = !supports(data);
    if (!cards.hidden) {
      const current = snapshot(data, i, key, id);
      info.textContent = current.title + " · " + current.policy;
      for (const [title, clock, rows] of current.cards) {
        const card = add(cards, "div");
        const head = add(card, "div", null, "dv-head");
        add(head, "b", title);
        add(head, "time", clock);
        entries(card, rows);
      }
      note.textContent = !frames.meta?.matrix
        ? "仅展示已有站级记录。缺少的派单、设备时间和奖励不推算。"
        : "按生效订单追踪。上报仅为可见状态，完整观测、动作概率、奖励与信用以额外记录为准。";
    } else {
      info.textContent = "当前轨迹未提供分层决策";
      note.textContent =
        "可导入同一实验的 powerzoo.decisions.v1 文件，按执行帧时间查看原始决策。";
    }
    if (changed && recordsByTrace.has(frames)) {
      populate(recordsByTrace.get(frames).parsed);
      return;
    }
    const linked = controllerAt(frames[i], key, id);
    if (selectionChanged && external?.agents.has(linked)) {
      agent.value = linked;
      chooseAgent();
    } else showRecords();
  };
}
