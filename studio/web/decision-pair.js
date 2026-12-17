import { feederProfile, hasTerminal, preferenceAt } from "./feeder-protocol.js";
import { createPairedPlot } from "./paired-plot.js";
import {
  csvCell,
  downloadPair,
  incompatibility,
  weight,
} from "./experiment-diff.js";
import { siteDeviation } from "./decision-view.js";
import { stations } from "./holds.js";
import { modeName } from "./matrix-input.js";
import { preferenceLabel } from "./unit-series.js";

const finite = Number.isFinite;
const mw = (kw) => (finite(kw) ? kw / 1000 : null);
const stamp = (t) => (finite(t) ? +t.toFixed(5) + " s" : "未记录");
const fmt = (v) =>
  !finite(v)
    ? "缺测"
    : v !== 0 && Math.abs(v) < 0.000001
      ? v.toExponential(2)
      : Number(v.toFixed(6)).toFixed(6);

function extract(frames, index, n, id) {
  const f = frames[index],
    site = f?.sites?.[n],
    u = site?.devices?.find((d) => d.id === id);
  if (!u) return null;
  const meta = frames.meta;
  let preference = "缺测";
  if (feederProfile(meta).agentPreference) preference = preferenceLabel(u);
  else if (feederProfile(meta).windowed)
    preference = preferenceAt(meta, f.device, "偏好选择前");
  else if (site.raw?.mode != null)
    preference = "站级 · " + modeName(site.raw.mode);
  else if (site.bid != null) preference = "站级出价位 " + site.bid;
  const metered = hasTerminal(meta?.protocol);
  return {
    bus: u.bus,
    kind: u.kind,
    t: f.t,
    clock: [f.issued, f.device, f.receive].map(stamp).join(" → "),
    preference,
    order: mw(site.request),
    target: u.target_mw,
    targetQ: u.target_mvar,
    setP: u.p_mw,
    setQ: u.q_mvar,
    portP: metered ? u.terminal_p_mw : null,
    portQ: metered ? u.terminal_q_mvar : null,
    pcc: mw(site.delivered),
    prefP: u.preference_p,
    prefQ: u.preference_q,
    loss: site.raw?.loss_mw,
    ...siteDeviation(site),
  };
}

const metrics = [
  ["order", "本站生效订单", "MW", "site_order_mw"],
  ["target", "设备增量指令", "MW", "unit_target_mw"],
  ["targetQ", "设备无功指令", "Mvar", "unit_target_mvar"],
  ["setP", "设备设定 P", "MW", "unit_set_p_mw"],
  ["setQ", "设备设定 Q", "Mvar", "unit_set_q_mvar"],
  ["portP", "设备端口 P", "MW", "unit_port_p_mw"],
  ["portQ", "设备端口 Q", "Mvar", "unit_port_q_mvar"],
  ["pcc", "本站 PCC 实交", "MW", "site_pcc_delta_mw"],
];

const windowMetrics = [
  ["prefP", "有功分配偏好", "", "unit_preference_p"],
  ["prefQ", "无功偏好", "", "unit_preference_q"],
  ["loss", "本站网损", "MW", "site_loss_mw"],
  ["shortfall", "本站欠交", "MW", "site_shortfall_mw"],
  ["surplus", "本站超交", "MW", "site_surplus_mw"],
];
const allMetrics = [...metrics, ...windowMetrics];
const fieldsFor = (frames) =>
  feederProfile(frames.meta).windowed ? allMetrics : metrics;

export function decisionPair(a, b, index, selected, unitId) {
  if (!a || !b || !unitId || !stations[selected]) return null;
  const left = extract(a.frames, index, selected, unitId),
    right = extract(b.frames, index, selected, unitId);
  if (
    !left ||
    !right ||
    !finite(left.t) ||
    !finite(right.t) ||
    Math.abs(left.t - right.t) > 1e-8 ||
    left.kind !== right.kind ||
    left.bus !== right.bus
  )
    return null;
  return {
    title: stations[selected] + " / " + unitId + " · 母线 " + left.bus,
    left,
    right,
    rows: fieldsFor(a.frames).map(([key, label, unit]) => {
      const x = left[key],
        y = right[key];
      return {
        key,
        label,
        unit,
        x,
        y,
        delta: finite(x) && finite(y) ? y - x : null,
      };
    }),
  };
}

export function devicePairCSV(a, b, selected, unitId) {
  const reason = incompatibility(a.frames, b.frames);
  if (reason) throw Error(reason);
  const fields = fieldsFor(a.frames);
  const rows = [
    [
      "reference",
      "comparison",
      "station",
      "device",
      "bus",
      "kind",
      "reference_issued_s",
      "comparison_issued_s",
      "execution_s",
      "receive_s",
      "window_weight_s",
      "reference_control",
      "comparison_control",
      ...fields.flatMap(([, , , name]) => [
        "reference_" + name,
        "comparison_" + name,
        "difference_" + name,
      ]),
    ].join(","),
  ];
  for (const [i, frame] of a.frames.entries()) {
    const pair = decisionPair(a, b, i, selected, unitId);
    const site = frame.sites[selected],
      unit = site?.devices?.find((d) => d.id === unitId);
    const other = b.frames[i];
    const cells = pair
      ? pair.rows.flatMap((r) => [r.x, r.y, r.delta])
      : Array(fields.length * 3).fill(null);
    rows.push(
      [
        a.label,
        b.label,
        stations[selected],
        unitId,
        unit?.bus,
        unit?.kind,
        frame.issued,
        other.issued,
        frame.device ?? frame.t,
        frame.receive,
        weight(frame, a.frames.meta),
        pair?.left.preference,
        pair?.right.preference,
        ...cells,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return "\uFEFF" + rows.join("\r\n");
}

export function devicePlotData(frames, focused) {
  const prefix = hasTerminal(frames.meta?.protocol) ? "端口" : "设定";
  const names = { P: prefix + "有功 P", Q: prefix + "无功 Q" };
  const weights = frames.map((f) => weight(f, frames.meta));
  return {
    times: frames.map((f) => f.device ?? f.t),
    first: weights.findIndex((w) => w > 0),
    last: weights.findLastIndex((w) => w > 0),
    rows: focused.map((r) => ({
      ...r,
      key: r.target.metric,
      name: names[r.target.metric] ?? r.target.metric,
    })),
  };
}

export function createDecisionPair(root, seek) {
  root.classList.add("decision-pair");
  root.hidden = true;
  root.innerHTML = `<div class="dp-heading"><h3>同设备决策对照</h3><button type="button">导出设备逐帧对照 CSV</button></div><p role="alert"></p><div class="dp-runs"></div><div class="dp-chart"></div><div class="dp-table"><table><thead><tr><th>执行链</th><th>基准</th><th>对照</th><th>对照 − 基准</th></tr></thead><tbody></tbody></table></div><p>时刻依次为派单、执行、PCC 到账。光伏 P 含基态。本站实交相对并网点基线计算，差值不能单独归因于本设备。</p>`;
  const title = root.querySelector("h3"),
    runs = root.querySelector(".dp-runs"),
    body = root.querySelector("tbody");
  const cards = [0, 1].map(() => {
    const card = document.createElement("div");
    card.innerHTML = "<b></b><div></div><small></small>";
    runs.append(card);
    return card.children;
  });
  const cells = allMetrics.map(([, label, unit]) => {
    const row = body.insertRow();
    row.insertCell().textContent = unit ? label + " · " + unit : label;
    return [row.insertCell(), row.insertCell(), row.insertCell()];
  });
  const chart = createPairedPlot(root.querySelector(".dp-chart"), seek, fmt);
  let cached;
  const message = root.querySelector('[role="alert"]');
  root.querySelector("button").onclick = () => {
    if (root.hidden || !cached) return;
    const { a, b, selected, unitId } = cached;
    try {
      downloadPair(
        devicePairCSV(a, b, selected, unitId),
        "PowerZoo-device-pair.csv",
      );
      message.textContent = "";
    } catch (err) {
      message.textContent = "设备导出失败 · " + err.message;
    }
  };
  function render(a, b, index, selected, unitId, focused) {
    if (
      cached &&
      cached.focused === focused &&
      cached.a === a &&
      cached.b === b &&
      cached.index === index &&
      cached.selected === selected &&
      cached.unitId === unitId
    )
      return;
    if (
      cached?.a !== a ||
      cached?.b !== b ||
      cached?.unitId !== unitId ||
      cached?.selected !== selected
    )
      message.textContent = "";
    const reload = cached?.focused !== focused || root.hidden;
    cached = { a, b, index, selected, unitId, focused };
    const pair = decisionPair(a, b, index, selected, unitId);
    root.hidden = !pair;
    if (!pair) {
      chart.load(null, index);
      return;
    }
    if (reload)
      chart.load(
        focused.length ? devicePlotData(a.frames, focused) : null,
        index,
      );
    else chart.paint(index);
    title.textContent = "同设备决策对照 · " + pair.title;
    [pair.left, pair.right].forEach((record, i) => {
      const [name, pref, clock] = cards[i];
      name.textContent = (i ? "对照 · " : "基准 · ") + (i ? b : a).label;
      pref.textContent = record.preference;
      clock.textContent = record.clock;
    });
    cells.forEach(([cell], i) => {
      cell.parentElement.hidden = i >= pair.rows.length;
    });
    pair.rows.forEach(({ x, y, delta }, i) => {
      const [l, r, d] = cells[i];
      l.textContent = fmt(x);
      r.textContent = fmt(y);
      d.textContent = (delta > 0 ? "+" : "") + fmt(delta);
    });
  }
  render.selectMetric = chart.select;
  render.selection = chart.selection;
  return render;
}
