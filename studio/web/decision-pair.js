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
  if (meta?.protocol === "r57") preference = preferenceLabel(u);
  else if (meta?.protocol === "r59")
    preference = f.device >= 30.6 ? "沿用 30.6 s 选择" : "偏好选择前";
  else if (site.raw?.mode != null)
    preference = "站级 · " + modeName(site.raw.mode);
  else if (site.bid != null) preference = "站级出价位 " + site.bid;
  const metered = ["r57", "r59"].includes(meta?.protocol);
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
  };
}

const metrics = [
  ["order", "本站生效订单", "MW"],
  ["target", "设备增量指令", "MW"],
  ["targetQ", "设备无功指令", "Mvar"],
  ["setP", "设备设定 P", "MW"],
  ["setQ", "设备设定 Q", "Mvar"],
  ["portP", "设备端口 P", "MW"],
  ["portQ", "设备端口 Q", "Mvar"],
  ["pcc", "本站 PCC 实交", "MW"],
];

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
    rows: metrics.map(([key, label, unit]) => {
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

export function createDecisionPair(root) {
  root.classList.add("decision-pair");
  root.hidden = true;
  root.innerHTML = `<h3>同设备决策对照</h3><div class="dp-runs"></div><div class="dp-table"><table><thead><tr><th>执行链</th><th>基准</th><th>对照</th><th>对照 − 基准</th></tr></thead><tbody></tbody></table></div><p>时刻依次为派单、执行、PCC 到账。光伏 P 含基态。本站实交相对并网点基线计算，差值不能单独归因于本设备。</p>`;
  const title = root.querySelector("h3"),
    runs = root.querySelector(".dp-runs"),
    body = root.querySelector("tbody");
  const cards = [0, 1].map(() => {
    const card = document.createElement("div");
    card.innerHTML = "<b></b><div></div><small></small>";
    runs.append(card);
    return card.children;
  });
  const cells = metrics.map(([, label, unit]) => {
    const row = body.insertRow();
    row.insertCell().textContent = label + " · " + unit;
    return [row.insertCell(), row.insertCell(), row.insertCell()];
  });
  let cached;
  return (a, b, index, selected, unitId) => {
    if (
      cached &&
      cached.a === a &&
      cached.b === b &&
      cached.index === index &&
      cached.selected === selected &&
      cached.unitId === unitId
    )
      return;
    cached = { a, b, index, selected, unitId };
    const pair = decisionPair(a, b, index, selected, unitId);
    root.hidden = !pair;
    if (!pair) return;
    title.textContent = "同设备决策对照 · " + pair.title;
    [pair.left, pair.right].forEach((record, i) => {
      const [name, pref, clock] = cards[i];
      name.textContent = (i ? "对照 · " : "基准 · ") + (i ? b : a).label;
      pref.textContent = record.preference;
      clock.textContent = record.clock;
    });
    pair.rows.forEach(({ x, y, delta }, i) => {
      const [l, r, d] = cells[i];
      l.textContent = fmt(x);
      r.textContent = fmt(y);
      d.textContent = (delta > 0 ? "+" : "") + fmt(delta);
    });
  };
}
