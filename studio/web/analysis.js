// 色阶用于显示，物理电压告警和额定判断仍由原始量测决定。
export function livePhases(r) {
  return Object.entries(r.voltage ?? {})
    .filter(([n, v]) => Number.isFinite(v) && ["低压", "高压", "正常"].includes(r.status?.[n]));
}
export const analyses = {
  loading: { name: "线路负载率" },
  voltage: {
    name: "电压偏差最大相",
    unit: "pu",
    digits: 4,
    levels: [0.95, 0.98, 1.02, 1.05],
    colors: ["#88319d", "#3357ac", "#067a72", "#ab640b", "#bb322e"],
    rank: (v) => Math.abs(v - 1),
    value: (r) =>
      livePhases(r)
        .map(([, v]) => v)
        .sort((a, b) => Math.abs(b - 1) - Math.abs(a - 1))[0],
  },
  loss: {
    name: "支路有功损耗",
    unit: "kW",
    digits: 3,
    levels: [0.1, 1, 5, 15],
    rank: (v) => v,
    value: (r) => r.losses?.[0],
  },
  vuf: {
    name: "三相电压不平衡度",
    unit: "%",
    digits: 3,
    levels: [0.5, 1, 2, 3],
    rank: (v) => v,
    value: (r) => r.vuf_pct,
  },
};
const scale = ["#156d83", "#00866e", "#a77b11", "#c05716", "#ad274c"];
export function measure(mode, r) {
  const a = analyses[mode];
  if (!a.value || (mode === "loss" ? !("closed" in r) : !r.voltage)) return null;
  const v = a.value(r);
  if (!Number.isFinite(v)) return { color: "#778591", text: "—" };
  return {
    color: (a.colors || scale)[a.levels.filter((x) => v >= x).length],
    text: v.toFixed(a.digits) + " " + a.unit,
    rank: a.rank(v),
  };
}
export function legend(mode) {
  const a = analyses[mode];
  const el = document.getElementById("scaleLegend");
  el.hidden = !a.value;
  document.getElementById("legend").hidden = !!a.value;
  if (!a.value) return;
  el.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = a.name + " · " + a.unit;
  el.append(title);
  (a.colors || scale).forEach((color, i) => {
    const line = document.createElement("div");
    const chip = document.createElement("i");
    chip.style.background = color;
    line.append(
      chip,
      i === 0
        ? "< " + a.levels[0]
        : i === 4
          ? "≥ " + a.levels[3]
          : a.levels[i - 1] + " 至 < " + a.levels[i],
    );
    el.append(line);
  });
  el.append("灰色缺测或不适用 · 示意色阶");
}
export function analysisPanel(parent, scene, frame, refresh) {
  const mode = scene.metric;
  const el = document.createElement("section");
  const selector = document.createElement("select");
  selector.id = "metric";
  selector.setAttribute("aria-label", "专业分析图层");
  for (const [id, a] of Object.entries(analyses)) selector.add(new Option(a.name, id));
  selector.value = mode;
  selector.onchange = () => {
    scene.metric = selector.value;
    legend(scene.metric);
    scene.draw();
    refresh();
  };
  el.append(selector);
  if (mode !== "loading") {
    const rows = Object.entries(frame.readings)
      .map(([id, r]) => [id, measure(mode, r)])
      .filter(([, m]) => Number.isFinite(m?.rank))
      .sort((a, b) => b[1].rank - a[1].rank);
    const help = document.createElement("p");
    help.className = "note";
    help.textContent =
      {
        voltage: "各母线取偏离 1 pu 最大的带电相。",
        loss: "线路与变压器按实际有功损耗排序。",
        vuf: "负序 / 正序电压幅值。缺相、失电或旧帧无序分量时不可用。",
      }[mode] +
      " 有效 " +
      rows.length +
      " 项 · 前十名";
    el.append(help);
    for (const [id, m] of rows.slice(0, 10)) {
      const b = document.createElement("button");
      b.className = "item";
      b.dataset.id = id;
      b.style.borderLeft = "4px solid " + m.color;
      b.textContent = id + "  " + m.text;
      el.append(b);
    }
  }
  parent.prepend(el);
}

export const phases = ["N", "A", "B", "C"];
const statusNotes = {
  缺测: "没有有效相电压读数",
  断开: "该相没有通往有效电源的导通路径",
  失电: "该相仍连通，但电压接近零",
};
const symbols = { 低压: "↓", 高压: "↑", 缺测: "?", 断开: "断", 失电: "失电" };

// 告警以当前帧的分相状态为准。图层色阶、线路重载预警阈值均不参与判定。
export function busAlert(reading, limits) {
  const groups = new Map();
  const details = [];
  let worst = null;
  for (const [node, status] of Object.entries(reading.status)) {
    if (status === "正常") continue;
    const phase = phases[node] ?? node;
    groups.set(status, (groups.has(status) ? groups.get(status) + "/" : "") + phase);
    const v = reading.voltage[node];
    const low = status === "低压";
    const limit = limits?.[low ? 0 : 1];
    let reason = statusNotes[status] || "判据不可用";
    if ((low || status === "高压") && Number.isFinite(v) && Number.isFinite(limit)) {
      const gap = Math.abs(v - limit);
      const digits = gap < 0.0001 ? 7 : 4;
      const actual = v.toFixed(digits) === limit.toFixed(digits) ? String(v) : v.toFixed(digits);
      const amount = gap < 1e-7 ? gap.toExponential(2) : gap.toFixed(digits);
      reason = `${actual} ${low ? "<" : ">"} ${limit} pu（${low ? "低" : "高"} ${amount} pu）`;
      if (!worst || gap > worst.gap) worst = { gap, phase, actual, node };
    }
    details.push(`${phase} 相${status} · ${reason}`);
  }
  if (!details.length) return null;
  const grouped = [...groups];
  const name = grouped.map(([s, p]) => p + s).join(" ");
  const compact = grouped.map(([s, p]) => p + (symbols[s] || s)).join(" ");
  const color = groups.has("失电")
    ? "#77335b"
    : groups.has("高压")
      ? "#973d89"
      : groups.has("低压")
        ? "#b93f2c"
        : "#556576";
  return { name, compact, details, color, worst };
}

export function minimumVoltage(r) {
  const values = Object.entries(r.voltage)
    .filter(([n, v]) => Number.isFinite(v) && !["缺测", "断开"].includes(r.status[n]))
    .map(([, v]) => v);
  return values.length ? Math.min(...values) : null;
}

// 只沿当前相实际送入有功的线路核对。不把变压器两侧、异相或不同基准作直接比较。
export function incomingVoltage(id, node, devices, readings) {
  const base = devices[id].base_kv;
  if (!(base > 0)) return [];
  const result = [];
  for (const [line, d] of Object.entries(devices)) {
    if (d.kind !== "Line" || d.parents.length !== 2 || !readings[line]?.closed) continue;
    const end = d.parents.indexOf(id);
    if (end < 0) continue;
    const other = d.parents[1 - end];
    if (devices[other]?.base_kv !== base) continue;
    const local = d.nodes.indexOf(Number(node), end * d.conductors);
    if (local < 0 || local >= (end + 1) * d.conductors) continue;
    const remote = local + (1 - 2 * end) * d.conductors;
    if (d.nodes[remote] !== Number(node)) continue;
    const ports = readings[line].conductor_pq;
    if (!(ports?.[local]?.[0] < -0.01 && ports?.[remote]?.[0] > 0.01)) continue;
    const source = readings[other];
    const value = source?.voltage?.[node];
    const status = source?.status?.[node];
    if (!Number.isFinite(value) || !["正常", "低压", "高压"].includes(status)) continue;
    result.push({ other, line, value, status, delta: readings[id].voltage[node] - value });
  }
  return result;
}
