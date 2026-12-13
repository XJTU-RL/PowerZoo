// 色阶用于显示，物理电压告警和额定判断仍由原始量测决定。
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
      Object.entries(r.voltage)
        .filter(([n, v]) => Number.isFinite(v) && ["低压", "高压", "正常"].includes(r.status[n]))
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
