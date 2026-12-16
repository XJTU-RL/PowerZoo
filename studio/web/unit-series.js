import { feederProfile, hasTerminal } from "./feeder-protocol.js";
// 统一视图只消费已换算为注入正方向的设备量测。键不依赖拓扑布局或列表顺序。
export function preferenceLabel(row) {
  if (row?.agent_id === null) return "规则执行";
  if (!row?.agent_id) return "控制者缺测";
  const choice =
    row.active === true
      ? "可选有功分配偏好"
      : row.active === false
        ? "本拍无可选有功分配偏好"
        : "有功偏好状态缺测";
  return row.agent_id + " · " + choice;
}

export function unitKey(station, id) {
  return JSON.stringify([station, id]);
}

const sourceNames = {
  simulation: "仿真",
  observed: "实测（文件声明）",
  synthetic: "合成",
  unknown: "来源未提供",
};
const number = (v, unit, d = 5) =>
  Number.isFinite(v) ? Number(v.toFixed(d)).toFixed(d) + " " + unit : "缺测";
const node = (parent, tag, cls, text) => {
  const el = document.createElement(tag);
  el.className = cls;
  if (text != null) el.textContent = text;
  parent.append(el);
  return el;
};

export function measuredRamp(samples, i) {
  const a = samples[i - 1],
    b = samples[i];
  if (![a?.t, b?.t, a?.p_mw, b?.p_mw].every(Number.isFinite) || b.t <= a.t)
    return null;
  return (b.p_mw - a.p_mw) / (b.t - a.t);
}

function chart(
  root,
  series,
  field,
  name,
  unit,
  factor,
  seek,
  read = (row) => row?.[field],
) {
  const box = node(root, "div", "us-plot");
  const top = node(box, "div", "us-title", name);
  const reading = node(top, "b", "us-value");
  const rows = series.samples,
    values = rows
      .map(read)
      .map((v) => (Number.isFinite(v) ? v * factor : null));
  const { timeUnit } = series;
  let lo = Infinity,
    hi = -Infinity;
  for (const v of values)
    if (v != null) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
  if (!Number.isFinite(lo)) {
    node(box, "div", "us-empty", "未提供独立量测");
    reading.textContent = "缺测";
    return () => {};
  }
  const start = rows[0]?.t ?? 0,
    end = rows.at(-1)?.t ?? rows.length - 1;
  const x = (i) => 4 + (392 * ((rows[i]?.t ?? i) - start)) / (end - start || 1);
  // 数值在显示精度内一致时，不放大求解器残差。
  const flat = Number(hi.toFixed(6)) === Number(lo.toFixed(6));
  const y = (v) => (flat ? 36 : 66 - (60 * (v - lo)) / (hi - lo));
  let path = "";
  values.forEach((v, i) => {
    if (v == null) return;
    const first = values[i - 1] == null;
    path +=
      (first ? "M" : "L") +
      x(i).toFixed(2) +
      " " +
      y(v).toFixed(2) +
      (first ? "h0.01" : "");
  });
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 400 72");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-label", name + " · " + unit);
  svg.setAttribute("data-field", field);
  svg.innerHTML = `<path d="M4 6H396M4 36H396M4 66H396" stroke="#dfe9ed"/><path d="${path}" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" vector-effect="non-scaling-stroke"/><line y1="0" y2="72" stroke="#45667b" stroke-dasharray="3 3"/><circle r="4" fill="currentColor" stroke="white"/>`;
  box.append(svg);
  const axis = node(box, "div", "us-axis");
  node(axis, "span", "", +start.toFixed(3) + " " + timeUnit);
  node(axis, "span", "", +lo.toFixed(6) + " – " + +hi.toFixed(6) + " " + unit);
  node(axis, "span", "", +end.toFixed(3) + " " + timeUnit);
  if (seek && rows.length > 1) {
    svg.style.cursor = "crosshair";
    svg.onclick = (e) => {
      const rect = svg.getBoundingClientRect();
      const pos = ((e.clientX - rect.left) * 400) / rect.width;
      let closest = 0;
      for (let j = 1; j < rows.length; j++)
        if (Math.abs(pos - x(j)) < Math.abs(pos - x(closest))) closest = j;
      seek(closest);
    };
  }
  const line = svg.querySelector("line"),
    dot = svg.querySelector("circle");
  return (i) => {
    reading.textContent = number(values[i], unit);
    line.setAttribute("x1", x(i));
    line.setAttribute("x2", x(i));
    dot.style.display = values[i] == null ? "none" : "";
    if (values[i] != null) {
      dot.setAttribute("cx", x(i));
      dot.setAttribute("cy", y(values[i]));
    }
  };
}

function terminalPanel(root, series, onSeek) {
  const box = node(root, "div", "us-terminal");
  const target = node(box, "div", "");
  const bounds = feederProfile(series.protocol).operatingBounds
    ? node(box, "div", "us-limits")
    : null;
  const set = node(box, "div", "");
  const meter = node(box, "div", "");
  const phases =
    series.station === "IEEE37" ? ["AB", "BC", "CA"] : ["A", "B", "C"];
  const sources = new Map([
    ["opendss_initial", "初始稳态复用"],
    ["opendss_solve", "本拍求解"],
  ]);
  return {
    curves: (plots) =>
      phases.map((phase) =>
        chart(
          plots,
          series,
          "voltage_pu." + phase,
          phase + " " + (phase.length === 2 ? "线电压" : "相电压"),
          "pu",
          1,
          onSeek,
          (row) => row?.voltage_pu?.[phase],
        ),
      ),
    update(row) {
      target.textContent = "有功增量指令 " + number(row?.target_mw, "MW", 6);
      if (bounds) {
        target.textContent +=
          " · 无功指令 " + number(row?.target_mvar, "Mvar", 6);
        bounds.textContent =
          "1 秒可持续增量目标上限 " +
          number(row?.cap_mw, "MW", 6) +
          " · 下拍可达增量 [" +
          number(row?.next_lower_mw, "MW", 6) +
          ", " +
          number(row?.next_upper_mw, "MW", 6) +
          "]";
      }
      set.textContent =
        "执行设定 P " +
        number(row?.set_p_mw, "MW", 6) +
        " · Q " +
        number(row?.set_q_mvar, "Mvar", 6) +
        (series.kind === "pv" ? "（P 含基态）" : "");
      meter.textContent =
        "OpenDSS 端口读回 · " + (sources.get(row?.meter_source) ?? "来源缺测");
    },
  };
}

export function createUnitSeries(root, onSeek) {
  let previous, render;
  root.classList.add("unit-series");
  root.hidden = true;
  return (series, index) => {
    if (!series?.samples?.length) {
      if (previous) root.replaceChildren();
      previous = render = null;
      root.hidden = true;
      delete root.dataset.unitKey;
      return;
    }
    if (series !== previous) {
      previous = series;
      root.hidden = false;
      root.replaceChildren();
      const { station, id, kind, bus, controller, source, samples } = series;
      root.dataset.unitKey = unitKey(station, id);
      const heading = node(root, "div", "us-heading");
      node(
        heading,
        "strong",
        "",
        station + " · " + (kind === "battery" ? "储能" : "光伏") + " " + id,
      );
      const stamp = node(heading, "b", "us-stamp");
      const description = node(root, "div", "us-meta");
      const identity =
        (series.roleLabel ?? "设备") +
        " · 母线 " +
        (bus ?? "缺测") +
        " · 控制者 ";
      const settings = node(root, "div", "us-settings");
      const sourceText = sourceNames[source] ?? sourceNames.unknown;
      node(
        root,
        "div",
        "us-meta",
        "量测来源 · " + sourceText + " ｜ P、Q 以注入为正",
      );
      const terminal = hasTerminal(series.protocol)
        ? terminalPanel(root, series, onSeek)
        : null;
      const plots = node(root, "div", "us-plots");
      const curves = [
        chart(
          plots,
          series,
          "p_mw",
          terminal ? "端口读回 P" : "有功 P",
          "MW",
          1,
          onSeek,
        ),
        chart(
          plots,
          series,
          "q_mvar",
          terminal ? "端口读回 Q" : "无功 Q",
          "Mvar",
          1,
          onSeek,
        ),
        kind === "battery"
          ? chart(plots, series, "soc", "荷电状态 SOC", "%", 100, onSeek)
          : chart(plots, series, "available_mw", "可用出力", "MW", 1, onSeek),
      ];
      if (terminal) curves.push(...terminal.curves(plots));
      if (feederProfile(series.protocol).operatingBounds)
        for (const [field, label] of [
          ["cap_mw", "1 秒增量目标上限"],
          ["next_lower_mw", "下拍增量下界"],
          ["next_upper_mw", "下拍增量上界"],
        ]) {
          curves.push(chart(plots, series, field, label, "MW", 1, onSeek));
        }
      const ramp = node(root, "div", "us-meta");
      render = (i) => {
        const row = samples[i];
        description.textContent =
          identity +
          (feederProfile(series.protocol).agentPreference
            ? preferenceLabel(row)
            : (row?.controller ?? controller ?? "未提供"));
        terminal?.update(row);
        stamp.textContent = Number.isFinite(row?.t)
          ? +row.t.toFixed(3) + " " + series.timeUnit
          : "时刻缺测";
        settings.textContent =
          "设定 · 额定功率 " +
          number(row?.rated_mw, "MW", 4) +
          (kind === "battery"
            ? " · 额定能量 " + number(row?.energy_mwh, "MWh", 4)
            : "") +
          " · 爬坡上限 " +
          number(row?.ramp_mw_s, "MW/s", 4);
        curves.forEach((fn) => fn(i));
        const label =
          typeof row?.ramp_limited === "boolean"
            ? row.ramp_limited
              ? "指令变化超限"
              : "指令变化未超限"
            : "限坡标记缺测";
        ramp.textContent =
          "相邻有功差分 " +
          number(
            series.timeUnit === "s" ? measuredRamp(samples, i) : null,
            "MW/s",
          ) +
          " · " +
          label;
      };
    }
    render(index);
  };
}
