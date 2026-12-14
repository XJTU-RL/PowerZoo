// 只消费标准量和服务端声明的能力，旧录制可以没有这些分组。
export function diagnostics(r, energy, { row, num, percent, gauge }) {
  let html = "";
  if (r.windings) {
    html += '<section class="instrument"><strong>绕组负载 · 峰值相电流</strong>';
    r.windings.forEach((w, i) => {
      html += row(`W${i + 1} · ${num(w.tap, 5)} pu`, percent(w.loading_pu));
      if (w.loading_pu != null) html += gauge(w.loading_pu, 1);
      html += row(
        num(w.peak_a, 1) + " / " + num(w.rated_a, 1) + " A",
        num(r.powers[i][0]) + " kW · " + num(w.kva) + " kVA",
      );
    });
    html +=
      row(
        "负载损耗 / 空载损耗",
        num(r.load_loss_kw, 3) + " / " + num(r.no_load_loss_kw, 3) + " kW",
      ) + "</section>";
  }
  if (r.storage) {
    const s = r.storage;
    html +=
      '<section class="instrument"><strong>功率路径 · 当前工作点</strong>' +
      row(
        "直流侧 / 逆变效率",
        num(s.dc_kw) + " kW · " + (Math.abs(s.dc_kw) < 1e-6 ? "待机" : percent(s.efficiency)),
      ) +
      row(
        "逆变 / 电芯 / 待机损耗",
        [s.inverter_kw, s.cell_kw, s.idle_kw].map((v) => num(v, 3)).join(" / ") + " kW",
      );
    if (energy)
      html +=
        "<strong>上一区间 · kWh</strong>" +
        row("电量", num(energy.start_kwh, 3) + " → " + num(energy.end_kwh, 3)) +
        row("交流送出 / 总损耗", num(energy.ac_kwh, 3) + " / " + num(energy.losses_kwh, 3)) +
        row("平衡残差", energy.residual_kwh?.toExponential(2) ?? "缺测");
    html += "</section>";
  }
  return html;
}

export function windingEditor(section, fields, current) {
  const blocks = [];
  if (!current.rated_kv) return () => true;
  section.append("总负载损耗与前两绕组电阻联动，请只调整其中一组。");
  current.connections.forEach((conn, i) => {
    const block = document.createElement("details");
    const [min, max, steps] = current.tap_limits[i];
    const title = document.createElement("summary");
    title.textContent = `W${i + 1} · ${conn} · ${current.rated_kv[i]} kV / ${current.rated_kva[i]} kVA`;
    block.append(title);
    for (const [name, [label, unit, lo, hi]] of Object.entries(fields)) {
      const field = document.createElement("label");
      field.className = "row";
      const tap = name === "tap_pu";
      const input = document.createElement("input");
      Object.assign(input, {
        type: "number",
        step: "any",
        required: true,
        min: tap ? min : lo,
        max: tap ? max : hi,
        value: current[name][i],
      });
      input.dataset.winding = name + i;
      field.append(label + " · " + unit, input);
      block.append(field);
      blocks.push({ name, input, i, block });
    }
    block.append(`分接范围 ${min}–${max} · ${steps} 档间隔`);
    section.append(block);
  });
  return (values) => {
    for (const { name, input, i, block } of blocks) {
      if (!input.validity.valid) {
        block.open = true;
        input.reportValidity();
        return false;
      }
      if (input.valueAsNumber !== current[name][i]) {
        values[name] ??= current[name].slice();
        values[name][i] = input.valueAsNumber;
      }
    }
    return true;
  };
}

export function curveEditor(section, curve) {
  if (!curve) return () => true;
  const block = document.createElement("details");
  block.innerHTML =
    '<summary>逆变器效率曲线</summary><small>每行填写直流功率 / 额定 kVA、效率，两列用空格分开。横轴从 0 到 1，效率非递减。留空模板表示无额外损耗。</small><textarea id="effPoints" rows="5" aria-label="逆变器效率点"></textarea><canvas width="500" height="156"></canvas><button type="button">填入示例曲线</button><small></small>';
  const field = block.querySelector("textarea");
  const canvas = block.querySelector("canvas");
  const hint = block.lastElementChild;
  const parse = () =>
    field.value
      .trim()
      .split(/\n/)
      .map((line) =>
        line
          .trim()
          .split(/[ ,，]+/)
          .map(Number),
      );
  field.value = curve.map((p) => p.join(" ")).join("\n");
  const initial = field.value;
  const draw = () => {
    const points = field.value.trim()
      ? parse()
      : [
          [0, 1],
          [1, 1],
        ];
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, 500, 156);
    ctx.font = "19px sans-serif";
    ctx.fillStyle = "#356073";
    ctx.strokeStyle = "#b4cfda";
    for (const y of [0.5, 0.75, 1]) {
      ctx.fillText(y * 100 + "%", 0, 19 + 250 * (1 - y));
      ctx.fillRect(62, 12 + 250 * (1 - y), 425, 1);
    }
    if (points.some((p) => p.length !== 2 || !p.every(Number.isFinite))) return;
    ctx.beginPath();
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#098a85";
    for (const [x, y] of points) ctx.lineTo(62 + x * 425, 12 + 250 * (1 - y));
    ctx.stroke();
  };
  field.oninput = draw;
  block.querySelector("button").onclick = () => {
    field.value = "0 0.8\n0.2 0.92\n0.6 0.96\n1 0.96";
    draw();
  };
  draw();
  section.append(block);
  return (values) => {
    if (field.value !== initial) {
      if (!field.value.trim()) {
        hint.textContent = "请使用 0 1 和 1 1 两点设置理想逆变器。";
        return false;
      }
      values.inverter_curve = parse();
    }
    return true;
  };
}

const SAMPLE_LOAD_CURVE = [
  0.45, 0.42, 0.4, 0.38, 0.42, 0.55, 0.72, 0.9,
  1.05, 1.15, 1.2, 1.18, 1.12, 1.1, 1.15, 1.22,
  1.32, 1.48, 1.62, 1.7, 1.55, 1.25, 0.9, 0.62,
];

export function drawLoadCurve(canvas, points, activeHour = null) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.font = "16px sans-serif";
  ctx.fillStyle = "#356073";
  ctx.strokeStyle = "#b4cfda";
  ctx.lineWidth = 1;
  const padL = 44;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = 3.0;
  for (const val of [0, 1, 2, 3]) {
    const y = padT + plotH * (1 - val / maxY);
    ctx.fillText(val + "×", 4, y + 5);
    ctx.fillRect(padL, y, plotW, 1);
  }
  if (!Array.isArray(points) || points.length < 2 || points.some((v) => !Number.isFinite(v))) return;
  const xAt = (i) => padL + (plotW * i) / (points.length - 1);
  const yAt = (v) => padT + plotH * (1 - Math.max(0, Math.min(maxY, v)) / maxY);
  ctx.beginPath();
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = "#0b6f6a";
  points.forEach((v, i) => (i ? ctx.lineTo(xAt(i), yAt(v)) : ctx.moveTo(xAt(i), yAt(v))));
  ctx.stroke();
  if (Number.isInteger(activeHour) && activeHour >= 0 && activeHour < points.length) {
    ctx.beginPath();
    ctx.fillStyle = "#dc5c24";
    ctx.arc(xAt(activeHour), yAt(points[activeHour]), 5.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function loadCurveEditor(section, curve) {
  const block = document.createElement("details");
  block.id = "loadCurveBox";
  block.innerHTML =
    '<summary>24 小时负荷倍率曲线</summary>' +
    '<small>规则：24 个逐小时无量纲倍率（0–3.0，1 h 间隔），以铭牌 kW/kvar 为基准，固定功率因数（Q 同倍率缩放）。用空格或逗号分隔。</small>' +
    '<textarea id="loadCurvePoints" rows="3" aria-label="24小时负荷倍率"></textarea>' +
    '<canvas id="loadCurvePreview" width="500" height="140"></canvas>' +
    '<button type="button" id="fillLoadCurve">填入 24 h 峰谷示例</button>' +
    '<small id="loadCurveError" class="alert"></small>';
  const field = block.querySelector("#loadCurvePoints");
  const canvas = block.querySelector("#loadCurvePreview");
  const hint = block.querySelector("#loadCurveError");
  const parse = () => {
    const tokens = field.value.trim().split(/[\s,，]+/).filter(Boolean);
    return tokens.map((t) => Number(t));
  };
  field.value = Array.isArray(curve) ? curve.join(" ") : "";
  const initial = field.value;
  const draw = () => {
    hint.textContent = "";
    const pts = field.value.trim() ? parse() : [];
    drawLoadCurve(canvas, pts);
  };
  field.oninput = draw;
  block.querySelector("#fillLoadCurve").onclick = () => {
    field.value = SAMPLE_LOAD_CURVE.join(" ");
    draw();
  };
  draw();
  section.append(block);
  return (values) => {
    if (field.value !== initial) {
      const tokens = field.value.trim().split(/[\s,，]+/).filter(Boolean);
      const parsed = tokens.map((t) => Number(t));
      if (parsed.some((v) => !Number.isFinite(v))) {
        block.open = true;
        hint.textContent = "负荷曲线包含非数字项，请填写 24 个 0 至 3.0 的有限数值。";
        return false;
      }
      values.load_curve = parsed;
    }
    return true;
  };
}
