// 只消费标准量和服务端声明的能力，旧录制可以没有这些分组。
// curves 为光伏当前曲线、逆变器容量与组件温度，用于标注工作点是否落在曲线定义域外。
export function diagnostics(r, energy, { row, num, percent, gauge }, curves = null) {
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
  if (r.pv) {
    const p = r.pv;
    const outside = [];
    if (p.dc_kw > 0) {
      const temperature = curves?.temperature_curve;
      const efficiency = curves?.efficiency_curve;
      // 引擎在定义域外按端点斜率外推，这里只标注，不替用户改写曲线。
      if (
        temperature?.length &&
        (curves.panel < temperature[0][0] || curves.panel > temperature.at(-1)[0])
      )
        outside.push("温度");
      const u = p.dc_kw / curves?.kva;
      if (efficiency?.length && (u < efficiency[0][0] || u > efficiency.at(-1)[0]))
        outside.push("效率");
    }
    const measured = -r.powers?.[0]?.[0];
    // 期望交流是限幅前的值。达到 min(逆变器容量, Pmpp) 属于额定限幅；其余差额来自并网点电压，
    // 已用抬高电源电压的对照确认与曲线无关。夜间期望为 0 时按待机处理，不判限幅。
    const cap = Math.min(curves?.kva, curves?.pmpp);
    const near = (a, b) => Math.abs(a - b) <= 1e-3 * p.desired_kw;
    let limit = "";
    if (p.desired_kw > 1e-6 && p.desired_kw - measured > 1e-3 * p.desired_kw)
      limit = row(
        "限幅",
        near(measured, Math.min(p.desired_kw, cap))
          ? "达到逆变器容量或 Pmpp 上限"
          : "并网点电压越出逆变器工作范围，引擎削减出力",
      );
    html +=
      '<section class="instrument"><strong>功率路径 · 当前工作点</strong>' +
      row("组件直流 / 温度倍率", num(p.dc_kw) + " kW · " + num(p.temperature_factor, 3)) +
      row("逆变效率", p.dc_kw > 0 ? (p.efficiency == null ? "缺测" : percent(p.efficiency)) : "待机") +
      row("期望 / 实测交流", num(p.desired_kw) + " / " + num(measured) + " kW") +
      limit +
      (outside.length
        ? row("曲线定义域外", outside.join("、") + "曲线按端点斜率外推")
        : "") +
      "</section>";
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

// 曲线编辑器的坐标与文案；服务端按同名参数校验，范围规则的唯一事实源在 device_data.py。
export const CURVE_SPECS = {
  Storage: [
    {
      key: "inverter_curve",
      id: "effPoints",
      label: "逆变器效率点",
      title: "逆变器效率曲线",
      hint: "每行填写直流功率 / 额定 kVA、效率，两列用空格分开。横轴从 0 到 1，效率非递减。留空模板表示无额外损耗。",
      blank: "请使用 0 1 和 1 1 两点设置理想逆变器。",
      example: "0 0.8\n0.2 0.92\n0.6 0.96\n1 0.96",
      domain: [0, 1, 0.5, 1],
      ticks: [0.5, 0.75, 1],
      percent: true,
    },
  ],
  PVSystem: [
    {
      key: "temperature_curve",
      id: "pvTempPoints",
      title: "组件温度曲线",
      hint: "每行填写组件温度 °C、Pmpp 倍率，两列用空格分开。横轴须覆盖 -50 至 110 °C 并经过倍率 1.0；范围外引擎按端点斜率外推。",
      blank: "温度曲线不能为空；要放弃修改请恢复原模型。",
      example: "-50 1.3\n25 1\n110 0.55",
      domain: [-50, 110, 0, 1.5],
      ticks: [0.5, 1, 1.5],
      percent: false,
    },
    {
      key: "efficiency_curve",
      id: "pvEffPoints",
      title: "逆变器效率曲线",
      hint: (p) =>
        "每行填写直流功率 / 逆变器 kVA、效率，两列用空格分开。横轴从 0 起，覆盖到最大直流 " +
        p.max_dc_pu.toFixed(3) +
        " pu；效率 0.5–1，出力随直流不递减。范围外引擎按端点斜率外推。",
      blank: "效率曲线不能为空；要放弃修改请恢复原模型。",
      // 末点随当前最大直流上取到 0.1，示例曲线总能通过服务端的覆盖校验。
      example: (p) =>
        "0 0.82\n0.3 0.95\n0.9 0.97\n" +
        Math.max(1.45, Math.ceil(p.max_dc_pu * 10) / 10) +
        " 0.97",
      domain: [0, 1.5, 0.5, 1],
      ticks: [0.5, 0.75, 1],
      percent: true,
    },
  ],
};

export function curveEditor(section, curve, spec, params) {
  if (!curve) return () => true;
  const block = document.createElement("details");
  block.innerHTML =
    "<summary>" +
    spec.title +
    '</summary><small></small><textarea id="' +
    spec.id +
    '" rows="5" aria-label="' +
    (spec.label ?? spec.title) +
    '"></textarea><canvas width="500" height="156"></canvas><button type="button">填入示例曲线</button><small></small>';
  const field = block.querySelector("textarea");
  const canvas = block.querySelector("canvas");
  const [note, hint] = block.querySelectorAll("small");
  note.textContent = typeof spec.hint === "function" ? spec.hint(params) : spec.hint;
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
  const [x0, x1, y0, y1] = spec.domain;
  const draw = () => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, 500, 156);
    const points = field.value.trim()
      ? parse()
      : [
          [x0, y1],
          [x1, y1],
        ];
    const valid = !points.some((p) => p.length !== 2 || !p.every(Number.isFinite));
    // 画布 500×156：左侧 62 px 留给刻度，绘图区 425×130。上限随合法输入放宽，曲线不被裁掉。
    const top = Math.max(y1, ...(valid ? points : [[x0, y1]]).map((p) => p[1]));
    const right = Math.max(x1, ...(valid ? points : [[x1, y0]]).map((p) => p[0]));
    const at = ([x, y]) => [
      62 + (425 * (x - x0)) / (right - x0),
      12 + (130 * (top - y)) / (top - y0),
    ];
    ctx.font = "19px sans-serif";
    ctx.fillStyle = "#356073";
    for (const y of spec.ticks) {
      const [, level] = at([x0, y]);
      ctx.fillText(spec.percent ? y * 100 + "%" : y, 0, level + 7);
      ctx.fillRect(62, level, 425, 1);
    }
    if (!valid) return;
    ctx.beginPath();
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#098a85";
    for (const point of points) ctx.lineTo(...at(point));
    ctx.stroke();
  };
  field.oninput = draw;
  block.querySelector("button").onclick = () => {
    field.value = typeof spec.example === "function" ? spec.example(params) : spec.example;
    draw();
  };
  draw();
  section.append(block);
  return (values) => {
    if (field.value !== initial) {
      if (!field.value.trim()) {
        hint.textContent = spec.blank;
        return false;
      }
      values[spec.key] = parse();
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
