// 输入为已对齐的执行时刻与双轨量测。窗口和峰值由实验适配层定义。
const finite = Number.isFinite;
const left = 82;
const colors = ["#007468", "#255cb3", "#a23b64"];

export function plotSeries(a, b, start = 0, end = a.length - 1) {
  if (!a.length || a.length !== b.length) throw Error("双轨长度不一致");
  const delta = a.map((v, i) => (finite(v) && finite(b[i]) ? b[i] - v : null));
  let extent = 0,
    lo = Infinity,
    hi = -Infinity;
  for (let i = start; i <= end; i++) {
    for (const v of [a[i], b[i]]) {
      if (!finite(v)) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (finite(delta[i])) extent = Math.max(extent, Math.abs(delta[i]));
  }
  if (!finite(lo)) lo = hi = 0;
  // 保留数值精度，同时避免把舍入噪声放大到整个差值轴。
  const floor = Math.max(Math.max(-lo, hi) * 1e-9, 1e-6);
  if (hi - lo < floor) {
    lo -= floor;
    hi += floor;
  }
  return {
    lines: [a, b, delta],
    lo,
    hi,
    limit: Math.max(extent, floor),
  };
}

export function stepPath(values, x, y, start, end) {
  let path = "",
    connected = false;
  for (let i = start; i <= end; i++) {
    if (!finite(values[i])) {
      connected = false;
      continue;
    }
    const px = x(i).toFixed(3),
      py = y(values[i]).toFixed(3);
    path += connected ? "H" + px + "V" + py : "M" + px + " " + py + "h0";
    connected = true;
  }
  return path;
}
export function heldIndex(times, t, start, end) {
  let l = start,
    r = end;
  while (l < r) {
    const m = (l + r) >> 1;
    if (times[m] < t) l = m + 1;
    else r = m;
  }
  return l > start && times[l] - t > 1e-10 ? l - 1 : l;
}

export function createPairedPlot(root, seek, format) {
  root.className = "paired-plot";
  root.innerHTML = `<div class="pp-tools"><strong>功率时序</strong><select aria-label="曲线指标"></select>
  <select aria-label="曲线范围"><option value="all">全时段</option><option value="event">统计窗口</option><option value="peak">峰值前后 1 秒</option></select>
  <button type="button"></button></div>
  <div class="pp-legend"><span></span><span></span><span></span><b></b></div>
  <svg role="slider" tabindex="0" aria-label="执行时刻"></svg>
  <small>点击或拖动曲线同步沙盘 · 方向键逐帧定位 · 缺测处断开</small>`;
  const [metric, range] = root.querySelectorAll("select"),
    peak = root.querySelector("button"),
    svg = root.querySelector("svg"),
    clock = root.querySelector("b"),
    legend = root.querySelectorAll("span");
  let data, row, index, start, end, width, series, x, ys, cursor;
  function paint(i) {
    index = i;
    if (!cursor) return;
    const visible = i >= start && i <= end;
    cursor.style.display = visible ? "" : "none";
    if (visible) cursor.setAttribute("transform", "translate(" + x(i) + " 0)");
    const labels = ["基准", "对照", "对照 − 基准"];
    legend.forEach((el, k) => {
      const val = series.lines[k][i];
      el.textContent =
        labels[k] +
        " " +
        (k === 2 && val > 0 ? "+" : "") +
        format(val) +
        " " +
        row.unit;
      const dot = cursor.children[k + 1];
      dot.style.display = finite(val) ? "" : "none";
      if (finite(val)) dot.setAttribute("cy", ys[k](val));
    });
    clock.textContent =
      "执行 " + data.times[i] + " s" + (visible ? "" : " · 窗口外");
    svg.setAttribute("aria-valuenow", data.times[i]);
    svg.setAttribute(
      "aria-valuetext",
      [clock, ...legend].map((el) => el.textContent).join("，"),
    );
  }
  function draw() {
    width = svg.clientWidth;
    if (!data || width <= left + 32) return;
    row = data.rows[metric.selectedIndex];
    const quantity =
      row.unit === "pu"
        ? "电压"
        : row.unit === "%"
          ? "比例"
          : row.unit
            ? "功率"
            : "指标";
    root.querySelector("strong").textContent = quantity + "时序";
    range.options[2].disabled = !row.peak?.delta;
    if (range.value === "peak" && !row.peak?.delta)
      range.value = data.allOnly ? "all" : "event";
    start = range.value === "event" ? data.first : 0;
    end = range.value === "event" ? data.last : data.times.length - 1;
    if (range.value === "peak") {
      const center = data.times[row.peak.index];
      start = data.times.findIndex((t) => t >= center - 1 - 1e-10);
      end = data.times.findLastIndex((t) => t <= center + 1 + 1e-10);
    }
    const { times } = data,
      span = times[end] - times[start],
      w = width - left - 26;
    x = (i) => left + w * (span ? (times[i] - times[start]) / span : 0.5);
    series = plotSeries(row.left, row.values, start, end);
    const { lo, hi, limit } = series;
    const power = (v) => 126 - (108 * (v - lo)) / (hi - lo);
    ys = [power, power, (v) => 196 - (40 * v) / limit];
    const axis = (v) =>
      Number(v.toPrecision(hi - lo < Math.abs(hi) * 0.001 ? 7 : 4));
    const grid = (v, y) =>
      `<path d="M${left} ${y}h${w}" stroke="${v === 0 ? "#a2bac2" : "#dce7eb"}"/><text x="${left - 8}" y="${y + 4}" text-anchor="end">${axis(v)}</text>`;
    let markup =
      '<text x="6" y="76">' +
      quantity +
      '</text><text x="6" y="200" fill="#a23b64">差值</text>' +
      grid(hi, 18) +
      grid(lo, 126) +
      grid(limit, 156) +
      grid(0, 196) +
      grid(-limit, 236);
    if (!series.lines[2].slice(start, end + 1).some(finite))
      markup +=
        '<text x="' +
        (left + w / 2) +
        '" y="183" text-anchor="middle">无成对量测</text>';
    if (lo < 0 && hi > 0 && power(0) > 33 && power(0) < 111)
      markup += grid(0, power(0));
    const ticks = Math.min(end - start, Math.max(1, Math.floor(w / 95)));
    for (let k = 0; k <= ticks; k++) {
      const tick = ticks
          ? start + Math.round(((end - start) * k) / ticks)
          : start,
        px = x(tick);
      markup += `<path d="M${px} 18V236" stroke="#dee8ed" stroke-dasharray="3 4"/><text x="${px}" y="258" text-anchor="middle">${+times[tick].toFixed(3)} s</text>`;
    }
    series.lines.forEach((line, k) => {
      markup += `<path class="pp-data" fill="none" stroke="${colors[k]}" stroke-width="${k === 0 ? 3 : 2}" stroke-linecap="round" stroke-dasharray="${k === 1 ? "6 4" : "none"}" d="${stepPath(line, x, ys[k], start, end)}"/>`;
    });
    svg.innerHTML =
      markup +
      '<g><path d="M0 9V239" stroke="#293954" stroke-dasharray="4 3"/>' +
      colors.map((c) => `<circle r="4" fill="${c}" stroke="white"/>`).join("") +
      "</g>";
    cursor = svg.lastElementChild;
    peak.disabled = !row.peak?.delta;
    peak.textContent = !row.peak
      ? "窗口内无配对值"
      : peak.disabled
        ? "窗口内无差异"
        : "窗口最大绝对差 · " + times[row.peak.index] + " s";
    paint(index);
  }
  peak.onclick = () => seek(row.peak.index);
  metric.onchange = range.onchange = () => {
    draw();
    if (range.value === "peak") seek(row.peak.index);
  };
  svg.onkeydown = (e) => {
    const dest = {
      Home: start,
      End: end,
      ArrowLeft: index - 1,
      ArrowRight: index + 1,
      ArrowDown: index - 1,
      ArrowUp: index + 1,
    }[e.key];
    if (!finite(dest)) return;
    e.preventDefault();
    seek(Math.min(end, Math.max(start, dest)));
  };
  function scrub(e) {
    const ratio =
      (e.clientX - svg.getBoundingClientRect().left - left) /
      (width - left - 26);
    const t = data.times[start] + ratio * (data.times[end] - data.times[start]);
    const next = heldIndex(data.times, t, start, end);
    if (e.type === "pointerdown" || next !== index) seek(next);
  }
  svg.onpointerdown = (e) => {
    if (e.button !== 0 || !e.isPrimary) return;
    svg.setPointerCapture(e.pointerId);
    scrub(e);
  };
  svg.onpointermove = (e) => {
    if (svg.hasPointerCapture(e.pointerId)) scrub(e);
  };
  new ResizeObserver(() => {
    if (width !== svg.clientWidth) draw();
  }).observe(svg);
  return {
    load(next, i) {
      data = next;
      index = i;
      cursor = null;
      root.hidden = !data;
      if (!data) return;
      const old = metric.value;
      metric.replaceChildren(
        ...data.rows.map(
          (r) => new Option(r.unit ? r.name + " · " + r.unit : r.name, r.key),
        ),
      );
      if (data.rows.some((r) => r.key === old)) metric.value = old;
      range.options[1].hidden = !!data.allOnly;
      range.options[1].disabled = data.first < 0 || !!data.allOnly;
      if (data.allOnly && range.value === "event") range.value = "all";
      if (data.first < 0) range.value = "all";
      svg.setAttribute("aria-valuemin", data.times[0]);
      svg.setAttribute("aria-valuemax", data.times.at(-1));
      draw();
    },
    paint,
    selection: () =>
      data ? { metric: metric.value, range: range.value } : null,
    select(key, scope) {
      if (data?.rows.some((r) => r.key === key)) {
        metric.value = key;
        if (["all", "event", "peak"].includes(scope)) range.value = scope;
        draw();
      }
    },
  };
}
