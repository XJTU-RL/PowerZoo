// 来源与质量由提供者声明。仅在逐行标记和序列类型一致时使用该类型。
const kinds = new Map([
  ["observed", { label: "实测", color: "#077768" }],
  ["synthetic", { label: "合成", color: "#5861af" }],
  ["forecast", { label: "预报", color: "#206ca7" }],
  ["reanalysis", { label: "再分析", color: "#854895" }],
]);
const imputed = { label: "填补", color: "#b64b0f" };
const unknown = { label: "未知", color: "#65707a" };

function sampleMarkers(series) {
  const kind = kinds.get(series.kind) ?? unknown;
  const column = series.columns.indexOf("quality");
  return series.samples.map((row) => {
    if (row[column] === "imputed") return imputed;
    return row[column] === series.kind ? kind : unknown;
  });
}

function qualityTrack(ctx, legend, series, index, x) {
  const markers = sampleMarkers(series);
  const end = markers.length - 1;
  const counts = new Map();
  const ranges = document.createElement("details");
  const summary = document.createElement("summary");
  ranges.append(summary);

  // 左端样本覆盖 [i, i+1)，终点只预览。相邻同色区间合并，以免出现像素缝隙。
  for (let i = 0; i < end; ) {
    const marker = markers[i];
    let next = i + 1;
    while (next < end && markers[next] === marker) next++;
    ctx.fillStyle = marker.color;
    ctx.fillRect(Math.round(x(i)), 134, Math.round(x(next)) - Math.round(x(i)), 12);
    counts.set(marker, (counts.get(marker) ?? 0) + next - i);
    const line = document.createElement("div");
    line.textContent = `+${i} 至 +${next} h · ${marker.label}`;
    ranges.append(line);
    i = next;
  }
  ranges.append(`+${end} h · 终点预览 · ${markers[end].label}`);
  const position = index === end ? "终点预览" : "当前";
  summary.textContent = markers[index]
    ? `时段明细 · ${position} +${index} h · ${markers[index].label}`
    : "时段明细 · 当前时刻超出图示范围";

  const source = document.createElement("small");
  const declared = kinds.has(series.kind) ? series.kind : "未知";
  source.textContent = `来源声明 · ${declared} · ${series.site} · ${series.source}`;
  const start = document.createElement("small");
  start.textContent = `起点 · ${series.start}`;
  legend.replaceChildren();
  for (const [marker, hours] of counts) {
    const key = document.createElement("span");
    key.style.color = marker.color;
    key.textContent = `■ ${marker.label} ${hours} h`;
    legend.append(key);
  }
  legend.append(ranges, source, start);
}

// 使用已落盘或由服务端物化的环境输入。曲线绘制不调用求解器。
export function weatherPlot(canvas, series, index, legend) {
  const ctx = canvas.getContext("2d");
  const samples = series.samples;
  const end = samples.length - 1;
  const x = (i) => 12 + (554 * i) / end;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  qualityTrack(ctx, legend, series, index, x);
  ctx.lineWidth = 1;
  ctx.font = "19px sans-serif";
  ctx.fillStyle = "#496275";
  for (const h of new Set([0, Math.floor(end / 2), end])) {
    ctx.textAlign = h === 0 ? "left" : h === end ? "right" : "center";
    ctx.fillText("+" + h + " h", x(h), 170);
  }
  for (const offset of [12, 67, 122]) {
    ctx.fillStyle = "#c2d7db";
    ctx.fillRect(12, offset, 554, 1);
  }
  if (samples[index]) {
    ctx.fillStyle = "#466884";
    ctx.fillRect(x(index) - 1, 6, 2, 124);
  }
  for (const [name, top, color] of [
    ["poa_w_m2", 1200, "#db7906"],
    ["wind_m_s", 35, "#087e8d"],
  ]) {
    const col = series.columns.indexOf(name);
    ctx.beginPath();
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = 4;
    ctx.lineJoin = "round";
    samples.forEach((r, i) => ctx.lineTo(x(i), 122 - (110 * r[col]) / top));
    ctx.stroke();
    if (samples[index]) {
      ctx.beginPath();
      ctx.arc(x(index), 122 - (110 * samples[index][col]) / top, 6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
