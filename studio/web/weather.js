// 使用已落盘或由服务端物化的环境输入。曲线绘制不调用求解器。
export function weatherPlot(canvas, series, index) {
  const ctx = canvas.getContext("2d");
  const samples = series.samples;
  const x = (i) => 12 + (554 * i) / (samples.length - 1);
  ctx.lineWidth = 1;
  ctx.font = "19px sans-serif";
  ctx.fillStyle = "#496275";
  for (const h of [0, Math.floor((samples.length - 1) / 2), samples.length - 1]) {
    ctx.textAlign = h === 0 ? "left" : h === samples.length - 1 ? "right" : "center";
    ctx.fillText("+" + h + " h", x(h), 155);
  }
  for (const offset of [12, 67, 122]) {
    ctx.fillStyle = "#c2d7db";
    ctx.fillRect(12, offset, 554, 1);
  }
  if (index < samples.length) {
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
    if (index < samples.length) {
      ctx.beginPath();
      ctx.arc(x(index), 122 - (110 * samples[index][col]) / top, 6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
