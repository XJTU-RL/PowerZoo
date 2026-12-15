// 风向采用气象来向。画面上方为北，旗尾与云影朝下风侧。
const valid = Number.isFinite;
const rad = Math.PI / 180;
const motion =
  typeof matchMedia === "function"
    ? matchMedia("(prefers-reduced-motion: reduce)")
    : null;

function circle(c, x, y, r, color) {
  c.beginPath();
  c.arc(x, y, r, 0, 2 * Math.PI);
  c.fillStyle = color;
  c.fill();
}
function cloud(c, x, y) {
  c.save();
  c.translate(x, y);
  for (const [dy, color] of [
    [2, "#84afc9"],
    [0, "#fff"],
  ]) {
    circle(c, -8, dy, 6, color);
    circle(c, 0, dy - 3, 9, color);
    circle(c, 9, dy, 6, color);
    c.fillRect(-8, dy, 17, 6);
  }
  c.restore();
}

function capsule(c, x, y, w, t) {
  if (!w) return;
  const {
    wind_mps: s,
    wind_deg: d,
    cloud_pct: k,
    temp_c: temp,
    poa_wm2: sun,
  } = w;
  if (![s, d, k, temp, sun].some(valid)) return;
  c.save();
  c.translate(x, y);
  c.beginPath();
  c.roundRect(-116, -22, 232, 44, 22);
  c.fillStyle = "#f9fdffef";
  c.fill();
  c.strokeStyle = "#b2d8ec";
  c.lineWidth = 1.5;
  c.stroke();
  c.lineCap = "round";
  if (valid(sun) && sun > 0) {
    c.save();
    c.translate(-94, -4);
    c.strokeStyle = "#f3a41c";
    c.lineWidth = 2;
    for (let i = 0; i < 8; i++) {
      c.rotate(Math.PI / 4);
      c.beginPath();
      c.moveTo(10, 0);
      c.lineTo(13, 0);
      c.stroke();
    }
    circle(c, 0, 0, 8, "#ffbd2f");
    circle(c, -2, -2, 5, "#ffdb5b");
    c.restore();
  }
  if (valid(k) && k > 0) {
    const drift =
      valid(s) && valid(d) && s > 0
        ? Math.sin(t * 1.6) * 3 * Math.sin(d * rad)
        : 0;
    cloud(c, -89 + drift, 6);
  }
  c.textAlign = "left";
  c.textBaseline = "middle";
  c.font = "bold 15px system-ui";
  c.fillStyle = "#164365";
  if (valid(temp)) c.fillText(temp.toFixed(1) + "°C", -68, -9, 62);
  if (valid(k)) c.fillText("云 " + Math.round(k) + "%", -68, 9, 62);
  if (valid(s)) {
    c.save();
    c.translate(12, -4);
    c.fillStyle = "#7194aa";
    c.fillRect(-2, 0, 4, 18);
    c.rotate(motion?.matches ? 0 : t * Math.min(5, s * 0.48));
    for (let i = 0; i < 3; i++) {
      c.rotate((2 * Math.PI) / 3);
      c.beginPath();
      c.moveTo(0, 0);
      c.quadraticCurveTo(-7, -10, 0, -15);
      c.lineTo(2, -5);
      c.closePath();
      c.fillStyle = "#078879";
      c.fill();
    }
    circle(c, 0, 0, 3, "#ffb134");
    c.restore();
    c.fillStyle = "#164365";
    c.fillText(s.toFixed(1) + " m/s", 37, -9, 71);
  }
  if (valid(d) && (!valid(s) || s > 0)) {
    c.save();
    c.translate(44, 9);
    c.rotate(d * rad);
    c.fillStyle = "#d96428";
    c.fillRect(-1, -7, 2, 14);
    c.beginPath();
    c.moveTo(1, -6);
    c.lineTo(7, 5);
    c.lineTo(1, 2);
    c.fill();
    c.restore();
    c.fillStyle = "#164365";
    c.fillText((Math.round(d) % 360) + "°", 57, 9, 48);
  }
  c.restore();
}

export function drawZone(c, x, y, sample, time) {
  capsule(
    c,
    x + (x === 540 ? 150 : 0),
    y - (x === 540 ? 159 : 178),
    sample,
    motion?.matches ? 0 : time,
  );
}

// 在设备与文字之前绘制，避免天气盖住电气图层。
export function stationSky(c, width, height, w, time) {
  if (!w) return;
  const t = motion?.matches ? 0 : time;
  c.save();
  if (valid(w.cloud_pct) && w.cloud_pct > 0) {
    const speed = valid(w.wind_mps) && valid(w.wind_deg) ? w.wind_mps : 0;
    const angle = speed ? w.wind_deg * rad : 0;
    c.fillStyle = "rgba(41,73,131," + w.cloud_pct * 0.0012 + ")";
    c.fillRect(0, 0, width, height);
    for (let i = 0; i < 5; i++) {
      const wrap = (p, n) => (((p % n) + n) % n) - 130;
      const x = wrap(i * 331 + 183 - t * speed * Math.sin(angle), width + 260);
      const y = wrap(i * 179 + 205 + t * speed * Math.cos(angle), height + 260);
      const shade = c.createRadialGradient(x, y, 0, x, y, 130);
      shade.addColorStop(0, "rgba(24,62,128," + w.cloud_pct * 0.002 + ")");
      shade.addColorStop(1, "rgba(24,62,128,0)");
      c.fillStyle = shade;
      c.fillRect(x - 130, y - 130, 260, 260);
    }
  }
  capsule(c, width - 129, width > 710 ? 34 : height - 32, w, t);
  c.restore();
}
