import { project } from "./art.js";

// 仅采样已提交帧。窗灯强度由实际流入有功相对铭牌的比值驱动。
export function lightAt(frame) {
  const w = frame.weather;
  if (!w?.settings.cycle) return { night: 0, twilight: 0 };
  const { sunrise = 6, sunset = 18 } = w.settings;
  const day = sunset - sunrise;
  const since = (w.hour - sunrise + 24) % 24;
  const elevation =
    since <= day
      ? Math.sin((since * Math.PI) / day)
      : -Math.sin(((since - day) * Math.PI) / (24 - day));
  return {
    night: Math.max(0, Math.min(1, 0.5 - 1.65 * elevation)),
    twilight: Math.max(0, 1 - 2.8 * Math.abs(elevation)),
  };
}

const windows = {
  工厂: [-19, -8, 3, 14].map((x) => [x, 18, 14, 7, 6]),
  办公楼: [4, 15, 26, 37].flatMap((z) => [-12, -4, 4, 12].map((x) => [x, 13, z + 1, 5, 6])),
  商铺: [-12, 0, 12].map((x) => [x, 15, 6, 9, 9]),
  住宅: [
    [-11, 15, 10, 7, 5],
    [10, 15, 10, 7, 5],
  ],
};
export function illuminate(c, light, loads) {
  const { night, twilight } = light;
  if (!night && !twilight) return;
  c.save();
  c.save();
  c.resetTransform();
  c.fillStyle = "rgba(14,29,82," + night * 0.53 + ")";
  c.fillRect(0, 0, c.canvas.width, c.canvas.height);
  const g = c.createLinearGradient(0, 0, c.canvas.width, 0);
  g.addColorStop(0, "rgba(255,147,81," + twilight * 0.38 + ")");
  g.addColorStop(1, "rgba(116,62,151," + twilight * 0.16 + ")");
  c.fillStyle = g;
  c.fillRect(0, 0, c.canvas.width, c.canvas.height);
  c.restore();
  for (const { x, y, d, row } of loads) {
    const ratio = row.powers?.[0][0] / d.kw;
    if (!(ratio > 0)) continue;
    c.save();
    c.translate(x, y);
    c.globalAlpha = (night * 0.93 + twilight * 0.27) * Math.min(1, Math.sqrt(ratio));
    const glow = c.createRadialGradient(4, 0, 0, 4, 0, 34);
    glow.addColorStop(0, "#ffcd66ba");
    glow.addColorStop(1, "#ffb44900");
    c.fillStyle = glow;
    c.fillRect(-30, -34, 68, 68);
    c.fillStyle = "#fff2a0";
    c.shadowColor = "#ffbc41";
    c.shadowBlur = 6;
    const panes = windows[d.profile] || [];
    panes.slice(0, Math.ceil(panes.length * ratio)).forEach(([a, b, z, w, h]) => {
      c.beginPath();
      c.moveTo(...project(a - w / 2, b, z));
      c.lineTo(...project(a + w / 2, b, z));
      c.lineTo(...project(a + w / 2, b, z + h));
      c.lineTo(...project(a - w / 2, b, z + h));
      c.fill();
    });
    c.restore();
  }
  c.restore();
}
