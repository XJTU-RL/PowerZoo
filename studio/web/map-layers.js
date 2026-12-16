// 两种沙盘共用局部坐标。调用者决定地图比例、时钟和图层开关。
export function nearest([x, y], [a, b], [u, v]) {
  const dx = u - a,
    dy = v - b;
  const phase = Math.max(
    0,
    Math.min(1, ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy || 1)),
  );
  return Math.hypot(x - a - phase * dx, y - b - phase * dy);
}
export function pickBranch(point, edges, radius) {
  let id,
    best = Infinity;
  for (const edge of edges) {
    for (let i = 1; i < edge.path.length; i++) {
      const d = nearest(point, edge.path[i - 1], edge.path[i]);
      if (d <= radius && d < best) {
        best = d;
        id = edge.id;
      }
    }
  }
  return id;
}

export function voltageHalo(c, x, y, pu, scale, world = false) {
  if (!Number.isFinite(pu) || !Number.isFinite(scale) || scale <= 0) return;
  c.save();
  c.translate(x, y);
  if (world) c.scale(1 / scale, 1 / scale);
  x = y = 0;
  const deviation = Math.min(1, Math.abs(pu - 1) / 0.05);
  const target = pu < 1 ? [34, 96, 239] : [228, 51, 30];
  const rgb = [12, 170, 101]
    .map((v, i) => Math.round(v + (target[i] - v) * deviation))
    .join(",");
  const r = Math.max(14, Math.min(36, scale * 54));
  const glow = c.createRadialGradient(x, y, 0, x, y, r);
  glow.addColorStop(0, "rgba(" + rgb + ",0.88)");
  glow.addColorStop(1, "rgba(" + rgb + ",0)");
  c.fillStyle = glow;
  c.fillRect(x - r, y - r, r * 2, r * 2);
  c.beginPath();
  c.arc(x, y, 5, 0, Math.PI * 2);
  c.fillStyle = "rgb(" + rgb + ")";
  c.fill();
  c.lineWidth = 1.5;
  c.strokeStyle = "white";
  c.stroke();
  c.restore();
}

// 正值按路径从母线流入元件。断开、停用或缺少端口时无方向。
export function activePower(row, port = 0) {
  const kw = row?.powers?.[port]?.[0];
  return row?.closed !== false && row?.enabled !== false && Number.isFinite(kw)
    ? kw
    : null;
}

export function direction(path, p, phase) {
  if (
    !Number.isFinite(p) ||
    p === 0 ||
    !Number.isFinite(phase) ||
    phase < 0 ||
    phase > 1
  )
    return null;
  let length = 0;
  for (let i = 1; i < path.length; i++)
    length += Math.hypot(
      path[i][0] - path[i - 1][0],
      path[i][1] - path[i - 1][1],
    );
  let remaining = length * (p > 0 ? phase : 1 - phase);
  for (let i = 1; i < path.length; i++) {
    const [a, b] = path[i - 1],
      dx = path[i][0] - a,
      dy = path[i][1] - b,
      len = Math.hypot(dx, dy);
    if (len && remaining <= len + 1e-10)
      return [
        a + (dx * remaining) / len,
        b + (dy * remaining) / len,
        Math.atan2(dy, dx) + (p < 0 ? Math.PI : 0),
      ];
    remaining -= len;
  }
  return null;
}

export function flowArrow(c, path, p, phase, ink, scale = 1) {
  const arrow = direction(path, p, phase);
  if (!arrow) return;
  c.save();
  c.translate(arrow[0], arrow[1]);
  c.rotate(arrow[2]);
  if (scale !== 1) c.scale(scale, scale);
  c.beginPath();
  c.moveTo(-6, -5);
  c.lineTo(3, 0);
  c.lineTo(-6, 5);
  c.lineCap = "round";
  c.lineWidth = 6;
  c.strokeStyle = "#163958";
  c.stroke();
  c.lineWidth = 3;
  c.strokeStyle = ink;
  c.stroke();
  c.restore();
}

export function drawFlows(c, edges, screen, data) {
  if (!data?.flow) return;
  const phase = 0.27 + 0.46 * (((data.time ?? 0) * 1.2) % 1);
  for (const { id, path, port } of edges) {
    const p = activePower(data.rows.get(id), port);
    if (p)
      flowArrow(c, path.map(screen), p, phase, p > 0 ? "#ffcf53" : "#76ffdf");
  }
}
