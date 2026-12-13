// 不使用设备名称推断位置。邻接只参与布置，原始支路与端口全部保留。
export function automaticBuses(entries) {
  const ids = entries
    .filter(([, d]) => d.kind === "Bus")
    .map(([id]) => id)
    .sort();
  const index = new Map(ids.map((id, i) => [id, i]));
  const edges = ids.map(() => new Set());
  for (const [, d] of entries) {
    if (!["Line", "Transformer"].includes(d.kind)) continue;
    const [a, ...others] = d.parents.map((id) => index.get(id));
    for (const b of others) {
      if (a == null || b == null || a === b) continue;
      edges[a].add(b);
      edges[b].add(a);
    }
  }
  function distances(i) {
    const dist = ids.map(() => Infinity),
      q = [i];
    dist[i] = 0;
    for (const a of q)
      for (const b of edges[a])
        if (!Number.isFinite(dist[b])) {
          dist[b] = dist[a] + 1;
          q.push(b);
        }
    return dist;
  }
  const hops = ids.map((_, i) => distances(i));
  const source = entries.find(([, d]) => d.kind === "Vsource")?.[1].parents[0];
  const root = index.get(source) ?? 0;
  // 固定初始相位和迭代顺序，按图距离做应力松弛。不同连通分量保持间距。
  const points = ids.map((_, i) => [
    (hops[root][i] === Infinity ? -2 : hops[root][i]) * 90 + 20 * Math.cos(2.4 * i),
    Math.sin(i * 2.4) * 140,
  ]);
  for (let pass = 0; pass < 110; pass++) {
    const rate = 0.38 * (1 - pass / 115);
    for (let i = 0; i < ids.length; i++)
      for (let j = 0; j < i; j++) {
        const a = points[i],
          b = points[j],
          dx = b[0] - a[0],
          dy = b[1] - a[1];
        const distance = Math.hypot(dx, dy) || 0.0001;
        const n = hops[i][j];
        const pull = Number.isFinite(n) ? (rate * (distance - 135 * n ** 0.81)) / (n * n) : 0;
        const force = (distance < 126 ? rate * (distance - 126) : pull) / distance;
        a[0] += dx * force;
        a[1] += dy * force;
        b[0] -= dx * force;
        b[1] -= dy * force;
      }
  }
  const normalize = (axis) => {
    const v = points.map((p) => p[axis]),
      min = Math.min(...v),
      max = Math.max(...v);
    return (x) => (max > min ? (2 * (x - min)) / (max - min) - 1 : 0);
  };
  const sx = normalize(0),
    sy = normalize(1),
    pos = {};
  for (const [i, id] of ids.entries()) {
    const x = sx(points[i][0]),
      y = sy(points[i][1]);
    const center = [x * 1730 * (1 - 0.21 * y * y), y * 937 * (1 - 0.23 * x * x)];
    let p = center;
    for (let k = 1; Object.values(pos).some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 104); k++) {
      p = [
        center[0] + 78 * Math.sqrt(k) * Math.cos(k * 2.4),
        center[1] + 78 * Math.sqrt(k) * Math.sin(k * 2.4),
      ];
    }
    pos[id] = p;
  }
  return pos;
}
