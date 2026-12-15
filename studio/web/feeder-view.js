// 分站静态接线图。线路颜色表示负载率，选中时以蓝色突出。
import { stationSky } from "./zone-art.js";
import { layout } from "./scene.js";
import { landscape, painter } from "./art.js";
import { robot } from "./archipelago.js";

function voltageHalo(c, x, y, pu, scale) {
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
}

function backdrop({ extent, pos }) {
  const image = document.createElement("canvas");
  image.width = 3200;
  image.height = 2000;
  const c = image.getContext("2d");
  c.setTransform(2, 0, 0, 2, 1600, 1000);
  landscape(
    c,
    Object.values(pos).map(([x, y]) => [x / extent, y / extent]),
    extent > 2,
  );
  return image;
}

function distance(x, y, [a, b], [u, v]) {
  const dx = u - a,
    dy = v - b;
  const t = Math.max(
    0,
    Math.min(1, ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy || 1)),
  );
  return Math.hypot(x - a - t * dx, y - b - t * dy);
}

function tag(c, x, y, text, color, maxWidth = Infinity) {
  c.font = "bold 13px system-ui,sans-serif";
  const width = Math.min(maxWidth, c.measureText(text).width) + 14;
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(x - width / 2, y - 10, width, 20, 8);
  c.fill();
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillStyle = "white";
  c.fillText(text, x, y, width - 14);
  return width;
}

const roles = { Storage: ["储能", "#007969"], PVSystem: ["光伏", "#ac5806"] };
const profiles = ["住宅", "商铺", "工厂", "办公楼"];

export function createView(canvas, onPick) {
  const c = canvas.getContext("2d");
  const { device, stroke, shadow, oval } = painter(c);
  let telemetry;
  let graph, terrain, devices, ids, selected, drag, markers;
  let cx = 0,
    cy = 0,
    scale = 1,
    home = true;
  canvas.style.touchAction = "none";
  function paint() {
    if (!graph) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const { pos, leads, wires, extent } = graph;
    const ratio = Math.min(window.devicePixelRatio, 2);
    if (home) scale = Math.min(w / 1550, h / 940) / extent;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    c.scale(ratio, ratio);
    const sea = c.createLinearGradient(0, 0, 0, h);
    sea.addColorStop(0, "#def7ff");
    sea.addColorStop(1, "#91d8e6");
    c.fillStyle = sea;
    c.fillRect(0, 0, w, h);
    c.save();
    c.translate(w / 2 - cx * scale, h / 2 - cy * scale);
    c.scale(scale, scale);
    c.drawImage(
      terrain,
      -800 * extent,
      -500 * extent,
      1600 * extent,
      1000 * extent,
    );
    if (telemetry?.weather) {
      c.save();
      c.setTransform(ratio, 0, 0, ratio, 0, 0);
      stationSky(c, w, h, telemetry.weather, telemetry.weatherTime);
      c.restore();
    }
    c.lineJoin = "round";
    for (const { id, path } of [...leads, ...wires]) {
      const active = id === selected || devices[id].parents.includes(selected);
      stroke(path, "#ffffffb5", active ? 10 : 6);
      const load = telemetry?.loading?.[id.toLowerCase()];
      const color = !Number.isFinite(load)
        ? "#385771"
        : load >= 1
          ? "#ca3434"
          : load >= 0.8
            ? "#d97809"
            : "#008372";
      stroke(path, active ? "#0062e8" : color, active ? 6 : 3);
    }
    ids.forEach((id, i) => {
      const d = devices[id];
      if (d.kind === "Line") return;
      const [x, y] = pos[id];
      c.save();
      c.translate(x, y);
      if (d.kind !== "Bus" && scale < 0.35) {
        const boost = Math.min(1.65, 0.35 / scale);
        c.scale(boost, boost);
      }
      shadow(0, 0, d.kind === "Bus" ? 12 : 36, 10);
      if (id === selected) oval(0, 0, 42, 16, "#1577ff88");
      if (d.kind === "RegControl") tag(c, 0, 0, "调压", "#735a9c");
      else if (d.kind === "Generator") tag(c, 0, 0, "占位机组", "#637282");
      else
        device(
          { ...d, profile: d.profile || profiles[i % 4] },
          { powers: [[NaN]] },
          i,
        );
      c.restore();
    });
    c.restore();
    markers = [];
    const screen = ([x, y]) => [
      w / 2 + (x - cx) * scale,
      h / 2 + (y - cy) * scale,
    ];
    if (telemetry?.voltages) {
      for (const [id, pu] of telemetry.voltages) {
        if (pos[id]) voltageHalo(c, ...screen(pos[id]), pu, scale);
      }
    }
    for (const id of ids) {
      const [x, y] = screen(pos[id]);
      const role = roles[devices[id].kind];
      if (!role) continue;
      const [name, color] = telemetry?.role(id) ?? role;
      if (y < 0 || x < 0 || x > w || y > h + 50) continue;
      c.font = "bold 13px system-ui,sans-serif";
      const half = c.measureText(name).width / 2 + 9;
      const tx = Math.max(half, Math.min(w - half, x));
      const base = Math.max(90, Math.min(h - 120, y - 45 * scale - 32));
      let ty = base;
      for (let j = 0; j <= markers.length * 2; j++) {
        const candidate = base + Math.ceil(j / 2) * (j % 2 ? 65 : -65);
        if (candidate < 90 || candidate > h - 120) continue;
        if (
          !markers.some(
            (m) =>
              Math.abs(m.x - tx) < m.width / 2 + half &&
              Math.abs(m.y - candidate) < 64,
          )
        ) {
          ty = candidate;
          break;
        }
      }
      stroke(
        [
          [x, y - 23 * scale],
          [tx, ty],
        ],
        color,
        2,
        [4, 2],
      );
      robot(c, tx, ty - 20, color, 0.48, 0);
      const width = tag(c, tx, ty + 8, name, color);
      markers.push({ id, x: tx, y: ty, width });
    }
    for (const id of ids) {
      if (devices[id].kind !== "Bus" || scale < 0.39 || id === selected)
        continue;
      const [x, y] = screen(pos[id]);
      const text = id.slice(4);
      c.font = "bold 13px system-ui,sans-serif";
      const width = c.measureText(text).width + 14;
      if (
        markers.some(
          (m) =>
            Math.abs(m.x - x) < (width + m.width) / 2 &&
            y + 22 > m.y - (m.bus ? 10 : 39) &&
            y + 2 < m.y + 19,
        )
      )
        continue;
      tag(c, x, y + 12, text, "#193e57d9");
      markers.push({ id, x, y: y + 12, width, bus: true });
    }
    if (pos[selected]) {
      const [x, y] = screen(pos[selected]);
      const point = devices[selected].kind === "Line" ? y - 32 * scale : y;
      const text = telemetry
        ? selected + " · " + telemetry.detail(selected)
        : selected;
      c.font = "bold 13px system-ui,sans-serif";
      const half = Math.min(w / 2 - 2, c.measureText(text).width / 2 + 8);
      if (x >= 0 && x <= w && y >= 0 && y <= h)
        tag(
          c,
          Math.max(half, Math.min(w - half, x)),
          point + 30,
          text,
          "#135ac1",
          w - 20,
        );
    }
  }
  function fit() {
    home = true;
    cx = cy = 0;
    paint();
  }
  function focus(id) {
    if (!graph?.pos[id]) return;
    selected = id;
    [cx, cy] = graph.pos[id];
    cy -= 24;
    home = false;
    scale = Math.max(1.35, scale);
    paint();
  }
  function zoom(factor, x = 0, y = 0) {
    if (!graph) return;
    const next = Math.max(0.06, Math.min(5, scale * factor));
    home = false;
    cx += x * (1 / scale - 1 / next);
    cy += y * (1 / scale - 1 / next);
    scale = next;
    paint();
  }
  function pick(u, v) {
    const dx = u - canvas.clientWidth / 2,
      dy = v - canvas.clientHeight / 2;
    const x = cx + dx / scale,
      y = cy + dy / scale;
    const marker = markers.findLast(
      (m) =>
        Math.abs(u - m.x) < m.width / 2 &&
        v > m.y - (m.bus ? 10 : 39) &&
        v < m.y + (m.bus ? 10 : 19),
    );
    if (marker) return marker.id;
    let best = Infinity,
      hit;
    for (const id of ids) {
      const kind = devices[id].kind;
      if (kind === "Line") continue;
      const [a, b] = graph.pos[id];
      const radius = kind === "Bus" ? 16 : 35;
      const d = Math.hypot(x - a, y - b + (kind === "RegControl" ? 0 : 18));
      if (d < best && d <= Math.max(9 / scale, radius)) {
        best = d;
        hit = id;
      }
    }
    if (hit) return hit;
    for (const { id, path } of [...graph.wires, ...graph.leads]) {
      for (let i = 1; i < path.length; i++) {
        const d = distance(x, y, path[i - 1], path[i]);
        if (d < best && d * scale <= 7) {
          best = d;
          hit = id;
        }
      }
    }
    return hit;
  }
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoom(
        e.deltaY < 0 ? 1.17 : 1 / 1.17,
        e.offsetX - canvas.clientWidth / 2,
        e.offsetY - canvas.clientHeight / 2,
      );
    },
    { passive: false },
  );
  canvas.addEventListener("pointerdown", (e) => {
    if (!graph || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, cx, cy };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!graph) return;
    if (!drag) {
      const hit = pick(e.offsetX, e.offsetY);
      canvas.style.cursor = hit ? "pointer" : "grab";
      canvas.title = hit || "";
      return;
    }
    if (drag.id !== e.pointerId) return;
    const x = e.clientX - drag.x,
      y = e.clientY - drag.y;
    if (Math.hypot(x, y) < 4 && !drag.moved) return;
    drag.moved = true;
    home = false;
    cx = drag.cx - x / scale;
    cy = drag.cy - y / scale;
    paint();
  });
  canvas.addEventListener("pointercancel", () => (drag = null));
  canvas.addEventListener("pointerup", (e) => {
    if (drag?.id !== e.pointerId) return;
    const click = !drag.moved;
    drag = null;
    if (!click) return;
    const id = pick(e.offsetX, e.offsetY);
    if (id) {
      selected = id;
      paint();
      onPick(id);
    }
  });
  new ResizeObserver(paint).observe(canvas);
  return {
    open(network, catalog) {
      telemetry = null;
      devices = Object.fromEntries(
        Object.entries(catalog).filter(([, d]) => !d.unplaced),
      );
      selected = drag = null;
      graph = layout(devices, network.replace("IEEE", "") + "Bus");
      terrain = backdrop(graph);
      ids = Object.keys(graph.pos).sort(
        (a, b) => graph.pos[a][1] - graph.pos[b][1],
      );
      fit();
    },
    update(data) {
      telemetry = data;
      paint();
    },
    focus,
    fit,
    zoom,
    close() {
      graph = devices = terrain = drag = ids = markers = null;
      c.clearRect(0, 0, canvas.width, canvas.height);
    },
  };
}
