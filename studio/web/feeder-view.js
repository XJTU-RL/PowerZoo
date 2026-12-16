import { createFeederTopology } from "./feeder-topology.js";
import { drawFlows } from "./feeder-flow.js";
// 分站静态接线图。线路颜色表示负载率，选中时以蓝色突出。
import { stationSky } from "./zone-art.js";
import { layout } from "./scene.js";
import { landscape, painter } from "./art.js";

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

const markerCols = (width) => Math.max(1, Math.floor(width / 165));
const markerHeight = 60,
  markerGap = 8;

// 固定屏幕网格，每格仅容纳一个可点击标签。按实际接入点择近放置，
// 先避开设备图标，幅值或控制模式变化不影响标签位置。
export function markerSlots(anchors, w, h, top, reserved = []) {
  const gap = markerGap,
    height = markerHeight;
  const rows = Math.max(1, Math.floor((h - top) / (height + gap)));
  const cols = Math.max(markerCols(w), Math.ceil(anchors.length / rows));
  const pitch = w / cols;
  const width = Math.min(210, pitch - gap);
  const slots = [];
  for (let row = 0; row < rows; row++) {
    const y = top + height / 2 + row * (height + gap);
    for (let col = 0; col < cols; col++) {
      const x = (col + 0.5) * pitch;
      if (
        reserved.some(
          (r) =>
            x + width / 2 > r.x - 3 &&
            x - width / 2 < r.x + r.width + 3 &&
            y - height / 2 < r.y + r.height + 3 &&
            y + height / 2 > r.y - 3,
        )
      )
        continue;
      const covers = anchors.some(
        (a) =>
          Math.abs(a.x - x) < width / 2 + 12 &&
          Math.abs(a.y - y) < height / 2 + 14,
      );
      slots.push({ x, y, width, height, penalty: covers ? 130 : 0 });
    }
  }
  return anchors.map((anchor) => {
    if (!slots.length) return null;
    const cost = (s) => Math.hypot(s.x - anchor.x, s.y - anchor.y) + s.penalty;
    const best = slots.reduce((a, b) => (cost(a) <= cost(b) ? a : b));
    slots.splice(slots.indexOf(best), 1);
    return { ...anchor, ...best, point: [anchor.x, anchor.y] };
  });
}

export function createView(canvas, onPick, onCamera = () => {}) {
  const c = canvas.getContext("2d");
  const { device, stroke, shadow, oval } = painter(c);
  let telemetry,
    hover,
    originY = 0;
  const viewport = canvas.parentElement;
  const hud = viewport.querySelector(".flow-hud");
  const topology = createFeederTopology(viewport, (id) => onPick(id, true), {
    onResize: paint,
    onHover: (id) => {
      hover = id;
      paint();
    },
    brief: (id) => telemetry?.detail(id) ?? "",
  });
  canvas.addEventListener("pointerleave", () => topology.hover(null));
  const buttons = new Map();
  function clearMarkers() {
    for (const b of buttons.values()) b.remove();
    buttons.clear();
  }
  function addMarker(network, id) {
    const b = document.createElement("button");
    b.className = "unit-marker";
    b.type = "button";
    b.dataset.id = id;
    b.dataset.station = network;
    b.dataset.bus = devices[id].parents[0].replace(/^Bus\./, "");
    b.append(
      document.createElement("div"),
      document.createElement("div"),
      document.createElement("div"),
    );
    b.onpointerenter = () => topology.hover(id);
    b.onpointerleave = () => topology.hover(null);
    b.onclick = () => {
      selected = id;
      paint();
      onPick(id);
    };
    canvas.parentElement.append(b);
    buttons.set(id, b);
  }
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
    topology.select(selected);
    const camera = viewport.querySelector(".camera");
    const top = Math.max(
      viewport.closest(".comparing") ? 64 : 8,
      camera.offsetTop + camera.offsetHeight + 6,
    );
    const topo = topology.place(top);
    hud.style.top = top + "px";
    hud.style.maxWidth = Math.max(90, topo.x - 16) + "px";
    const reserved = [
      topo,
      {
        x: hud.offsetLeft,
        y: top,
        width: hud.offsetWidth,
        height: hud.offsetHeight,
      },
    ];
    const cols = markerCols(w);
    const stride = markerHeight + markerGap;
    const blocked = reserved.reduce(
      (n, r) =>
        n +
        (r.width
          ? Math.ceil(((r.width + 10) * cols) / w) *
            Math.ceil((r.height + 3) / stride)
          : 0),
      0,
    );
    // 窄屏把卡片停靠在画面下沿，不盖住中央的接线图。
    const docked = w < 710;
    const mapTop = docked
      ? Math.max(...reserved.map((r) => r.y + r.height)) + 3
      : top;
    const markerTop = docked ? mapTop + Math.ceil(w * 0.6) : top;
    const needed =
      markerTop +
      stride * Math.ceil((buttons.size + (docked ? 0 : blocked)) / cols) +
      10;
    originY = docked ? (mapTop + markerTop) / 2 : h / 2;
    viewport.style.flexBasis = needed + "px";
    viewport.style.minHeight = needed > 380 ? needed + "px" : "";
    if (h + 1 < needed) return;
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
    c.translate(w / 2 - cx * scale, originY - cy * scale);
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
      const active =
        id === hover ||
        id === selected ||
        devices[id].parents.includes(selected);
      stroke(path, "#ffffffb5", active ? 10 : 6);
      const load = telemetry?.loading?.[id.toLowerCase()];
      const color = !Number.isFinite(load)
        ? "#385771"
        : load >= 1
          ? "#ca3434"
          : load >= 0.8
            ? "#d97809"
            : "#008372";
      if (telemetry?.rows.get(id)?.closed === false) c.setLineDash([7, 7]);
      stroke(path, active ? "#0062e8" : color, active ? 6 : 3);
      c.setLineDash([]);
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
      if (id === selected || id === hover) oval(0, 0, 42, 16, "#1577ff88");
      if (d.kind === "RegControl") tag(c, 0, 0, "调压", "#735a9c");
      else if (d.kind === "Generator") tag(c, 0, 0, "占位机组", "#637282");
      else
        device(
          { ...d, profile: d.profile || profiles[i % 4] },
          { powers: [[telemetry?.rows.get(id)?.powers[0]?.[0] ?? NaN]] },
          i,
        );
      c.restore();
    });
    c.restore();
    markers = [];
    const screen = ([x, y]) => [
      w / 2 + (x - cx) * scale,
      originY + (y - cy) * scale,
    ];
    if (telemetry?.voltages) {
      for (const [id, pu] of telemetry.voltages) {
        if (pos[id]) voltageHalo(c, ...screen(pos[id]), pu, scale);
      }
    }
    drawFlows(c, [...wires, ...leads], screen, telemetry);
    const anchors = [];
    for (const [id, button] of buttons) {
      const [x, y] = screen(pos[id]);
      if (
        !home &&
        (x < 0 || y < 0 || x > w || y > (docked ? markerTop : h) + 30)
      ) {
        button.hidden = true;
        continue;
      }
      anchors.push({ id, x, y: y - Math.min(28, scale * 21) });
    }
    const slots = markerSlots(anchors, w, h, markerTop, reserved);
    for (const r of reserved)
      markers.push({ ...r, x: r.x + r.width / 2, y: r.y + r.height / 2 });
    for (const [index, anchor] of anchors.entries()) {
      const slot = slots[index];
      const button = buttons.get(anchor.id);
      button.hidden = !slot;
      if (!slot) continue;
      const { id, x, y, width, height, point } = slot;
      const [text, color] = telemetry?.role(id) ??
        roles[devices[id].kind] ?? ["机械组", "#644697"];
      const active = id === selected;
      const ink = active ? "#135ac1" : color;
      const controller = telemetry?.controller?.(id);
      const context =
        "母线 " + button.dataset.bus + (controller ? " · " + controller : "");
      const info = telemetry?.rows.get(id)?.info;
      button.firstElementChild.textContent =
        telemetry?.values === false && info ? id : text;
      button.children[1].textContent =
        telemetry?.values === false ? "" : (info ?? "");
      button.children[1].hidden = !info || !telemetry?.values;
      button.title = [text, info, context].filter(Boolean).join(" · ");
      button.lastElementChild.textContent = context;

      button.setAttribute("aria-pressed", String(active));
      Object.assign(button.style, {
        left: x - width / 2 + "px",
        top: y - height / 2 + "px",
        width: width + "px",
        height: height + "px",
        backgroundColor: ink,
        outline: active ? "2px solid #135ac1" : "",
      });
      const path = [point, [x, y]];
      if (docked && !active) c.globalAlpha = 0.48;
      stroke(path, "white", 4);
      stroke(path, ink, 2);
      c.globalAlpha = 1;
      oval(...point, 4, 4, ink);
      markers.push(slot);
    }
    function mapLabel(id, x, y, text, color) {
      c.font = "bold 13px system-ui,sans-serif";
      const width = c.measureText(text).width + 14;
      if (x - width / 2 < 1 || x + width / 2 > w || y < top + 10 || y + 10 > h)
        return;
      if (
        markers.some(
          (m) =>
            Math.abs(x - m.x) < (width + m.width) / 2 + 2 &&
            Math.abs(y - m.y) < (20 + m.height) / 2 + 2,
        )
      )
        return;
      tag(c, x, y, text, color);
      markers.push({ id, x, y, width, height: 20, bus: true });
    }
    if (telemetry?.values) {
      for (const { id, path, port = 0 } of [...wires, ...leads]) {
        if (
          buttons.has(id) ||
          devices[id].kind === "Vsource" ||
          id === selected
        )
          continue;
        const pair = telemetry.rows.get(id)?.powers[port];
        const rate = telemetry.loading?.[id.toLowerCase()];
        const parts = [];
        if (Number.isFinite(pair?.[0])) parts.push(pair[0].toFixed(1) + " kW");
        if (Number.isFinite(pair?.[1]))
          parts.push(pair[1].toFixed(1) + " kvar");
        if (Number.isFinite(rate)) parts.push((rate * 100).toFixed(1) + "%");
        if (!parts.length) continue;
        const [x, y] = screen(path[1]);
        mapLabel(id, x, y - 12, parts.join(" · "), "#193e57eb");
      }
    }
    for (const id of ids) {
      const pu = telemetry?.voltages?.get(id);
      if (
        devices[id].kind !== "Bus" ||
        (scale < 0.39 && !Number.isFinite(pu)) ||
        id === selected
      )
        continue;
      const [x, y] = screen(pos[id]);
      const measured = telemetry?.values && Number.isFinite(pu);
      mapLabel(
        id,
        x,
        y + 12,
        id.slice(4) + (measured ? " · " + pu.toFixed(4) + " pu" : ""),
        measured ? "#066558e6" : "#193e57d9",
      );
    }
    if (pos[selected] && !buttons.has(selected)) {
      const [x, y] = screen(pos[selected]);
      const point = devices[selected].kind === "Line" ? y - 32 * scale : y;
      const text = telemetry
        ? selected + " · " + telemetry.detail(selected).split(" · 端口 2")[0]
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
  function sendCamera() {
    onCamera({ cx, cy, scale, home });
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
    sendCamera();
  }
  function pick(u, v) {
    const dx = u - canvas.clientWidth / 2,
      dy = v - originY;
    const x = cx + dx / scale,
      y = cy + dy / scale;
    const marker = markers.findLast(
      (m) => m.bus && Math.abs(u - m.x) < m.width / 2 && Math.abs(v - m.y) < 10,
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
        e.offsetY - originY,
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
      topology.hover(hit);
      canvas.title = hit ? hit + " · " + (telemetry?.detail(hit) ?? "") : "";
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
    sendCamera();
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
  const observer = new ResizeObserver(paint);
  observer.observe(canvas);
  return {
    open(network, catalog) {
      clearMarkers();
      telemetry = null;
      devices = Object.fromEntries(
        Object.entries(catalog).filter(([, d]) => !d.unplaced),
      );
      selected = hover = drag = null;
      topology.open(network, devices);
      graph = layout(devices, network.replace("IEEE", "") + "Bus");
      terrain = backdrop(graph);
      ids = Object.keys(graph.pos).sort(
        (a, b) => graph.pos[a][1] - graph.pos[b][1],
      );
      for (const id of ids)
        if (roles[devices[id].kind] || devices[id].groupMarker)
          addMarker(network, id);
      fit();
    },
    update(data) {
      telemetry = data;
      topology.measure(data);
      paint();
    },
    select(id) {
      selected = id;
      paint();
    },
    camera(state) {
      ({ cx, cy, scale, home } = state);
      paint();
    },
    snapshot() {
      return { cx, cy, scale, home };
    },
    destroy() {
      topology.destroy();
      observer.disconnect();
      clearMarkers();
    },
    focus,
    fit() {
      fit();
      sendCamera();
    },
    zoom,
    close() {
      topology.close();
      clearMarkers();
      canvas.parentElement.style.minHeight = "";
      graph = devices = terrain = drag = ids = markers = null;
      c.clearRect(0, 0, canvas.width, canvas.height);
    },
  };
}
