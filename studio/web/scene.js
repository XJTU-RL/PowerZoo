import { lightAt, illuminate } from "./lighting.js";
import { automaticBuses } from "./topology.js";
import { busAlert, measure, phases } from "./analysis.js";
import { painter, landscape } from "./art.js";

const distance = ([a, b], [x, y]) => Math.hypot(x - a, y - b);
const add = ([x, y], [u, v]) => [x + u, y + v];
const mix = ([x, y], [u, v], t) => [x + (u - x) * t, y + (v - y) * t];
const kindColor = { normal: "#007e87", heavy: "#dc8300", over: "#dc4441", unknown: "#687589" };
export { phases };
export const names = {
  Bus: "母线",
  Load: "负荷",
  Transformer: "变压器",
  Line: "线路",
  RegControl: "调压器",
  Storage: "储能",
  Vsource: "电源",
  Capacitor: "电容器",
  Generator: "示例风机",
  SVG: "SVG",
  VariableLoad: "可变负荷",
  PVSystem: "光伏阵列",
};
const SVG_COLOR = "#594597";
// 只改变画法，保留原生 kind、ID、接线和可编辑能力。
export function displayKind(id, d) {
  if (d.device_type === "svg" && ["Generator", "Load"].includes(d.kind)) return "SVG";
  if (d.device_type === "variable_load" && d.kind === "Load") return "VariableLoad";
  return d.kind;
}
// 端口 1 流入为正；SVG 显示实际无功注入（流出为发出，流入为吸收）。
export function deviceStatus(kind, d, row) {
  if (kind !== "SVG") return;
  if (d.enabled === false || row?.enabled === false) return { text: "停用" };
  if (row?.closed === false) return { text: "断开" };
  const input = row?.powers?.[0]?.[1];
  if (!Number.isFinite(input)) return { text: "未知" };
  const raw = -input;
  const value = Math.abs(raw) < 1e-4 ? 0 : raw;
  if (value === 0) return { value: 0, text: "0 kvar" };
  const amount = Number(Math.abs(value).toPrecision(4));
  const direction = value > 0 ? "发出 " : "吸收 ";
  return { value, text: direction + amount + " kvar" };
}
export function category(row, threshold) {
  if (!row.closed || row.loading_pu == null) return "unknown";
  if (row.loading_pu > 1) return "over";
  return row.loading_pu >= threshold ? "heavy" : "normal";
}
// 仅作为 13Bus 的街区布置，接线和对象始终由编译清单生成。
const lots = {
  sourcebus: [[-98, 3]],
  646: [[-71, 10]],
  645: [[-76, 29]],
  670: [
    [103, -39],
    [174, 6],
    [87, 31],
  ],
  671: [[-108, 37]],
  692: [[12, 87]],
  633: [[44, 115]],
  634: [
    [-79, -80],
    [10, -96],
    [82, -47],
  ],
  675: [
    [-103, 51],
    [-28, 83],
    [58, 14],
    [55, -73],
  ],
  611: [
    [-98, -31],
    [-21, 68],
  ],
  652: [[-88, -12]],
  680: [
    [101, 5],
    [193, -12],
  ],
};
// 从 IEEE34_BusXY 对照各母线后为细长主干折行，坐标仅影响布景。
const district = {
  sourcebus: [-798, -274],
  800: [-785, -105],
  802: [-961, 0],
  806: [-975, 172],
  808: [-786, 239],
  810: [-727, 396],
  812: [-645, 144],
  814: [-553, 17],
  "814r": [-493, -133],
  850: [-406, -234],
  816: [-223, -156],
  818: [-323, -306],
  820: [-466, -426],
  822: [-646, -444],
  824: [-302, 25],
  826: [-493, 145],
  828: [-353, 228],
  830: [-341, 425],
  854: [-146, 465],
  856: [-35, 571],
  852: [-81, 304],
  "852r": [-65, 148],
  832: [88, 24],
  888: [60, -164],
  890: [-83, -300],
  858: [285, 197],
  864: [125, 367],
  834: [535, 20],
  842: [473, -164],
  844: [650, -312],
  846: [818, -199],
  848: [984, -87],
  860: [727, 151],
  836: [958, 102],
  840: [1085, 224],
  862: [824, 325],
  838: [615, 428],
};
const landmarks = {
  "Vsource.source": [-891, -199],
  "Storage.batt1": [-72, -412],
  "Storage.batt2": [205, -15],
  "Generator.wind": [-188, -372],
  "PVSystem.solar": [590, -451],
  "Capacitor.c844": [696, -211],
  "Capacitor.c848": [1060, -27],
  "Load.s844": [767, -317],
  "Load.s890": [-197, -230],
};

// 在接入母线附近找空地，优先避开主干、杆塔、既有建筑及水面。
function placeLot(origin, pos, wires, extent) {
  let best,
    score = -Infinity;
  const points = Object.values(pos);
  for (const radius of [78, 108, 142, 173]) {
    for (let i = 0; i < 24; i++) {
      const p = add(origin, [
        radius * Math.cos((i * Math.PI) / 12),
        radius * Math.sin((i * Math.PI) / 12),
      ]);
      const [x, y] = p;
      const space = Math.min(86, ...points.map((q) => distance(p, q)));
      const center = add(p, [0, -21]);
      const wireGap = Math.min(
        55,
        ...wires.map(({ path: [a, b, c] }) =>
          Math.min(nearest(center, a, b), nearest(center, b, c)),
        ),
      );
      const u = x / extent,
        v = y / extent;
      const outside =
        extent > 2
          ? Math.hypot(u / 620, v / 348) > 1
          : Math.hypot(u / 655, v / 360) > 1 || (u > 28 && u < 351 && v < -122 && v > -309);
      const cost =
        space + wireGap * 0.7 - radius * 0.36 - (outside ? 180 : 0) - Math.max(0, 62 - space) * 3;
      if (cost > score) {
        score = cost;
        best = p;
      }
    }
  }
  return best;
}

export function layout(devices, network = "13Bus") {
  const large = network === "34Bus",
    dense = !["13Bus", "34Bus"].includes(network);
  const extent = dense ? 3.25 : large ? 1.65 : 1;
  const entries = Object.entries(devices),
    pos = dense ? automaticBuses(entries) : {},
    wires = [],
    leads = [],
    used = {};
  const buses = entries.filter(([, d]) => d.kind === "Bus");
  function axis(index, ranks) {
    const values = [...new Set(buses.filter(([, d]) => d.xy).map(([, d]) => d.xy[index]))].sort(
      (a, b) => a - b,
    );
    return (value) => ranks[values.indexOf(value)];
  }
  const east = axis(0, [-485, -255, -25, 158, 349, 524]),
    south = axis(1, [324, 204, 93, -12, -108, -225, -308]);
  const free = (p) => !Object.values(pos).some((q) => distance(p, q) < 54);
  for (const [id, d] of buses) {
    if (pos[id]) continue;
    if (large && district[id.slice(4)]) {
      pos[id] = district[id.slice(4)];
      continue;
    }
    if (!d.xy) continue;
    const x = east(d.xy[0]),
      y = south(d.xy[1]),
      p = [x + y * 0.51, y - x * 0.145];
    if (Number.isFinite(p[0]) && free(p)) pos[id] = p;
  }
  for (const [id] of buses) {
    if (pos[id]) continue;
    const neighbor = entries.find(
      ([, d]) => d.parents?.includes(id) && d.parents.some((k) => pos[k]),
    );
    const from = neighbor?.[1].parents.find((k) => pos[k]);
    for (let i = 1; !pos[id]; i++) {
      const r = 98 * Math.sqrt(i),
        a = i * 2.4;
      const p = add(pos[from] || [0, 0], [Math.cos(a) * r, Math.sin(a) * r]);
      if (free(p)) pos[id] = p;
    }
  }
  const pairSeen = {};
  const branches = ([k, d]) =>
    Number(d.kind === "Transformer" || d.kind === "Line") * 2 + Number(large && !!landmarks[k]);
  for (const [id, d] of entries.sort((a, b) => branches(b) - branches(a))) {
    if (d.kind === "Bus" || d.kind === "RegControl") continue;
    const [parent, other] = d.parents;
    const a = pos[parent],
      b = pos[other];
    if (d.kind === "Transformer" || d.kind === "Line") {
      const offset = d.link ? (d.nodes[0] - 2) * 42 : 0;
      let shift = [offset + (d.link ? 21 : 0), 0];
      if (d.kind === "Line" && !d.link && d.parents.length === 2) {
        const pairKey = [parent, other].sort().join("|");
        const slot = pairSeen[pairKey] || 0;
        pairSeen[pairKey] = slot + 1;
        if (slot > 0) {
          const dx = b[0] - a[0],
            dy = b[1] - a[1],
            len = Math.hypot(dx, dy);
          const nx = len > 1e-6 ? -dy / len : 0,
            ny = len > 1e-6 ? dx / len : 1;
          const mag = (slot % 2 === 1 ? 1 : -1) * Math.ceil(slot / 2) * 28;
          shift = [nx * mag, ny * mag];
        }
      }
      const mid = add(mix(a, b, 0.5), shift);
      pos[id] = mid;
      const path = [
        add(a, [0, -42]),
        add(mid, [0, d.kind === "Transformer" || d.switch ? -14 : -32]),
        add(b, [0, -42]),
      ];
      if (d.parents.length > 2) {
        d.parents.forEach((bus, port) => {
          const start = add(pos[bus], [0, -42]);
          wires.push({ id, port, path: [start, mix(start, path[1], 0.5), path[1]] });
        });
      } else wires.push({ id, path });
      if (d.link) pos[d.link] = add(mid, [0, -51]);
    } else {
      const i = used[parent] || 0;
      used[parent] = i + 1;
      const shift = !large && !dense && lots[parent.slice(4)]?.[i];
      const landmark = large && landmarks[id];
      pos[id] = landmark || (shift ? add(a, shift) : placeLot(a, pos, wires, extent));
      leads.push({ id, path: [add(a, [0, -40]), add(pos[id], [0, -20])] });
    }
  }
  return { pos, wires, leads, extent };
}

function label(c, [x, y], text, bg, ink = "white", size = 13) {
  c.font = "bold " + size + "px 'Segoe UI','Microsoft YaHei',sans-serif";
  const w = c.measureText(text).width + 15;
  c.fillStyle = bg;
  c.beginPath();
  c.roundRect(x - w / 2, y - 11, w, 22, 7);
  c.fill();
  c.fillStyle = ink;
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillText(text, x, y + 0.4);
}
function nearest(p, a, b) {
  const dx = b[0] - a[0],
    dy = b[1] - a[1];
  const t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy);
  return distance(p, mix(a, b, Math.min(1, Math.max(0, t))));
}
function segment(path, t) {
  const i = t < 0.5 ? 0 : 1;
  const [a, b] = path.slice(i, i + 2);
  return [...mix(a, b, t * 2 - i), Math.atan2(b[1] - a[1], b[0] - a[0])];
}

// 天气只改变布景与粒子，不触发物理解算。
function atmosphere(c, clock, w, extent) {
  c.save();
  c.scale(extent, extent);
  const { oval, stroke } = painter(c);
  const cloudiness = (w.cloud ?? 0) / 100;
  const angle = ((w.direction ?? 270) * Math.PI) / 180;
  const dx = -Math.sin(angle),
    dy = Math.cos(angle);
  const breeze = clock * w.speed;
  for (const [x, y, k] of [
    [-574, -244, 1.2],
    [509, 316, 0.86],
    [522, -293, 0.65],
    [-700, 163, 0.8],
  ]) {
    c.save();
    const drift = ((breeze * 1.4 + Math.abs(y)) % 130) - 65;
    c.translate(x + dx * drift, y + dy * drift);
    c.scale(k, k);
    c.globalAlpha = 0.13 + 0.85 * cloudiness;
    oval(-6, 10, 49, 8, "#639cab39");
    oval(5, 0, 48, 11, w.rain ? "#9bb8d7" : "#eefcff");
    for (const [u, v, r] of [
      [21, -7, 15],
      [-19, -8, 19],
      [3, -16, 23],
    ]) {
      oval(u, v, r, r * 0.74, w.rain ? "#c4d4eb" : "#fbffff");
    }
    c.restore();
  }
  if (w.speed > 0)
    for (let i = 0; i < 10; i++) {
      const t = (i * 0.619 + breeze * 0.043) % 1,
        x = (i % 2 ? -635 : 608) + (t - 0.5) * dx * 150,
        y = -195 + ((i * 113) % 430) + (t - 0.5) * dy * 150;
      c.globalAlpha = Math.sin(t * Math.PI) * Math.min(0.78, w.speed / 22);
      stroke(
        [
          [x, y],
          [x + dx * (12 + w.speed * 1.3), y + dy * (12 + w.speed * 1.3)],
        ],
        "#ffffff",
        2,
      );
      stroke(
        [
          [x - 4 * dy, y + 4 * dx],
          [x - 4 * dy + dx * (8 + w.speed * 0.8), y + 4 * dx + dy * (8 + w.speed * 0.8)],
        ],
        "#ffffff",
        1.3,
      );
    }
  if (w.rain > 0) {
    c.globalAlpha = 0.64;
    c.strokeStyle = "#e3f7ff";
    c.lineWidth = 1.5;
    c.beginPath();
    const slant = dx * w.speed * 0.55;
    for (let i = 0; i < 36 + 5 * w.rain; i++) {
      const t = (i * 0.618 + clock * (0.59 + (i % 5) * 0.06)) % 1;
      const x = ((i * 197.7) % 1420) - 710 + slant * (t - 0.5) * 22;
      const y = t * 820 - 410;
      c.moveTo(x, y);
      c.lineTo(x + slant, y + 9 + dy * w.speed * 0.1);
    }
    c.stroke();
  }
  c.restore();
}
export class Scene {
  constructor(canvas, overlay, hover, select) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.layers = {
      names: true,
      reasons: true,
      flow: true,
      green: true,
      environment: true,
      phase: false,
      demand: false,
    };
    this.metric = "loading";
    this.threshold = 0.8;
    this.clock = 0;
    this.paused = false;
    this.zoom = 1;
    this.pan = [0, 0];
    this.draftLine = null;
    this.gestures(hover, select);
    new ResizeObserver(() => this.resize()).observe(canvas);
    let last = performance.now();
    const animate = (now) => {
      if (!this.paused && this.frame) {
        this.clock += Math.min(100, now - last) / 1000;
        this.motion();
      }
      last = now;
      requestAnimationFrame(animate);
    };
    requestAnimationFrame(animate);
  }
  update(model, frame, animate = true) {
    this.prior = animate && model === this.model && !this.paused ? this.frame : null;
    this.changedAt = this.clock;
    if (model !== this.model) {
      this.model = model;
      Object.assign(this, layout(model.devices, model.network));
      this.fit = this.baseFit / this.extent;
      this.terrain = null;
      this.activeDevices = Object.keys(model.devices).filter(
        (id) =>
          ["Capacitor", "Storage"].includes(model.devices[id].kind) && model.devices[id].enabled,
      );
    }
    this.frame = frame;
    this.badges = new Map();
    for (const [id, d] of Object.entries(model.devices)) {
      const kind = displayKind(id, d);
      const status = deviceStatus(kind, d, frame.readings[id]);
      if (status) this.badges.set(id, { kind, ...status });
    }
    this.busAlerts = new Map();
    for (const [id, row] of Object.entries(frame.readings)) {
      if (!row.voltage) continue;
      const alarm = busAlert(row, model.limits);
      if (alarm) this.busAlerts.set(id, alarm);
    }
    this.draw();
  }
  resize() {
    this.ratio = Math.min(2, window.devicePixelRatio);
    this.w = this.canvas.clientWidth;
    this.h = this.canvas.clientHeight;
    for (const el of [this.canvas, this.overlay]) {
      el.width = this.w * this.ratio;
      el.height = this.h * this.ratio;
    }
    this.baseFit = Math.min(this.w / 1530, (this.h - 120) / 875);
    this.fit = this.baseFit / (this.extent || 1);
    this.draw();
  }
  home() {
    this.pan = [0, 0];
    this.zoom = 1;
    this.draw();
  }
  setHover(id) {
    const next = id || null;
    if (this.hovered === next) return;
    this.hovered = next;
    if (this.frame) this.motion();
  }
  panelFit(active) {
    if (active && this.w > 960 && this.zoom === 1 && this.pan.every((x) => x === 0)) {
      this.zoom = Math.min(1, (this.w - 405) / (this.fit * this.extent * 1530));
      this.pan = [-187, 0];
      this.adjusted = true;
      this.draw();
    } else if (!active && this.adjusted) {
      this.adjusted = false;
      this.home();
    }
  }
  covered(id) {
    return this.pos[id][0] * this.fit * this.zoom + this.pan[0] > this.w / 2 - 410;
  }
  focus(id) {
    this.adjusted = false;
    this.zoom = 2.55 * this.extent;
    const [x, y] = this.pos[id],
      s = this.zoom * this.fit;
    this.pan = [-x * s - Math.min(this.w * 0.2, 171), -(y - 18) * s];
    this.draw();
  }
  scale(f, x = this.w / 2, y = this.h / 2) {
    this.adjusted = false;
    const z = Math.max(0.58, Math.min(Math.max(5, 3.5 * this.extent), this.zoom * f));
    const [a, b] = this.world(x, y);
    this.pan = add(this.pan, [a * (this.zoom - z) * this.fit, b * (this.zoom - z) * this.fit]);
    this.zoom = z;
    this.draw();
  }
  world(x, y) {
    const s = this.fit * this.zoom;
    return [(x - this.w / 2 - this.pan[0]) / s, (y - this.h / 2 - this.pan[1]) / s];
  }
  hit(x, y) {
    if (!this.frame) return;
    const p = this.world(x, y);
    const unit = this.targets.find(
      (t) => t.unit && Math.abs(t.at[0] - p[0]) < t.half && Math.abs(t.at[1] - p[1]) < t.height,
    );
    if (unit) return unit.id;
    const found = this.targets
      .filter((t) => distance(t.at, p) < t.r)
      .sort((a, b) => distance(a.at, p) - distance(b.at, p));
    if (found.length) return found[0].id;
    const badge = this.targets.find(
      (t) => t.half && Math.abs(t.at[0] - p[0]) < t.half && Math.abs(t.at[1] - p[1]) < t.height,
    );
    // 扩展的文字热区不得抢占支路的点选位置。
    return (
      this.wires
        .map((w) => ({
          id: w.id,
          d: Math.min(nearest(p, w.path[0], w.path[1]), nearest(p, w.path[1], w.path[2])),
        }))
        .filter((w) => w.d < 12)
        .sort((a, b) => a.d - b.d)[0]?.id ?? badge?.id
    );
  }
  gestures(hover, select) {
    const el = this.canvas,
      ptr = new Map();
    let start, moved;
    const gap = () => distance(...ptr.values());
    el.onwheel = (e) => {
      e.preventDefault();
      this.scale(Math.exp(-e.deltaY * 0.0013), e.clientX, e.clientY);
      hover();
    };
    el.onpointerdown = (e) => {
      el.setPointerCapture(e.pointerId);
      start = [e.clientX, e.clientY];
      ptr.set(e.pointerId, start);
      moved = ptr.size > 1;
      hover();
    };
    el.onpointermove = (e) => {
      const x = e.clientX,
        y = e.clientY,
        prev = ptr.get(e.pointerId);
      if (!prev) {
        hover(this.hit(x, y), x, y);
        return;
      }
      const span = ptr.size === 2 ? gap() : 0;
      ptr.set(e.pointerId, [x, y]);
      if (span) {
        this.scale(gap() / span, x, y);
        return;
      }
      moved ||= distance(start, [x, y]) > 4;
      if (moved) {
        this.adjusted = false;
        this.pan = add(this.pan, [x - prev[0], y - prev[1]]);
        this.draw();
      }
    };
    el.onpointerup = (e) => {
      ptr.delete(e.pointerId);
      if (!moved) select(this.hit(e.clientX, e.clientY));
    };
    el.onpointercancel = (e) => ptr.delete(e.pointerId);
    el.onpointerleave = () => hover();
  }
  context(el) {
    const c = el.getContext("2d"),
      r = this.ratio,
      s = this.fit * this.zoom * r;
    c.resetTransform();
    c.clearRect(0, 0, el.width, el.height);
    c.setTransform(s, 0, 0, s, (this.w / 2 + this.pan[0]) * r, (this.h / 2 + this.pan[1]) * r);
    c.lineJoin = c.lineCap = "round";
    return c;
  }
  draw() {
    if (!this.frame || !this.fit) return;
    const c = this.context(this.canvas);
    const { device, shadow, stroke, oval } = painter(c, this.palette);
    const { devices } = this.model,
      { readings } = this.frame;
    this.targets = [];
    if (this.layers.green) {
      if (!this.terrain) {
        const el = document.createElement("canvas");
        el.width = 3200;
        el.height = 2000;
        const ctx = el.getContext("2d");
        ctx.setTransform(2, 0, 0, 2, 1600, 1000);
        ctx.lineCap = ctx.lineJoin = "round";
        landscape(
          ctx,
          Object.values(this.pos).map((p) => p.map((v) => v / this.extent)),
          this.extent > 2,
        );
        this.terrain = el;
      }
      c.save();
      c.scale(this.extent, this.extent);
      c.drawImage(this.terrain, -800, -500, 1600, 1000);
      if (this.frame.weather) {
        c.globalCompositeOperation = "source-atop";
        c.fillStyle = "rgba(40,67,126," + Math.max(0, 0.34 - this.frame.weather.sun / 2580) + ")";
        c.fillRect(-800, -500, 1600, 1000);
        const w = this.frame.weather;
        const alpha = Math.min(0.15, (w.rain || 0) * 0.004 + (w.cloud || 0) * 0.0006);
        c.fillStyle = "rgba(42,75,121," + alpha + ")";
        c.fillRect(-800, -500, 1600, 1000);
      }
      c.restore();
    }
    const sorted = Object.entries(this.pos).sort((a, b) => a[1][1] - b[1][1]);
    if (this.layers.environment && this.frame.field) {
      c.save();
      for (const [id, [x, y]] of sorted) {
        const local = this.frame.field[id];
        if (
          !local ||
          !["Load", "PVSystem", "Generator"].includes(devices[id].kind) ||
          !local.located
        )
          continue;
        const fill = c.createRadialGradient(x, y, 0, x, y, 74);
        fill.addColorStop(0, "rgba(42,58,115," + local.shadow_pct * 0.005 + ")");
        fill.addColorStop(1, "rgba(42,58,115,0)");
        c.fillStyle = fill;
        c.fillRect(x - 74, y - 74, 148, 148);
      }
      c.restore();
    }
    const occupied = [];
    for (const [id, [x, y]] of sorted) {
      const d = devices[id];
      if (d.kind === "RegControl" || (d.kind === "Line" && !d.switch)) continue;
      const size = { PVSystem: 58, Vsource: 66, Storage: 42, Load: 35, Bus: 15 }[d.kind] || 24;
      shadow(x, y, size, size * 0.47);
      if (id === this.selected) {
        oval(x, y, size + 7, size * 0.52 + 5, "#fff490ce");
        c.beginPath();
        c.ellipse(x, y, size + 7, size * 0.52 + 5, 0, 0, Math.PI * 2);
        c.strokeStyle = "#fb9207";
        c.lineWidth = 3;
        c.stroke();
      }
    }
    for (const { id, path } of this.leads)
      stroke(path, id === this.selected ? "#ffbc20" : "#475464", id === this.selected ? 5 : 2.4);
    for (const { id, path } of this.wires) {
      const row = readings[id],
        state = category(row, this.threshold),
        width =
          { over: 10, heavy: 8, normal: 6, unknown: 5 }[state] *
          (this.extent > 2 && this.zoom < 2 ? 1.55 : 1);
      const selected = this.selected === id || this.selected === devices[id].link;
      if (selected) stroke(path, "#ffcf29", width + 10);
      stroke(path, "#fcffe7", width + 3);
      const loss = measure(this.metric, row);
      stroke(path, loss?.color || kindColor[state], width, row.closed ? [] : [7, 6]);
      if (!loss && state === "over") stroke(path, "#ff9c61", width, [3, 10]);
    }
    for (const [id, [x, y]] of sorted) {
      const d = devices[id],
        row = readings[id];
      if (d.kind === "Line" && !d.switch) continue;
      if (d.kind === "RegControl") {
        const frac = (row.tap - d.mintap) / (d.maxtap - d.mintap);
        const angle = (frac - 0.5) * Math.PI;
        oval(x, y, 12, 12, this.selected === id ? "#ffad2e" : "#304e65");
        oval(x, y, 9, 9, "#fff9df");
        stroke(
          [
            [x, y + 3],
            [x + Math.sin(angle) * 7, y + 3 - Math.cos(angle) * 8],
          ],
          "#ee5f3e",
          2.6,
        );
        this.targets.push({ id, at: [x, y], r: 14 });
        continue;
      }
      c.save();
      c.translate(x, y);
      if (!d.enabled && d.kind !== "Bus") c.globalAlpha = 0.5;
      const badge = this.badges.get(id);
      device(
        d,
        row,
        [...id].reduce((n, ch) => n + ch.charCodeAt(0), 0),
        badge,
      );
      c.restore();
      this.targets.push({ id, at: [x, y - 19], r: d.kind === "Bus" ? 18 : 32 });
      if (d.kind === "Generator" && badge?.kind !== "SVG")
        this.targets.push({ id, at: [x, y - 78], r: 38 });
    }
    const light = lightAt(this.frame);
    if (light.night || light.twilight)
      illuminate(
        c,
        light,
        sorted
          .filter(([id]) => devices[id].kind === "Load")
          .map(([id, [x, y]]) => ({ x, y, d: devices[id], row: readings[id] })),
      );
    const priority = ([id]) =>
      ["Storage", "PVSystem"].includes(devices[id].kind)
        ? -1
        : id === this.selected
          ? 0
          : devices[id].kind === "Line"
            ? 3
            : devices[id].kind === "Load"
              ? 2
              : 1;
    for (const [id, [x, y]] of sorted.sort((a, b) => priority(a) - priority(b))) {
      const d = devices[id],
        row = readings[id];
      const mark = (at, txt, color, fg, size, unit = false) => {
        const k = Math.min(
          this.extent > 2 ? 2.22 : this.extent > 1 ? 1.42 : 1.15,
          1.4 / (this.fit * this.zoom),
        );
        c.font = "bold " + (size ?? 13) + "px 'Segoe UI','Microsoft YaHei',sans-serif";
        const half = ((c.measureText(txt).width + 15) * k) / 2;
        const overlaps = ([u, v], onlyUnits = false) =>
          occupied.some(
            ([x, y, w, isUnit]) =>
              (!onlyUnits || isUnit) && Math.abs(u - x) < w + half && Math.abs(v - y) < 25 * k,
          );
        if (unit && overlaps(at)) {
          const origin = at;
          for (let i = 1; i <= occupied.length * 2; i++) {
            at = [origin[0], origin[1] + Math.ceil(i / 2) * (i % 2 ? 1 : -1) * 26 * k];
            if (!overlaps(at)) break;
          }
          stroke([[x, y], at], color, 2, [3, 3]);
        }
        const overlap = overlaps(at);
        if (
          overlap &&
          (overlaps(at, true) ||
            (id !== this.selected &&
              (this.extent > 2 || d.kind === "Load" || d.kind === "Line" || size === 11)))
        )
          return;
        occupied.push([...at, half, unit]);
        c.save();
        c.translate(...at);
        c.scale(k, k);
        label(
          c,
          [0, 0],
          txt,
          id === this.selected ? "#ffc342" : color,
          id === this.selected ? "#183447" : fg,
          size,
        );
        c.restore();
        this.targets.push({ id, at, unit, r: 18 * k, half, height: 11 * k });
      };
      if (d.kind === "Bus") {
        const alarm = this.busAlerts.get(id);
        const explain = alarm && this.layers.reasons;
        const m = measure(this.metric, row);
        const color = m?.color || alarm?.color || "#244863";
        if (explain && !m) {
          const radius = Math.max(7, Math.min(16, 5 / (this.fit * this.zoom)));
          oval(x, y - 42, radius + 2, radius + 2, "#fff8ec");
          oval(x, y - 42, radius, radius, alarm.color);
        }
        if (m) {
          oval(x, y - 42, 15, 15, "#fffeeb");
          oval(x, y - 42, 12, 12, color);
        }
        const where = ["Bus.854", "Bus.814r", "Bus.852r"].includes(id)
          ? [x - 55, y - 16]
          : id === "Bus.650"
            ? [x - 58, y - 5]
            : id === "Bus.sourcebus"
              ? [x - 56, y + 17]
              : [x, y + 12];
        const sparse = this.extent > 2 && this.zoom < 2.5;
        const close = this.zoom / this.extent > 1.2 || this.selected === id;
        if (explain || (this.layers.names && (!sparse || alarm || close))) {
          const name = id === "Bus.sourcebus" ? "电源" : id.slice(4).toUpperCase();
          const compact = !close && (this.extent > 1 || this.w < 900);
          const reason = explain ? " " + (compact ? alarm.compact : alarm.name) : "";
          const worst = explain && this.selected === id && alarm.worst;
          const value =
            m && close ? " " + m.text : worst ? ` · ${worst.phase} ${worst.actual} pu` : "";
          mark(where, name + reason + value, explain ? alarm.color : color);
        }
        if (this.layers.phase || this.zoom / this.extent > 2) {
          const txt = [...d.nodes]
            .sort()
            .map((n) => phases[n] + " " + (row.voltage[n]?.toFixed(3) ?? "—"))
            .join("  ");
          mark([x - 15, y + 31], txt, "#fffef3", color, 11);
        }
      }
      if (!this.layers.names) continue;
      if (
        this.metric === "loss" &&
        (this.zoom / this.extent > 1.25 || this.selected === id) &&
        row.losses
      ) {
        const m = measure(this.metric, row);
        if (m) mark([x, y - 16], m.text, m.color);
      }
      if (d.kind === "Vsource")
        mark([x - 20, y + 36], "主网 " + Math.round(this.frame.grid[0]) + " kW", "#285775");
      const badge = this.badges.get(id);
      if (badge) {
        mark(
          [x, y + 21],
          names[badge.kind] + " " + badge.text,
          badge.value == null ? kindColor.unknown : SVG_COLOR,
        );
        continue;
      }
      if (row.enabled === false) {
        const target = ["Storage", "PVSystem"].includes(d.kind);
        mark([x, y + 16], target ? id + " · 停用" : "停用", "#697486", undefined, 13, target);
        continue;
      }
      const close = this.selected === id || this.zoom / this.extent > 1.8;
      if (d.kind === "Transformer" && close && row.windings && !d.link)
        mark(
          [x, y + 23],
          row.windings.length +
            " 绕组 · " +
            (row.loading_pu == null ? "未评级" : (100 * row.loading_pu).toFixed(1) + "%"),
          kindColor[category(row, this.threshold)],
        );
      if (d.kind === "Storage") {
        const kw = Number.isFinite(row.powers?.[0]?.[0]) ? -row.powers[0][0] : null;
        mark(
          [x, y + 22],
          "储能 " +
            id.slice(8) +
            " · " +
            (Number.isFinite(row.soc) ? Math.round(row.soc * 100) + "% " : "SOC 缺测 ") +
            (kw == null ? "功率缺测" : Math.abs(kw) < 0.01 ? "待机" : kw > 0 ? "放电" : "充电") +
            (close && Number.isFinite(row.soc) && Number.isFinite(d.max_kwh)
              ? " · " + (row.soc * d.max_kwh).toFixed(1) + " kWh"
              : ""),
          "#096d6d",
          undefined,
          13,
          true,
        );
      }
      if (d.kind === "PVSystem" && this.layers.environment && this.frame.field?.[id])
        mark([x, y + 44], Math.round(this.frame.field[id].sun) + " W/m²", "#264d6b");
      if (d.kind === "PVSystem")
        mark(
          [x, y + 25],
          "光伏 " +
            id.slice(9) +
            " · " +
            (Number.isFinite(row.powers?.[0]?.[0])
              ? Math.round(-row.powers[0][0]) + " kW"
              : "缺测"),
          "#3759ac",
          undefined,
          13,
          true,
        );
      if (d.kind === "Generator")
        mark([x, y + 17], "风电 " + Math.round(-row.powers[0][0]) + " kW", "#186b89");
      if (d.kind === "Capacitor")
        mark(
          [x, y + 17],
          (d.steps > 1
            ? "电容 · " + row.state + " / " + d.steps
            : row.state
              ? "电容 · 投"
              : "电容 · 切") + (close ? " · " + Math.round(-row.powers[0][1]) + " kvar" : ""),
          row.state ? "#087963" : "#685760",
        );
      if (d.switch) mark([x, y + 14], row.closed ? "合" : "分", "#365572");
      if (
        d.kind === "Load" &&
        (d.device_type === "variable_load" ||
          this.zoom / this.extent > 1.6 ||
          this.layers.demand ||
          this.selected === id)
      ) {
        const vload = d.device_type === "variable_load";
        const valText = !this.frame.converged
          ? "未收敛"
          : !Number.isFinite(row.powers?.[0]?.[0])
            ? "读数缺失"
            : Math.round(row.powers[0][0]) + " kW";
        mark(
          [x, y + 15],
          (vload ? "可变负荷" : d.profile) +
            " " +
            valText +
            " · " +
            d.nodes
              .filter(Boolean)
              .map((n) => phases[n])
              .join(""),
          vload ? "#0b6f6a" : "#fffcf1",
          vload ? "#ffffff" : "#30475a",
        );
      }
      if (
        this.metric !== "loss" &&
        d.kind === "Line" &&
        !d.switch &&
        this.zoom / this.extent > 1.55
      ) {
        const mid = this.wires.find((w) => w.id === id).path[1];
        mark(
          add(mid, [0, -21]),
          row.loading_pu == null ? "未评级" : (100 * row.loading_pu).toFixed(1) + "% *",
          kindColor[category(row, this.threshold)],
        );
      }
    }
    this.motion();
  }
  motion() {
    const c = this.context(this.overlay);
    const { stroke, oval, battery, switchgear } = painter(c);
    const t = Math.min(1, (this.clock - this.changedAt) / 0.62);
    const progress = t * t * (3 - 2 * t);
    for (const id of this.activeDevices) {
      const d = this.model.devices[id],
        row = this.frame.readings[id],
        old = this.prior?.readings[id] || row;
      c.save();
      c.translate(...this.pos[id]);
      if (d.kind === "Storage")
        battery(d, row, old.soc + (row.soc - old.soc) * progress, this.clock);
      else switchgear(d, row, old.state === row.state ? 1 : progress);
      c.restore();
    }
    if (this.frame.weather) atmosphere(c, this.clock, this.frame.weather, this.extent);
    if (this.layers.flow)
      for (const {
        id,
        path: [a, b],
      } of this.leads) {
        if (this.badges.get(id)?.kind === "SVG") continue;
        if (!["Storage", "Generator", "PVSystem"].includes(this.model.devices[id].kind)) continue;
        const p = this.frame.readings[id].powers?.[0]?.[0];
        if (!(Math.abs(p) > 0.01)) continue;
        const t = (this.clock * (0.4 + Math.min(1, Math.abs(p) / 400))) % 1;
        const [x, y] = mix(a, b, p > 0 ? t : 1 - t);
        oval(x, y, 5, 5, "#137369");
        oval(x, y, 3, 3, "#fff7a1");
      }
    if (this.layers.flow && !this.impact)
      for (const { id, path, port } of this.wires) {
        const row = this.frame.readings[id],
          kw = row.powers?.[port ?? 0][0];
        if (!row.closed || !(Math.abs(kw) > 0.01)) continue;
        const count = Math.max(1, Math.floor(distance(path[0], path[2]) / 68));
        const speed = 0.17 + 0.46 * Math.min(1, Math.sqrt(Math.abs(kw) / 2200));
        for (let i = 0; i < count; i++) {
          let t = ((this.clock * speed + i) / count) % 1;
          if (kw < 0) t = 1 - t;
          const [x, y, a] = segment(path, 0.1 + 0.8 * t);
          if (
            port == null &&
            this.model.devices[id].kind === "Transformer" &&
            Math.abs(t - 0.5) < 0.19
          )
            continue;
          c.save();
          c.translate(x, y);
          c.rotate(a + (kw < 0 ? Math.PI : 0));
          if (this.extent > 2 && this.zoom < 2) c.scale(1.55, 1.55);
          const arrow = [
            [-5, -4],
            [3, 0],
            [-5, 4],
          ];
          stroke(arrow, "#234c61", 5);
          stroke(arrow, "#fffde3", 3.1);
          c.restore();
        }
      }
    if (this.model.wind && this.frame.readings["Generator.wind"].enabled !== false) {
      const key = "Generator.wind",
        kw = -this.frame.readings[key].powers[0][0];
      const [x, y] = this.pos[key];
      c.save();
      c.translate(x, y - 79);
      c.rotate((this.clock * Math.max(0, kw)) / 170);
      for (let i = 0; i < 3; i++) {
        c.rotate((2 * Math.PI) / 3);
        stroke(
          [
            [0, 0],
            [-5, -16],
            [0, -48],
            [3, -15],
          ],
          "#98b7c1",
          1,
          [],
          "#fffdf1",
        );
        stroke(
          [
            [0, -45],
            [-1, -39],
          ],
          "#ff8965",
          3,
        );
      }
      oval(0, 0, 6, 6, "#448aa2");
      c.restore();
    }
    if (this.draftLine) {
      const { bus1, bus2, valid } = this.draftLine;
      const p1 = bus1 && this.pos[bus1] ? add(this.pos[bus1], [0, -42]) : null;
      const p2 = bus2 && this.pos[bus2] ? add(this.pos[bus2], [0, -42]) : null;
      const color = valid ? "#08857d" : "#d95b26";
      if (p1 && p2 && bus1 !== bus2) {
        stroke([p1, p2], "#ffffff", 6, [8, 6]);
        stroke([p1, p2], color, 3.2, [8, 6]);
      }
      for (const pt of [p1, p2]) {
        if (!pt) continue;
        oval(pt[0], pt[1], 11, 11, "#fffef0");
        oval(pt[0], pt[1], 7, 7, color);
      }
    }
    if (this.hovered && this.model?.devices[this.hovered]) {
      const hid = this.hovered;
      const hd = this.model.devices[hid];
      if (hd.kind === "Line" || hd.kind === "Transformer") {
        for (const w of this.wires) {
          if (w.id !== hid) continue;
          stroke(w.path, "#ffcf29cc", 14);
          stroke(w.path, "#ff8b00", 5);
        }
      } else if (this.pos[hid]) {
        const [hx, hy] = this.pos[hid];
        const size = { PVSystem: 58, Vsource: 66, Storage: 42, Load: 35, Bus: 20 }[hd.kind] || 26;
        oval(hx, hy, size + 10, size * 0.56 + 7, "#fff490a8");
        c.beginPath();
        c.ellipse(hx, hy, size + 10, size * 0.56 + 7, 0, 0, Math.PI * 2);
        c.strokeStyle = "#f58a07";
        c.lineWidth = 3.2;
        c.stroke();
      }
    }
    this.impact?.(c, this.clock, this.fit * this.zoom);
  }
}
