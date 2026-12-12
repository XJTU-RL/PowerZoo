import { painter, landscape } from "./art.js";

const distance = ([a, b], [x, y]) => Math.hypot(x - a, y - b);
const add = ([x, y], [u, v]) => [x + u, y + v];
const mix = ([x, y], [u, v], t) => [x + (u - x) * t, y + (v - y) * t];
const kindColor = { normal: "#007e87", heavy: "#dc8300", over: "#dc4441", unknown: "#687589" };
export const phases = ["N", "A", "B", "C"];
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
};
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
export function layout(devices) {
  const entries = Object.entries(devices),
    pos = {},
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
    if (!d.xy) continue;
    const x = east(d.xy[0]),
      y = south(d.xy[1]),
      p = [x + y * 0.51, y - x * 0.145];
    if (Number.isFinite(p[0]) && free(p)) pos[id] = p;
  }
  for (const [id] of buses) {
    if (pos[id]) continue;
    const neighbor = entries.find(([, d]) => d.parents?.includes(id) && d.parents.some((k) => pos[k]));
    const from = neighbor?.[1].parents.find((k) => pos[k]);
    for (let i = 1; !pos[id]; i++) {
      const r = 98 * Math.sqrt(i),
        a = i * 2.4;
      const p = add(pos[from] || [0, 0], [Math.cos(a) * r, Math.sin(a) * r]);
      if (free(p)) pos[id] = p;
    }
  }
  for (const [id, d] of entries) {
    if (d.kind === "Bus" || d.kind === "RegControl") continue;
    const [parent, other] = d.parents;
    const a = pos[parent],
      b = pos[other];
    if (d.kind === "Transformer" || d.kind === "Line") {
      const offset = d.link ? (d.nodes[0] - 2) * 42 : 0;
      const mid = add(mix(a, b, 0.5), [offset + (d.link ? 21 : 0), 0]);
      pos[id] = mid;
      const path = [
        add(a, [0, -42]),
        add(mid, [0, d.kind === "Transformer" || d.switch ? -14 : -32]),
        add(b, [0, -42]),
      ];
      wires.push({ id, path });
      if (d.link) pos[d.link] = add(mid, [0, -51]);
    } else {
      const i = used[parent] || 0;
      used[parent] = i + 1;
      const shift = lots[parent.slice(4)]?.[i] || [60 + i * 65, 30];
      pos[id] = add(a, shift);
      leads.push([add(a, [0, -40]), add(pos[id], [0, -20])]);
    }
  }
  return { pos, wires, leads };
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

export class Scene {
  constructor(canvas, overlay, hover, select) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.layers = { names: true, flow: true, green: true, phase: false };
    this.threshold = 0.8;
    this.clock = 0;
    this.paused = false;
    this.zoom = 1;
    this.pan = [0, 0];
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
  update(model, frame) {
    if (model !== this.model) {
      this.model = model;
      Object.assign(this, layout(model.devices));
      this.terrain = null;
    }
    this.frame = frame;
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
    this.fit = Math.min(this.w / 1530, (this.h - 120) / 875);
    this.draw();
  }
  home() {
    this.pan = [0, 0];
    this.zoom = 1;
    this.draw();
  }
  covered(id) {
    return this.pos[id][0] * this.fit * this.zoom + this.pan[0] > this.w / 2 - 410;
  }
  focus(id) {
    this.zoom = 2.55;
    const [x, y] = this.pos[id],
      s = this.zoom * this.fit;
    this.pan = [-x * s - Math.min(this.w * 0.2, 171), -(y - 18) * s];
    this.draw();
  }
  scale(f, x = this.w / 2, y = this.h / 2) {
    const z = Math.max(0.58, Math.min(5, this.zoom * f));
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
    const found = this.targets
      .filter((t) => distance(t.at, p) < t.r)
      .sort((a, b) => distance(a.at, p) - distance(b.at, p));
    if (found.length) return found[0].id;
    return this.wires.find(({ path: [a, b, c] }) => Math.min(nearest(p, a, b), nearest(p, b, c)) < 12)
      ?.id;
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
    const { device, shadow, stroke, oval } = painter(c);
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
        landscape(ctx, Object.values(this.pos));
        this.terrain = el;
      }
      c.drawImage(this.terrain, -800, -500, 1600, 1000);
    }
    const sorted = Object.entries(this.pos).sort((a, b) => a[1][1] - b[1][1]);
    for (const [id, [x, y]] of sorted) {
      const d = devices[id];
      if (d.kind === "RegControl" || (d.kind === "Line" && !d.switch)) continue;
      const size = { Vsource: 66, Storage: 42, Load: 35, Bus: 15 }[d.kind] || 24;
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
    for (const lead of this.leads) stroke(lead, "#475464", 2.4);
    for (const { id, path } of this.wires) {
      const row = readings[id],
        state = category(row, this.threshold),
        width = { over: 10, heavy: 8, normal: 6, unknown: 5 }[state];
      const selected = this.selected === id || this.selected === devices[id].link;
      if (selected) stroke(path, "#ffcf29", width + 10);
      stroke(path, "#fcffe7", width + 3);
      stroke(path, kindColor[state], width, row.closed ? [] : [7, 6]);
      if (state === "over") stroke(path, "#ff9c61", width, [3, 10]);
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
      device(
        d,
        row,
        [...id].reduce((n, ch) => n + ch.charCodeAt(0), 0),
      );
      c.restore();
      this.targets.push({ id, at: [x, y - 19], r: d.kind === "Bus" ? 18 : 32 });
      if (d.kind === "Generator") this.targets.push({ id, at: [x, y - 78], r: 38 });
    }
    for (const [id, [x, y]] of sorted) {
      const d = devices[id],
        row = readings[id];
      const mark = (at, txt, color, fg, size) => {
        c.save();
        c.translate(...at);
        const k = Math.min(1.15, 1.4 / (this.fit * this.zoom));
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
        this.targets.push({ id, at, r: 18 * k });
      };
      if (d.kind === "Bus") {
        const states = Object.values(row.status);
        const bad = states.some((s) => s === "低压" || s === "高压");
        const off = states.find((s) => ["缺测", "断开", "失电"].includes(s));
        const color = off ? "#737e91" : bad ? "#bc4331" : "#244863";
        const where =
          id === "Bus.650" ? [x - 58, y - 5] : id === "Bus.sourcebus" ? [x - 56, y + 17] : [x, y + 12];
        if (this.layers.names)
          mark(
            where,
            (id.slice(4) === "sourcebus" ? "电源" : id.slice(4).toUpperCase()) + (off || ""),
            color,
          );
        if (this.layers.phase || this.zoom > 2) {
          const txt = [...d.nodes]
            .sort()
            .map((n) => phases[n] + " " + (row.voltage[n]?.toFixed(3) ?? "—"))
            .join("  ");
          mark([x - 15, y + 31], txt, "#fffef3", color, 11);
        }
      }
      if (!this.layers.names) continue;
      if (d.kind === "Vsource")
        mark([x - 20, y + 36], "主网 " + Math.round(this.frame.grid[0]) + " kW", "#285775");
      if (row.enabled === false) {
        mark([x, y + 16], "停用", "#697486");
        continue;
      }
      if (d.kind === "Storage") {
        const kw = -row.powers[0][0];
        mark(
          [x, y + 22],
          "储能 " +
            Math.round(row.soc * 100) +
            "% " +
            (Math.abs(kw) < 0.01 ? "待机" : kw > 0 ? "放电" : "充电"),
          "#096d6d",
        );
      }
      if (d.kind === "Generator")
        mark([x, y + 17], "风电 " + Math.round(-row.powers[0][0]) + " kW", "#186b89");
      if (d.kind === "Capacitor") mark([x, y + 17], row.state ? "电容 · 投" : "电容 · 切", "#365572");
      if (d.switch) mark([x, y + 14], row.closed ? "合" : "分", "#365572");
      if (d.kind === "Load" && this.zoom > 1.6)
        mark(
          [x, y + 15],
          id.slice(5) +
            " · " +
            d.nodes
              .filter(Boolean)
              .map((n) => phases[n])
              .join(""),
          "#fffcf1",
          "#30475a",
        );
      if (d.kind === "Line" && !d.switch && this.zoom > 1.55) {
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
    const { stroke, oval } = painter(c);
    if (this.layers.flow)
      for (const { id, path } of this.wires) {
        const row = this.frame.readings[id],
          kw = row.powers?.[0][0];
        if (!row.closed || !(Math.abs(kw) > 0.01)) continue;
        const count = Math.max(1, Math.floor(distance(path[0], path[2]) / 68));
        const speed = 0.17 + 0.46 * Math.min(1, Math.sqrt(Math.abs(kw) / 2200));
        for (let i = 0; i < count; i++) {
          let t = ((this.clock * speed + i) / count) % 1;
          if (kw < 0) t = 1 - t;
          const [x, y, a] = segment(path, 0.1 + 0.8 * t);
          if (this.model.devices[id].kind === "Transformer" && Math.abs(t - 0.5) < 0.19) continue;
          c.save();
          c.translate(x, y);
          c.rotate(a + (kw < 0 ? Math.PI : 0));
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
  }
}
