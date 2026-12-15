// 站级控制关系示意。角色浮动是装饰，不编码功率或动作。
import { storageState } from "./holds.js";
import { painter } from "./art.js";

const islands = [
  { id: "grid", x: 540, y: 146, title: "IEEE 9  ·  慢层调度" },
  { id: "0", x: 181, y: 375, title: "IEEE 34", bus: 8 },
  { id: "1", x: 540, y: 441, title: "IEEE 13", bus: 6 },
  { id: "2", x: 899, y: 375, title: "IEEE 37", bus: 5 },
];
const ink = "#164365",
  mint = "#008f82",
  amber = "#b96912";
const states = new WeakMap();

function chip(c, x, y, label, color = ink) {
  c.font = "bold 18px system-ui, sans-serif";
  c.textBaseline = "middle";
  c.textAlign = "center";
  const w = c.measureText(label).width + 26;
  c.beginPath();
  c.roundRect(x - w / 2, y - 16, w, 32, 16);
  c.fillStyle = color;
  c.fill();
  c.fillStyle = "white";
  c.fillText(label, x, y);
}

export function robot(c, x, y, color, scale, t) {
  const { oval, stroke } = painter(c);
  c.save();
  c.translate(x, y + Math.sin(t * 2.6 + x) * 3);
  c.scale(scale, scale);
  stroke(
    [
      [0, -22],
      [0, -34],
    ],
    ink,
    3,
  );
  oval(0, -35, 5, 5, color);
  for (const sign of [-1, 1]) {
    oval(28 * sign, 1, 6, 10, color);
    oval(20 * sign, 22, 6, 7, "#fff");
  }
  oval(0, 20, 16, 12, color);
  oval(0, 22, 6, 5, "#fff");
  for (const [w, h, dy, fill] of [
    [58, 43, 0, color],
    [54, 39, -1, "white"],
    [44, 27, 0, "#16394e"],
  ]) {
    c.beginPath();
    c.roundRect(-w / 2, dy - h / 2, w, h, 13);
    c.fillStyle = fill;
    c.fill();
  }
  for (const sign of [-1, 1]) {
    oval(sign * 9, -1, 3.5, Math.cos(2 * t + x) > 0.986 ? 1 : 6, "#89ffec");
    oval(sign * 16, 5, 2.8, 1.5, "#ffaba0");
  }
  c.restore();
}

function terrain(c, selected, display) {
  const { stroke, oval, device, tree, shadow } = painter(c);
  for (let i = 0; i < 110; i++) {
    const x = (i * 773) % 1080,
      y = (i * 241) % 640;
    stroke(
      [
        [x, y],
        [x + 7, y - 2],
        [x + 14, y],
      ],
      "#ffffff77",
      2,
    );
  }
  for (const { x, y } of islands.slice(1)) {
    const route = [
      [540, 180],
      [540, 237],
      [x, y - 122],
      [x, y - 65],
    ];
    stroke(route, "#ffffffcb", 10);
    stroke(route, "#377899", 4, [10, 6]);
  }
  for (const { id, x, y, title, bus } of islands) {
    c.save();
    c.translate(x, y);
    const active = selected === id;
    const p = new Path2D();
    p.moveTo(-152, -19);
    p.lineTo(-31, -83);
    p.quadraticCurveTo(0, -99, 31, -83);
    p.lineTo(152, -19);
    p.quadraticCurveTo(188, 0, 152, 19);
    p.lineTo(31, 83);
    p.quadraticCurveTo(0, 99, -31, 83);
    p.lineTo(-152, 19);
    p.quadraticCurveTo(-188, 0, -152, -19);
    for (const [offset, fill] of [
      [22, active ? "#1777e0" : "#ffffffa0"],
      [16, "#bb875b"],
      [11, "#f8ce8b"],
      [5, "#62af79"],
      [0, "#c0e792"],
    ]) {
      c.save();
      c.translate(0, offset);
      c.fillStyle = fill;
      c.fill(p);
      c.strokeStyle = offset === 0 ? "#e8ffb9" : fill;
      c.lineWidth = offset === 22 ? 9 : 3;
      c.stroke(p);
      c.restore();
    }
    stroke(
      [
        [-128, 0],
        [0, -63],
        [128, 0],
        [0, 63],
        [-128, 0],
      ],
      "#f8edbb",
      10,
    );
    const model = (kind, u, v, size, profile) => {
      c.save();
      c.translate(u, v);
      c.scale(size, size);
      shadow(0, 0, 48, 17);
      device({ kind, profile }, { powers: [[NaN]] }, Number(bus || 1));
      c.restore();
    };
    tree(-136, 8, 0.85, 1);
    tree(131, 12, 0.95, 2);
    tree(111, 25, 0.65, 0);
    if (bus) {
      model("Load", 0, -27, 0.77, ["住宅", "商铺", "工厂"][Number(id)]);
      for (const s of [-1, 1]) {
        const color = s < 0 ? mint : amber;
        stroke(
          [
            [s * 82, -43],
            [s * 65, 5],
          ],
          "white",
          8,
        );
        stroke(
          [
            [s * 82, -43],
            [s * 65, 5],
          ],
          color,
          4,
          [5, 3],
        );
        model(s < 0 ? "Storage" : "PVSystem", s * 66, 16, s < 0 ? 1 : 0.83);
      }
      chip(c, 0, -121, "PCC  ·  Bus " + bus);
    } else {
      model("Vsource", -88, 12, 0.86);
      model("Load", 88, 10, 0.98, "办公楼");
      shadow(0, 10, 39, 10);
      chip(c, 0, 49, display.controller || "站间改派");
    }
    chip(
      c,
      0,
      bus ? 132 : -115,
      !bus && display.controller ? display.grid + "  ·  主网" : title,
      active ? "#1564c1" : ink,
    );
    c.restore();
  }
}

function bind(canvas) {
  const state = { layer: document.createElement("canvas") };
  const locate = (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left - rect.width / 2) / state.scale + 540;
    const y = (e.clientY - rect.top - rect.height / 2) / state.scale + 320;
    return islands.find(
      (i) =>
        Math.abs(x - i.x) <= 169 &&
        y >= i.y - 150 &&
        y <= i.y + (i.bus ? 188 : 115),
    );
  };
  canvas.addEventListener("click", (e) => {
    const hit = locate(e);
    if (hit) state.select(hit.id);
  });
  canvas.addEventListener(
    "pointermove",
    (e) => (canvas.style.cursor = locate(e) ? "pointer" : "default"),
  );
  states.set(canvas, state);
  return state;
}

function agentBadge(c, x, y, title, kw, color, { power, unit }) {
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(x - 77, y - 25, 154, 50, 14);
  c.fill();
  c.fillStyle = "white";
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.font = "bold 16px system-ui";
  c.fillText(title, x, y - 10, 146);
  c.font = "bold 18px system-ui";
  c.fillText(
    Number.isFinite(kw) ? power(kw) + " " + unit : "缺测",
    x,
    y + 10,
    144,
  );
}

function readings(c, x, y, site, { power, unit }) {
  c.beginPath();
  c.roundRect(x - 165, y - 18, 330, 36, 18);
  c.fillStyle = "#ffffffec";
  c.fill();
  c.font = "bold 19px system-ui, sans-serif";
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillStyle = ink;
  c.fillText("请求 " + power(site.request), x - 95, y, 130);
  c.fillStyle = "#006859";
  c.fillText("实交 " + power(site.delivered) + " " + unit, x + 65, y, 181);
}

export function draw(canvas, selected, select, time, sites, display) {
  const state = states.get(canvas) || bind(canvas);
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(devicePixelRatio || 1, 3);
  state.scale = Math.min(w / 1080, h / 640);
  state.select = select;
  const scale = state.scale * dpr;
  if (
    canvas.width !== Math.round(w * dpr) ||
    canvas.height !== Math.round(h * dpr) ||
    selected !== state.selected ||
    display !== state.display ||
    !state.ready
  ) {
    const layer = state.layer;
    canvas.width = layer.width = Math.round(w * dpr);
    canvas.height = layer.height = Math.round(h * dpr);
    const bg = layer.getContext("2d");
    const sea = bg.createLinearGradient(0, 0, 0, layer.height);
    sea.addColorStop(0, "#e1f6ff");
    sea.addColorStop(1, "#9bdce8");
    bg.fillStyle = sea;
    bg.fillRect(0, 0, layer.width, layer.height);
    bg.setTransform(
      scale,
      0,
      0,
      scale,
      layer.width / 2 - 540 * scale,
      layer.height / 2 - 320 * scale,
    );
    terrain(bg, selected, display);
    state.display = display;
    state.selected = selected;
    state.ready = true;
  }
  const c = canvas.getContext("2d");
  c.drawImage(state.layer, 0, 0);
  c.save();
  c.setTransform(
    scale,
    0,
    0,
    scale,
    canvas.width / 2 - 540 * scale,
    canvas.height / 2 - 320 * scale,
  );
  for (const { id, x, y, bus } of islands) {
    if (bus) {
      const site = sites[id];
      readings(c, x, y + 170, site, display);
      const state = storageState(site.battery);
      const color =
        state === "放电" ? mint : state === "充电" ? "#4163bd" : "#516d81";
      agentBadge(
        c,
        x - 81,
        y + 65,
        "储能 · " + state,
        site.battery,
        color,
        display,
      );
      agentBadge(c, x + 81, y + 65, "光伏实发", site.pv, amber, display);
      robot(c, x - 82, y - 64, color, 0.92, time);
      robot(c, x + 82, y - 64, amber, 0.92, time);
    } else robot(c, x, y - 42, "#2467cb", 1.38, time);
  }
  c.restore();
}
