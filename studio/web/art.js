// 固定正交镜头。x、y 位于地面，z 向上；局部网格按远近顺序画可见面。
export const project = (x, y, z = 0) => [0.81 * x + 0.59 * y, 0.47 * y - 0.34 * x - 0.83 * z];
const shade = (hex, k) =>
  "rgb(" +
  [1, 3, 5].map((i) => Math.min(255, Math.round(parseInt(hex.slice(i, i + 2), 16) * k))).join(",") +
  ")";
const cream = "#fff4d9",
  steel = "#6b8897",
  dark = "#40586c",
  teal = "#13ae9f",
  gold = "#ffba42";
const tau = Math.PI * 2;
export function painter(c, palette) {
  function stroke(points, color, width = 1, dash = [], fill) {
    c.beginPath();
    points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    if (fill) {
      c.closePath();
      c.fillStyle = fill;
      c.fill();
    }
    if (color) {
      c.strokeStyle = color;
      c.lineWidth = width;
      c.setLineDash(dash);
      c.stroke();
      c.setLineDash([]);
    }
  }
  function oval(x, y, w, h, col) {
    c.fillStyle = col;
    c.beginPath();
    c.ellipse(x, y, w, h, 0, 0, tau);
    c.fill();
  }
  function face(points, col) {
    stroke(
      points.map((p) => project(...p)),
      col,
      0.55,
      [],
      col,
    );
  }
  function edge(a, b, col, width) {
    stroke([project(...a), project(...b)], col, width);
  }
  function box(x, y, z, w, d, h, col, top = shade(col, 1.16)) {
    const l = x - w / 2,
      r = x + w / 2,
      b = y + d / 2,
      a = y - d / 2,
      t = z + h;
    face(
      [
        [l, a, z],
        [l, b, z],
        [l, b, t],
        [l, a, t],
      ],
      shade(col, 0.86),
    );
    face(
      [
        [l, b, z],
        [r, b, z],
        [r, b, t],
        [l, b, t],
      ],
      col,
    );
    face(
      [
        [l, a, t],
        [l, b, t],
        [r, b, t],
        [r, a, t],
      ],
      top,
    );
  }
  function cylinder(x, y, z, r, h, col) {
    const [u, v] = project(x, y, z),
      t = v - 0.83 * h;
    const g = c.createLinearGradient(u - r, 0, u + r, 0);
    g.addColorStop(0, shade(col, 0.75));
    g.addColorStop(0.65, col);
    g.addColorStop(1, shade(col, 1.1));
    oval(u, v, r, r * 0.57, g);
    c.fillStyle = g;
    c.fillRect(u - r, t, r, 0.83 * h);
    oval(u, t, r, r * 0.57, shade(col, 1.2));
  }
  function shadow(x, y, w, h) {
    c.save();
    c.translate(x - 4, y + 3);
    c.scale(w, h);
    const g = c.createRadialGradient(0, 0, 0, 0, 0, 1);
    g.addColorStop(0, "#30463964");
    g.addColorStop(0.68, "#35594343");
    g.addColorStop(1, "#34573400");
    oval(0, 0, 1, 1, g);
    c.restore();
  }
  function tree(x, y, size, index) {
    c.save();
    c.translate(x, y);
    c.scale(size, size);
    shadow(-4, 0, 17, 6);
    edge([0, 0, 0], [0, 0, 19], "#8f6644", 4);
    const col = ["#51b577", "#239986", "#92c849", "#56b85c", "#f4b74f"][index % 5];
    const h = 13 + (index % 3) * 4;
    const g = c.createRadialGradient(5, -h - 13, 2, 1, -h - 7, h * 1.42);
    g.addColorStop(0, shade(col, 1.32));
    g.addColorStop(0.5, col);
    g.addColorStop(1, shade(col, 0.69));
    oval(0, -h - 7, 12, h, g);
    oval(5, -h - 15, 2.5, 3.5, "#fffcc535");
    c.restore();
  }
  function workshop() {
    box(0, 0, 0, 58, 37, 3, "#cfc4aa");
    box(0, 0, 3, 54, 33, 22, "#f5cd88");
    for (let x of [-19, -8, 3, 14]) box(x, 17, 14, 8, 1, 7, "#488299");
    box(-27, 0, 3, 2, 20, 15, steel);
    for (let z = 5; z < 18; z += 3) box(-28, 0, z, 1, 19, 1, "#a2c4d0");
    box(0, 0, 25, 58, 36, 3, teal);
    for (let x of [-18, 0, 18]) {
      box(x, 0, 28, 14, 27, 3, "#317a8e");
      box(x, 0, 31, 11, 24, 1, "#a4d9e6");
    }
    cylinder(17, -12, 29, 4, 19, cream);
    cylinder(17, -12, 42, 4.1, 4, "#fa7141");
  }
  function house(index) {
    const roofs = palette?.roofs || ["#f16b4b", "#449bc2", "#f2a335", "#478f9d", "#fa8058"];
    const roof = roofs[index % roofs.length];
    const h = index % 3 === 1 ? 31 : 22;
    box(0, 0, 0, 44, 32, 3, "#d6c7a4");
    box(0, 0, 3, 38, 27, h, cream);
    for (let z = 9; z < h + 2; z += 12) {
      for (let x of [-11, 10]) {
        box(x, 14, z, 9, 1, 7, "#46859b");
        edge([x, 14.7, z], [x, 14.7, z + 7], cream, 1);
        edge([x - 5, 15, z], [x + 5, 15, z], cream, 1.7);
      }
    }
    box(-19, 1, 3, 1, 9, 14, "#93583d");
    box(-21, 1, 17, 6, 13, 1.7, roof);
    box(-22, 1, 1, 7, 13, 2, "#fff3d1");
    const t = h + 3;
    face(
      [
        [-19, -13.5, t],
        [-19, 13.5, t],
        [-19, 0, t + 14],
      ],
      "#ffe6b6",
    );
    for (let side of [-1, 1]) {
      face(
        [
          [-22, 0, t + 15],
          [22, 0, t + 15],
          [22, side * 17, t - 1],
          [-22, side * 17, t - 1],
        ],
        shade(roof, side === 1 ? 1.04 : 0.84),
      );
      edge([-22, side * 17, t - 1], [22, side * 17, t - 1], shade(roof, 0.76), 2.4);
      edge([-22, 0, t + 15], [-22, side * 17, t - 1], shade(roof, 0.9), 2.6);
    }
    for (let x = -19; x < 21; x += 5) edge([x, 0, t + 15], [x, 17, t - 1], shade(roof, 1.14), 1);
    edge([-22, 0, t + 15], [22, 0, t + 15], shade(roof, 1.25), 2);
    if (index % 2) {
      for (let i = 0; i < 6; i++) {
        const x = -16 + i * 5,
          cloth = i % 2 ? cream : "#ef7549";
        face(
          [
            [x, 14, 16],
            [x + 5, 14, 16],
            [x + 5, 20, 13],
            [x, 20, 13],
          ],
          cloth,
        );
        box(x + 2.5, 20, 11, 5, 1, 2, cloth);
      }
    }
    box(12, 4, t + 9, 5, 5, 10, "#e5b689");
    box(12, 4, t + 19, 7, 7, 2, cream);
  }
  function insulator(x, y, z) {
    cylinder(x, y, z, 2, 6, dark);
    for (let i = 1; i < 7; i += 2) cylinder(x, y, z + i, 3, 1, "#8cbcd3");
  }
  function pole(nodes) {
    cylinder(0, 0, 0, 4, 7, steel);
    cylinder(0, 0, 7, 2.7, 43, "#b68759");
    edge([-12, 0, 44], [0, 0, 33], dark, 1.6);
    edge([12, 0, 44], [0, 0, 33], dark, 1.6);
    box(0, 0, 43, 34, 4, 3, dark);
    nodes.forEach((n) => insulator((n - 2) * 12, 0, 46));
  }
  function substation() {
    box(0, 0, 0, 106, 62, 4, "#a6b3ba", "#e2e4d9");
    box(0, -16, 4, 93, 23, 29, "#ffcb70");
    for (let x = -36; x <= 36; x += 12) box(x, -4, 13, 8, 1, 11, "#437497");
    box(0, -16, 33, 98, 27, 4, teal);
    for (const x of [32, 0, -32]) {
      cylinder(x, 12, 4, 12, 23, steel);
      for (let z = 9; z < 26; z += 4) cylinder(x, 12, z, 13, 1.7, "#a1b9c5");
      cylinder(x, 12, 27, 12, 3, gold);
      insulator(x, 12, 30);
    }
    for (const x of [-45, 45]) {
      box(x, 21, 4, 3, 3, 50, dark);
      insulator(x, 21, 54);
    }
    box(0, 21, 51, 96, 4, 4, steel);
    for (let x of [-23, 0, 23]) insulator(x, 21, 55);
  }
  function transformer(reg) {
    if (reg) {
      cylinder(0, 0, 0, 12, 24, steel);
      for (let z of [3, 20, 24]) cylinder(0, 0, z, 13, 2, "#93b7c3");
      insulator(0, 0, 26);
    } else {
      box(0, 0, 0, 44, 29, 4, dark);
      box(0, 0, 4, 36, 24, 22, steel);
      for (let i = -14; i <= 14; i += 4) box(i, 13, 6, 2, 4, 17, "#9cbac2");
      box(0, 0, 26, 40, 27, 3, "#b7cdd1");
      for (let i of [-12, 0, 12]) insulator(i, 0, 29);
    }
  }
  function poles(n) {
    return Array.from({ length: n }, (_, i) => (i - (n - 1) / 2) * 10);
  }
  function cabinet(on, n) {
    box(0, 0, 0, 30, 19, 4, dark);
    box(0, 0, 4, 27, 18, 26, "#e4eeee");
    for (const i of poles(n)) {
      box(i, 9, 6, 6, 1, 18, "#6693a6");
      insulator(i, -6, 30);
      insulator(i, 6, 30);
    }
    box(0, 10, 24, 24, 1.5, 4, on ? teal : "#9b9290");
  }
  function switchgear(d, row, progress) {
    const on = row.state,
      color = on ? "#37edb2" : gold;
    const angle = (on ? 1 - progress : progress) * 1.19;
    for (const x of poles(d.phases)) {
      const end = [x, -6 + 12 * Math.cos(angle), 37 + 12 * Math.sin(angle)];
      edge([x, -6, 37], end, dark, 4);
      edge([x, -6, 37], end, on ? "#fff198" : "#ffb86c", 2.4);
      oval(...project(...end), 2, 2, cream);
    }
    if (progress < 1) {
      c.save();
      c.globalAlpha = 0.7 * (1 - progress);
      c.beginPath();
      c.ellipse(0, -21, 20 + 23 * progress, 13 + 14 * progress, 0, 0, tau);
      c.strokeStyle = on ? "#00c796" : "#f69532";
      c.lineWidth = 3;
      c.stroke();
      c.restore();
    }
    oval(...project(-8, 12, 26), 2.5, 2.5, dark);
    oval(...project(-8, 12, 26), 1.7, 1.7, color);
  }
  function battery(d, row, soc, clock) {
    const power = -row.powers[0][0];
    const color = soc <= d.reserve + 1e-6 ? "#ff935d" : "#55ef98";
    for (let i = 0; i < 10; i++) {
      const x = -21 + i * 4.2;
      const fill = Math.min(1, Math.max(0, 10 * soc - i));
      if (fill > 0)
        face(
          [
            [x, 16, 12],
            [x + 3.3 * fill, 16, 12],
            [x + 3.3 * fill, 16, 23],
            [x, 16, 23],
          ],
          color,
        );
    }
    const x = 42 * d.reserve - 21;
    edge([x, 16, 10], [x, 16, 25], gold, 1.1);
    if (Math.abs(power) < 0.01) return;
    const sign = power > 0 ? -1 : 1;
    const speed = 0.65 + Math.min(1, Math.abs(power) / d.max_kw);
    for (let i = 0; i < 4; i++) {
      const x = sign * (-23 + 12 * (i + ((clock * speed) % 1)));
      const path = [project(x, -5, 35), project(x + sign * 4, 0, 35), project(x, 5, 35)];
      stroke(path, dark, 4);
      stroke(path, power > 0 ? "#ffe487" : "#8effd8", 2.5);
    }
  }
  function storage() {
    box(0, 0, 0, 70, 27, 4, dark);
    box(0, 0, 4, 68, 26, 29, "#f4fbf2");
    box(0, 0, 31, 69, 27, 3, teal);
    for (let i = -29; i <= 31; i += 4) box(i, 13, 6, 1, 1, 22, "#c2ded4");
    for (let z = 10; z < 25; z += 3) box(-34, 0, z, 2, 17, 1.2, dark);
    box(0, 14, 9, 46, 2, 17, dark);
    box(24, 14, 14, 3, 2, 7, dark);
    box(0, 0, 34, 58, 16, 1, dark);
  }
  function solar(kw) {
    box(0, 0, 0, 97, 58, 2, "#b4c59c");
    for (const y of [-16, 12]) {
      for (const x of [-34, -12, 10, 32]) {
        box(x, y, 2, 3, 3, 9, steel);
        const plate = (u, v) => [x + u, y + v, 15 - v * 0.47];
        face([plate(-10, -12), plate(10, -12), plate(10, 12), plate(-10, 12)], "#244780");
        for (let a = -10; a < 10; a += 5)
          for (let b = -12; b < 12; b += 6) {
            face(
              [
                plate(a + 0.5, b + 0.4),
                plate(a + 4.5, b + 0.4),
                plate(a + 4.5, b + 5.5),
                plate(a + 0.5, b + 5.5),
              ],
              kw > 1 ? "#447acd" : "#37538b",
            );
          }
        for (const a of [-10, 10]) edge(plate(a, -12), plate(a, 12), "#dceafa", 1);
        for (const b of [-12, 12]) edge(plate(-10, b), plate(10, b), "#dceafa", 1);
        if (kw > 180) edge(plate(-9, 0), plate(3, -11), "#b2dcff9e", 2.8);
      }
    }
    box(-43, 22, 2, 9, 10, 15, cream);
    box(-44, 27, 11, 7, 1, 3, kw > 1 ? teal : steel);
  }
  function office(index) {
    const offices = palette?.offices || ["#5096ad", "#387e89", "#b0805c", "#697fb6"];
    box(0, 0, 0, 42, 28, 4, steel);
    for (let z = 4; z < 47; z += 11) {
      box(0, 0, z, 36, 25, 9, offices[index % offices.length]);
      for (let x = -16; x < 18; x += 8) box(x, 13, z, 1.5, 1, 9, "#b4e0e7");
      for (let y = -9; y < 12; y += 6) box(-18, y, z, 1, 1.5, 9, "#a1c8cf");
      box(0, 0, z + 9, 39, 28, 2, cream);
    }
    box(5, 0, 48, 15, 12, 6, steel);
    cylinder(5, 0, 54, 4, 2, dark);
    box(-20, 0, 11, 9, 17, 2, gold);
  }
  function shop() {
    box(0, 0, 0, 44, 31, 3, "#cebca4");
    box(0, 0, 3, 42, 28, 22, "#ffe7b4");
    box(0, 14, 5, 36, 1, 12, "#548799");
    box(-21, 1, 3, 1, 12, 14, dark);
    box(0, 0, 25, 45, 31, 3, "#dc7050");
    box(0, 1, 28, 38, 22, 1, "#ffe1bb");
    for (let x = -20; x < 20; x += 5) {
      const col = x % 2 ? "#fe6747" : cream;
      face(
        [
          [x, 14, 21],
          [x + 5, 14, 21],
          [x + 5, 22, 17],
          [x, 22, 17],
        ],
        col,
      );
      box(x + 2.5, 22, 14, 5, 1, 3, col);
    }
    box(-16, 17, 3, 7, 6, 5, teal);
    box(13, 17, 3, 7, 6, 5, gold);
  }
  function plate(x, y, text, color) {
    c.font = "bold 14px sans-serif";
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillStyle = color;
    c.fillText(text, x, y);
  }
  function converter(q) {
    // 双柜、顶置散热器和 Q 方向牌，与带闸刀的电容柜分开。
    box(0, 0, 0, 45, 25, 4, dark);
    for (const x of [-10, 10]) {
      box(x, 0, 4, 19, 21, 32, "#a6a1cf");
      box(x, 0, 36, 19, 21, 3, "#514675");
      cylinder(x, 0, 39, 7, 2, dark);
      for (let i = -4; i <= 4; i += 4) edge([x + i, -4, 42], [x + i, 4, 42], cream, 1);
    }
    c.fillStyle = "#382f62";
    c.beginPath();
    c.roundRect(-12, -24, 36, 19, 4);
    c.fill();
    const symbol = q == null ? "?" : q === 0 ? "0" : q > 0 ? "↑" : "↓";
    plate(6, -14, "Q " + symbol, cream);
  }
  function device(desc, row, index, badge) {
    const draw = {
      Load: () => ({ 工厂: workshop, 办公楼: office, 商铺: shop, 住宅: house })[desc.profile](index),
      SVG: () => converter(badge?.value),
      PVSystem: () => solar(-row.powers[0][0]),
      Bus: () => pole(desc.nodes),
      Vsource: substation,
      Transformer: () => transformer(desc.link),
      Capacitor: () => cabinet(row.state, desc.phases),
      Storage: () => storage(),
      Generator: () => {
        cylinder(0, 0, 0, 10, 4, steel);
        cylinder(0, 0, 4, 3, 90, "#edf8ff");
        box(0, 0, 93, 12, 19, 8, cream);
      },
      Line: () => {
        box(0, 0, 0, 28, 17, 13, steel);
        for (const x of [-10, 10]) insulator(x, 0, 13);
        edge([-10, 0, 20], [10, 0, row.closed ? 20 : 32], row.closed ? teal : gold, 5);
      },
    };
    const kind = badge?.kind || desc.kind;
    if (draw[kind]) draw[kind]();
    else box(0, 0, 0, 28, 20, 24, steel);
  }
  return { device, switchgear, battery, stroke, oval, shadow, tree, box };
}

export function landscape(c, points, dense = false) {
  const { tree, stroke, oval, box } = painter(c);
  // 圆角台地边界与环形绿道只用于布景。
  function curve(vertices) {
    const p = new Path2D(),
      last = vertices.at(-1);
    let [x, y] = vertices[0];
    p.moveTo((last[0] + x) / 2, (last[1] + y) / 2);
    vertices.forEach(([x, y], i) => {
      const [u, v] = vertices[(i + 1) % vertices.length];
      p.quadraticCurveTo(x, y, (x + u) / 2, (y + v) / 2);
    });
    p.closePath();
    return p;
  }
  const island = curve([
    [-737, -81],
    [-427, -345],
    [-230, -406],
    [113, -354],
    [487, -300],
    [650, -207],
    [767, 99],
    [723, 223],
    [478, 304],
    [99, 430],
    [-225, 453],
    [-545, 368],
    [-600, 203],
  ]);
  function rim(path, y, w, col, fill) {
    c.save();
    c.translate(0, y);
    c.lineWidth = w;
    c.strokeStyle = col;
    c.stroke(path);
    if (fill) {
      c.fillStyle = fill;
      c.fill(path);
    }
    c.restore();
  }
  rim(island, 28, 56, "#ffffff4f");
  rim(island, 26, 31, "#69c7cd", "#8acfd7");
  rim(island, 24, 20, "#c89664", "#d4a46e");
  rim(island, 14, 24, "#efc687", "#efc687");
  rim(island, 4, 21, "#81bc71");
  const lawn = c.createLinearGradient(70, -420, -12, 400);
  lawn.addColorStop(0, "#e3ec9c");
  lawn.addColorStop(0.46, "#b8e08e");
  lawn.addColorStop(1, "#a1d688");
  rim(island, 0, 17, lawn, lawn);
  c.save();
  c.clip(island);
  let seed = 317;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 3600; i++) {
    const x = rand() * 1500 - 750,
      y = rand() * 900 - 450;
    oval(x, y, 1 + rand() * 3, 1.1, i % 2 ? "#faffb460" : "#5cb57148");
  }
  c.save();
  if (dense) {
    c.translate(-230, -235);
    c.scale(0.32, 0.32);
  }
  const pond = curve([
    [24, -233],
    [194, -304],
    [374, -231],
    [313, -164],
    [207, -182],
    [119, -114],
    [34, -149],
  ]);
  rim(pond, 0, 17, "#ffedb0");
  rim(pond, 0, 7, "#7ed5d0", "#63c8d1");
  c.save();
  c.clip(pond);
  for (let i = 0; i < 46; i++) {
    const x = rand() * 370,
      y = -290 + rand() * 175;
    stroke(
      [
        [x, y],
        [x + rand() * 15 + 2, y],
      ],
      "#ecffff90",
      2,
    );
  }
  c.restore();
  // 小码头和两艘帆船。
  for (let i = 0; i < 7; i++) box(130 + i * 4, -138 - i * 2, 1, 4, 14, 2, "#b58054");
  for (const [x, y] of [
    [182, -218],
    [258, -202],
  ]) {
    oval(x - 3, y + 3, 17, 4, "#388f9d75");
    stroke(
      [
        [x - 14, y],
        [x + 15, y],
        [x + 8, y + 5],
        [x - 11, y + 4],
      ],
      null,
      0,
      [],
      cream,
    );
    stroke(
      [
        [x, y - 27],
        [x, y - 2],
        [x + 13, y - 3],
      ],
      null,
      0,
      [],
      "#fffdf4",
    );
    stroke(
      [
        [x - 2, y - 21],
        [x - 12, y - 3],
        [x - 2, y - 2],
      ],
      null,
      0,
      [],
      "#ff9064",
    );
  }
  c.restore();
  const roads = [
    [
      [-730, 21],
      [-517, -7],
      [-321, -40],
      [-85, -71],
      [272, -118],
      [620, -174],
      [748, -188],
    ],
    [
      [-587, 304],
      [-245, 257],
      [86, 280],
      [341, 239],
      [748, 175],
    ],
    [
      [-456, -360],
      [-328, -129],
      [-209, 101],
      [-145, 249],
      [-37, 466],
    ],
    [
      [-145, -447],
      [-55, -268],
      [46, -64],
      [184, 267],
      [264, 433],
    ],
    [
      [321, -358],
      [413, -143],
      [556, 206],
      [596, 321],
    ],
  ];
  for (const [width, col] of [
    [34, "#95c87a"],
    [32, "#f8f1cf"],
    [23, "#acb8ac"],
    [20, "#bcc3b5"],
  ]) {
    roads.forEach((path) => stroke(path, col, width));
  }
  roads.forEach((path) => stroke(path, "#fff8d9", 1.7, [11, 10]));
  for (const [x, y] of [
    [-390, -27],
    [196, -107],
    [-201, 254],
    [406, 224],
    [581, -168],
  ]) {
    for (let i = 0; i < 5; i++)
      stroke(
        [
          [x + i * 3 - 6, y - 8],
          [x + i * 3 - 3, y + 8],
        ],
        cream,
        1.7,
      );
  }
  for (const [x, y, col] of [
    [-427, -16, gold],
    [345, -124, "#ff6b48"],
    [307, 241, teal],
    [-330, 265, cream],
  ]) {
    c.save();
    c.translate(x, y);
    c.rotate(0.23);
    box(0, 0, 1, 19, 10, 5, col);
    box(0, 0, 6, 11, 9, 4, dark, cream);
    c.restore();
  }
  c.restore();
  for (const [x, y] of [
    [-487, -122],
    [-393, -169],
    [-480, -81],
    [-412, -126],
  ]) {
    for (let i = 0; i < 9; i++) box(x + i * 4, y + i * 3.2, 0, 77, 8, 2, i % 2 ? "#9cbf47" : "#ebbc61");
  }
  const trees = [];
  for (const [x, y, n] of [
    [-544, -82, 16],
    [-340, -270, 20],
    [-214, -358, 8],
    [-50, -292, 10],
    [68, -99, 5],
    [294, -293, 9],
    [470, -241, 9],
    [329, -169, 6],
    [-92, 116, 9],
    [-324, 139, 8],
    [-519, 192, 10],
    [466, 107, 6],
    [679, 56, 5],
    [437, 270, 7],
    [-22, 357, 6],
    [-280, 343, 5],
    [365, -17, 5],
    [333, 310, 6],
    [29, 308, 4],
    [-414, -111, 6],
  ]) {
    for (let i = 0; i < n; i++) {
      const a = x + rand() * 110 - 55,
        b = y + rand() * 52 - 26;
      if (
        c.isPointInPath(island, 1600 + 2 * a, 1000 + 2 * b) &&
        !c.isPointInPath(pond, 1600 + 2 * a, 1000 + 2 * b) &&
        !points.some(([u, v]) => Math.abs(a - u) < 51 && Math.abs(b - v) < 43)
      )
        trees.push([a, b, 0.53 + rand() * 0.63, i % 8 === 4 ? 4 : i % 4]);
    }
  }
  trees.sort((a, b) => a[1] - b[1]).forEach((t) => tree(...t));
}
