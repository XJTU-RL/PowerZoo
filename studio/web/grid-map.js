import { painter } from "./art.js";
import { robot } from "./archipelago.js";
import { plant, transformer } from "./grid-plant.js";
import { flowReading, stations } from "./holds.js";
import { demoGrid, parseGrid, gridAt } from "./grid-data.js";

const nodes = [
  null,
  [540, 559],
  [126, 145],
  [954, 145],
  [540, 445],
  [258, 416],
  [822, 416],
  [258, 220],
  [540, 175],
  [822, 220],
];
const links = [
  [4, 5, 50],
  [4, 6, 50],
  [5, 7, 100],
  [6, 9, 100],
  [7, 8, 50],
  [8, 9, 100],
  [1, 4],
  [2, 7],
  [3, 9],
];
const ports = [
  [8, 540, 69],
  [6, 973, 416],
  [5, 107, 416],
];
const generators = [null, [540, 640], [104, 93], [976, 93]];
const navy = "#173f5a",
  mint = "#08796d";
const fmt = (v, n = 3) =>
  Number.isFinite(v) ? Number(v.toFixed(n)).toFixed(n) : "缺测";

function tag(c, x, y, text, bg = navy, size = 16, color = "white") {
  c.save();
  c.font = "bold " + size + "px system-ui";
  const width = c.measureText(text).width + 22;
  c.beginPath();
  c.roundRect(x - width / 2, y - size / 2 - 7, width, size + 14, 11);
  c.fillStyle = bg;
  c.fill();
  c.textAlign = "center";
  c.textBaseline = "middle";
  c.fillStyle = color;
  c.fillText(text, x, y);
  c.restore();
}
function island(c, x, y, w, h) {
  const { oval, tree } = painter(c);
  oval(x, y + 19, w + 4, h + 3, "#34869844");
  for (const [dy, col] of [
    [13, "#927152"],
    [8, "#e7b378"],
    [4, "#5aaf76"],
    [0, "#c8e993"],
  ]) {
    oval(x, y + dy, w, h, col);
  }
  tree(x - w * 0.73, y, 0.67, 1);
  tree(x + w * 0.71, y + 2, 0.57, 3);
}
function arrows(c, a, b, p, time, color = "#08776e") {
  if (!Number.isFinite(p) || Math.abs(p) < 1e-6) return;
  const dx = b[0] - a[0],
    dy = b[1] - a[1],
    length = Math.hypot(dx, dy);
  const count = Math.max(1, Math.floor(length / 58));
  c.save();
  c.translate(...a);
  c.rotate(Math.atan2(dy, dx));
  for (let i = 0; i < count; i++) {
    const t = ((i + 0.5 + time * 1.4) % count) / count;
    c.save();
    c.translate(24 + (p > 0 ? t : 1 - t) * (length - 48), 0);
    if (p < 0) c.rotate(Math.PI);
    painter(c).stroke(
      [
        [8, 0],
        [-6, 6],
        [-4, 0],
        [-6, -6],
        [8, 0],
      ],
      "white",
      1.6,
      [],
      color,
    );
    c.restore();
  }
  c.restore();
}
function terrain(c) {
  const { oval, stroke, tree } = painter(c);
  const gradient = c.createLinearGradient(0, 0, 0, 690);
  gradient.addColorStop(0, "#e1f7ff");
  gradient.addColorStop(1, "#92d9e4");
  c.fillStyle = gradient;
  c.fillRect(0, 0, 1080, 690);
  for (let i = 0; i < 95; i++) {
    const x = (i * 397) % 1080,
      y = (i * 137) % 690;
    stroke(
      [
        [x, y],
        [x + 8, y - 2],
        [x + 16, y],
      ],
      "#ffffff90",
      2,
    );
  }
  for (const [a, b] of links) {
    stroke([nodes[a], nodes[b]], "#66acb7", 24);
    stroke([nodes[a], nodes[b]], "#fff6df", 19);
    stroke([nodes[a], nodes[b]], "#8aaca9", 13);
  }
  for (const [x, y] of [generators[1], generators[2], generators[3]])
    island(c, x, y, 99, 34);
  for (const [, x, y] of ports) island(c, x, y, 93, 36);
  for (const i of [4, 5, 6, 7, 8, 9]) {
    const [x, y] = nodes[i];
    oval(x, y + 6, 44, 21, "#619e74");
    oval(x, y, 44, 21, "#bddd86");
    tree(x - 33, y + 4, 0.49, 2);
  }
  island(c, 540, 326, 116, 46);
  for (const [bus, x, y] of ports) stroke([nodes[bus], [x, y]], "#385775", 5);
  for (const [a, b] of links) stroke([nodes[a], nodes[b]], "#315c74", 4);
  for (const i of [1, 2, 3]) stroke([generators[i], nodes[i]], navy, 5);
}

export async function readGridFile(file) {
  if (file.size > 16 * 1024 * 1024) throw Error("主网文件超过 16 MiB");
  return { file, data: parseGrid(JSON.parse(await file.text())) };
}

export function gridMap(
  enter,
  update,
  $ = document.getElementById.bind(document),
) {
  const canvas = $("gridCanvas"),
    c = canvas.getContext("2d"),
    bg = document.createElement("canvas");
  let dataset = null,
    sourceFile = null,
    rev = 0,
    chosen = "G1",
    current,
    targets = [];
  const select = $("asset");
  select.replaceChildren();
  for (const id of [
    "G1",
    "G2",
    "G3",
    ...nodes.slice(1).map((_, i) => "Bus " + (i + 1)),
    ...links.map(([a, b]) => a + "-" + b),
  ])
    select.add(new Option(id.includes("-") ? "支路 " + id : id, id));
  select.onchange = () => {
    chosen = select.value;
    update(chosen);
  };
  function detail(data) {
    if (chosen.startsWith("G")) {
      const g = data?.generators?.[chosen];
      return (
        chosen +
        " · Bus " +
        chosen[1] +
        " · " +
        (chosen === "G1" ? "平衡机" : "PV 机组") +
        " ｜ 有功 " +
        fmt(g?.p_mw) +
        " MW · 无功 " +
        fmt(g?.q_mvar) +
        " Mvar · 转速 " +
        fmt(g?.speed_pu, 5) +
        " pu · 频率 " +
        fmt(g?.hz, 5) +
        " Hz"
      );
    }
    if (chosen.startsWith("Bus")) {
      const n = Number(chosen.slice(4)),
        adj = links
          .filter((e) => e.slice(0, 2).includes(n))
          .map(([a, b]) => (a === n ? b : a));
      return (
        chosen +
        " · 额定 " +
        ([0, 16.5, 18, 13.8][n] ?? 230) +
        " kV · 相邻母线 " +
        adj.join("、") +
        (ports.some((p) => p[0] === n)
          ? " · " + stations[ports.findIndex((p) => p[0] === n)]
          : "")
      );
    }
    const [a, b, km] = links.find(([a, b]) => a + "-" + b === chosen);
    return (
      (km ? "输电线 " + km + " km" : "升压变压器") +
      " · Bus " +
      a +
      " → " +
      b +
      " 有功 " +
      fmt(data?.flows?.[chosen]) +
      " MW"
    );
  }
  function paint(time) {
    if (!current) return;
    const { f, data, display, event, dispatch } = current;
    const w = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2));
    if (!w) return;
    if (
      w !== bg.width ||
      !bg.height ||
      canvas.width !== w ||
      !bg.dataset.ready
    ) {
      canvas.width = bg.width = w;
      canvas.height = bg.height = Math.round((w * 690) / 1080);
      const g = bg.getContext("2d");
      g.scale(w / 1080, w / 1080);
      terrain(g);
      bg.dataset.ready = "1";
    }
    c.drawImage(bg, 0, 0);
    c.save();
    c.scale(w / 1080, w / 1080);
    const { stroke, oval, device } = painter(c);
    targets = [];
    for (const [a, b, km] of links) {
      const id = a + "-" + b,
        from = nodes[a],
        to = nodes[b],
        x = (from[0] + to[0]) / 2,
        y = (from[1] + to[1]) / 2;
      if (chosen === id) stroke([from, to], "#f09428", 6);
      const mw = data?.flows?.[id];
      if (display.particles) arrows(c, from, to, mw, time);
      if (!km) transformer(c, x, y + 5);
      else
        tag(
          c,
          x + (a === 5 ? -48 : a === 6 ? 48 : 0),
          y + (a === 5 || a === 6 ? 0 : a === 4 ? 29 : -28),
          Number.isFinite(mw) ? fmt(Math.abs(mw), 1) + " MW" : km + " km",
          "#ffffffee",
          14,
          navy,
        );
      targets.push([x, y, 44, 27, id]);
      if (km)
        targets.push([
          x + (a === 5 ? -48 : a === 6 ? 48 : 0),
          y + (a === 5 || a === 6 ? 0 : a === 4 ? 29 : -28),
          42,
          16,
          id,
        ]);
    }
    ports.forEach(([bus, x, y], i) => {
      const site = f.sites[i],
        flow = flowReading(f, i);
      if (display.particles)
        arrows(
          c,
          nodes[bus],
          [x, y],
          flow.kw,
          time,
          flow.kind === "pcc" ? "#1661c2" : "#8743bf",
        );
      if (dispatch && Math.abs(site.request) > 1e-6) {
        const end = nodes[bus],
          start = [540, 312];
        stroke([start, end], "#cd7d28", 2, [6, 6]);
        arrows(c, start, end, 1, time, "#dd741b");
      }
      c.save();
      c.translate(x, y);
      c.scale(0.7, 0.7);
      device({ kind: "Load", profile: "办公楼" }, { powers: [[NaN]] }, i);
      c.restore();
      tag(c, x, y + 16, stations[i] + " ↗", mint);
      tag(
        c,
        x,
        y + 48,
        "实交 " + display.power(site.delivered) + " " + display.unit,
        "#ffffffef",
        15,
        mint,
      );
      targets.push([x, y, 94, 60, "port" + i]);
    });
    for (let i = 1; i <= 3; i++) {
      const [x, y] = generators[i],
        g = data?.generators?.["G" + i];
      plant(c, x, y, i, time, g?.speed_pu ?? null);
      tag(
        c,
        i === 1 ? 723 : x,
        i === 1 ? 624 : 22,
        "G" +
          i +
          " · " +
          (Number.isFinite(g?.p_mw) ? fmt(g.p_mw, 2) + " MW" : "未测"),
        chosen === "G" + i ? "#126cc1" : navy,
      );
      targets.push(
        [x, y - 25, 83, 52, "G" + i],
        [i === 1 ? 723 : x, i === 1 ? 624 : 22, 75, 16, "G" + i],
      );
    }
    nodes.slice(1).forEach(([x, y], i) => {
      const n = i + 1;
      if (event?.bus === n) {
        oval(x, y, 51 + 4 * Math.sin(time * 4), 30, "#ff663c77");
        tag(c, x, y + 67, event.text, "#bb4221");
      }
      tag(c, x, y, "Bus " + n, chosen === "Bus " + n ? "#1467d7" : navy, 15);
      targets.push([x, y, 36, 17, "Bus " + n]);
    });
    robot(c, 540, 299, "#196dc3", 1.1, time);
    if (display.shiftLabel) tag(c, 540, 386, display.shiftLabel(f), "#405785");
    tag(c, 540, 345, display.controller || "调度智能体", navy, 16);
    c.restore();
  }
  function hit(e) {
    const rect = canvas.getBoundingClientRect(),
      x = ((e.clientX - rect.left) * 1080) / rect.width,
      y = ((e.clientY - rect.top) * 690) / rect.height;
    const label = targets.findLast(
      ([a, b, w, h]) => Math.abs(x - a) < w && Math.abs(y - b) < h,
    );
    if (label) return label[4];
    for (const [a, b] of links) {
      const [u, v] = nodes[a],
        dx = nodes[b][0] - u,
        dy = nodes[b][1] - v;
      const t = ((x - u) * dx + (y - v) * dy) / (dx * dx + dy * dy);
      if (t >= 0 && t <= 1 && Math.hypot(x - u - t * dx, y - v - t * dy) < 12)
        return a + "-" + b;
    }
  }
  canvas.onpointermove = (e) =>
    (canvas.style.cursor = hit(e) ? "pointer" : "default");
  canvas.onclick = (e) => {
    const id = hit(e);
    if (!id) return;
    if (id.startsWith("port")) return enter(id.slice(4));
    select.value = chosen = id;
    update(chosen);
  };
  $("gridImport").onclick = () => $("gridFile").click();
  $("gridFile").onchange = async (e) => {
    const token = ++rev,
      file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      const next = await readGridFile(file);
      if (token !== rev) return;
      reset(next);
      update();
    } catch (err) {
      if (token === rev) $("gridError").textContent = err.message;
    }
  };
  function reset(source = null) {
    rev++;
    dataset = source?.data ?? null;
    sourceFile = source?.file ?? null;
    $("gridError").textContent = "";
  }
  $("gridClear").onclick = () => {
    reset();
    update();
  };
  return {
    reset,
    file: () => sourceFile,
    revision: () => rev,
    paint,
    choose(id) {
      select.value = chosen = id;
    },
    readings(frames) {
      if (!dataset) return frames[0].synthetic ? frames.map(demoGrid) : null;
      return frames.trace
        ? frames.trace.map(([t]) => gridAt(dataset, t))
        : frames.map((f) => gridAt(dataset, f.t));
    },
    render(f, meta, t, display, time) {
      const data = dataset
        ? gridAt(dataset, t)
        : f.synthetic
          ? demoGrid(f)
          : null;
      const active = meta && t >= meta.event.start_s && t < meta.event.stop_s;
      const event = f.gridEvent?.kw
        ? { bus: f.gridEvent.bus, text: "扰动 " + f.gridEvent.kw + " kW" }
        : Number.isFinite(data?.disturbance_mw) && data.disturbance_mw >= 0.01
          ? { bus: 6, text: "示意 +" + fmt(data.disturbance_mw, 2) + " MW" }
          : active
            ? { bus: meta.event.bus, text: "扰动 " + meta.step_mw + " MW" }
            : null;
      const dispatch =
        !!f.synthetic ||
        (f.issued != null && meta?.arm !== "droop" && meta?.arm !== "none");
      current = { data, f, display, event, dispatch };
      $("gridSource").textContent = dataset
        ? "外部主网 · " +
          { synthetic: "合成", observed: "声明实测", simulation: "仿真" }[
            dataset.source
          ] +
          (data ? " · 未核验" : " · 时段外")
        : f.synthetic
          ? "合成演示 · 未求解"
          : meta?.frequency_source === "coi"
            ? "等值工况 · 接线示意"
            : "未导入主网独立量测";
      $("gridClear").hidden = !dataset;
      $("gridDetail").textContent = detail(data);
      $("machineRows").innerHTML = [1, 2, 3]
        .map((i) => {
          const g = data?.generators?.["G" + i];
          return (
            "<tr><td>G" +
            i +
            "</td>" +
            [g?.p_mw, g?.q_mvar, g?.speed_pu, g?.hz]
              .map((v) => "<td>" + fmt(v) + "</td>")
              .join("") +
            "</tr>"
          );
        })
        .join("");
      $("gridEvent").textContent = event
        ? "Bus " + event.bus + " · " + event.text
        : meta
          ? t < meta.event.start_s
            ? "扰动前稳态"
            : "扰动后恢复"
          : "未提供主网扰动记录";
      const request = f.systemRequest ?? data?.demand_kw;
      $("gridDemand").textContent =
        "系统请求 " +
        (Number.isFinite(request)
          ? display.power(request) + " " + display.unit
          : "缺测") +
        " · 三站分配合计 " +
        display.power(f.sites.reduce((a, s) => a + s.request, 0)) +
        " " +
        display.unit;
      paint(time);
    },
  };
}
