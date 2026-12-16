import { createRunSummary } from "./run-summary.js";
import {
  adaptRecording,
  adaptVisualization,
  projectMap,
  readingText,
  unitSeries,
  comparison,
  fmt,
  owner,
  sources,
} from "./visualization-data.js";
import { createView } from "./feeder-view.js";
import { createPlaybackClock } from "./playback-clock.js";
import { createPairedPlot } from "./paired-plot.js";
import { createUnitSeries } from "./unit-series.js";

const show = (v) =>
  v == null
    ? "缺测"
    : Array.isArray(v)
      ? "[" + v.map(show).join(", ") + "]"
      : typeof v === "object" || typeof v === "string" || typeof v === "boolean"
        ? JSON.stringify(v)
        : fmt(v);
const stamp = (t) => (Number.isFinite(t) ? fmt(t) + " s" : "未记录");
const opt = (label, value) => new Option(label, value);

function evidence(frame, network, id, increment) {
  const state = frame.networks[network],
    r = state.readings[id];
  const agent =
    r?.agent_id && Object.hasOwn(state.agents ?? {}, r.agent_id)
      ? state.agents[r.agent_id]
      : null;
  const status = !r?.agent_id
    ? ""
    : r.active === false
      ? " · 无可选有功偏好"
      : r.active === true
        ? " · 可选有功偏好"
        : "";
  return [
    [
      "派单 → 执行 → 到账",
      [frame.issued_s, frame.t_s, frame.received_s].map(stamp).join(" → "),
    ],
    ["设备控制者", owner(r) + status],
    [
      increment ? "增量目标 / 执行设定" : "目标 / 执行设定",
      fmt(r?.target_kw) +
        " kW / " +
        fmt(r?.set_kw) +
        " kW · " +
        fmt(r?.set_kvar) +
        " kvar",
    ],
    ["端口及状态", readingText(r)],
    ["观测 / 动作", show(agent?.observation) + " / " + show(agent?.action)],
    ["奖励 / 信用", show(agent?.reward) + " / " + show(agent?.credit)],
    ...(increment
      ? [
          [
            "本站订单 / PCC 实交",
            fmt(state.order) + " kW / " + fmt(state.delivered) + " kW",
          ],
        ]
      : []),
  ];
}

function makePane(root, run, pick, camera) {
  const pane = document.createElement("div");
  pane.className = "viz-pane";
  pane.innerHTML = `<div class="viz-label"></div>
 <div class="viewport"><canvas aria-label="网络沙盘，可缩放和平移"></canvas><div class="flow-hud"></div>
 <div class="camera"><button aria-label="缩小">−</button><button aria-label="放大">＋</button><button>全景</button></div></div>
 <div class="viz-weather"></div><dl></dl>`;
  root.append(pane);
  pane.firstElementChild.textContent = [run.id, sources[run.source], run.note]
    .filter(Boolean)
    .join(" · ");
  const view = createView(pane.querySelector("canvas"), pick, (s) =>
    camera(view, s),
  );
  const [minus, plus, fit] = pane.querySelectorAll(".camera button");
  minus.onclick = () => view.zoom(0.8);
  plus.onclick = () => view.zoom(1.25);
  fit.onclick = view.fit;
  const dl = pane.querySelector("dl"),
    hud = pane.querySelector(".flow-hud"),
    climate = pane.querySelector(".viz-weather");
  const cells = [];
  function render(frame, network, id, devices, switches) {
    const model = projectMap(devices, frame, network, switches);
    const w = model.weather;
    const bus = devices[id].parents[0];
    hud.textContent = [id, bus, stamp(frame.t_s)].filter(Boolean).join("\n");
    climate.hidden = !w;
    climate.textContent = w
      ? [
          "气温 " + fmt(w.temp_c) + " °C",
          "云量 " + fmt(w.cloud_pct) + "%",
          "风 " + fmt(w.wind_mps) + " m/s · " + fmt(w.wind_deg) + "°",
          "辐照 " + fmt(w.poa_wm2) + " W/m²",
          "光伏 " + fmt(w.pv_kw) + " kW",
          "风电 " + fmt(w.wind_kw) + " kW",
        ].join("　")
      : "";
    evidence(frame, network, id, run.increment).forEach(([label, value], i) => {
      if (!cells[i]) {
        const dt = document.createElement("dt");
        dt.textContent = label;
        cells[i] = document.createElement("dd");
        dl.append(dt, cells[i]);
      }
      cells[i].textContent = value;
    });
    view.update(model);
  }
  return { view, render, run };
}

export function visualization(root, pauseHost, host) {
  root.innerHTML = `<div class="viz-tools">
 <button data-k="close">← 返回调频沙盘</button>
 <strong>通用实验回放</strong>
 <button data-k="load">导入网络与量测</button><input type="file" hidden accept=".json" aria-label="通用实验文件">
 <button data-k="host">当前调频对比</button><button data-k="example">双网示例</button><button data-k="recording">单网录制对比</button>
 <a href="/visualization.json" download>下载协议示例</a></div>
 <p role="alert"></p>
 <div class="viz-body" hidden>
 <div class="viz-tools"><label>网络 <select data-k="network"></select></label>
 <label>元件 <select data-k="device"></select></label>
 <label>基准 <select data-k="reference"></select></label>
 <label>对照 <select data-k="comparison"></select></label></div>
 <div class="viz-tools viz-time">
 <button data-k="prev" aria-label="上一执行帧">◀</button><button data-k="play">播放</button><button data-k="next" aria-label="下一执行帧">▶</button>
 <input data-k="seek" type="range" min="0" step="1" aria-label="通用执行时刻"><strong data-k="time"></strong>
 <select data-k="speed" aria-label="通用回放速度"></select></div>
 <div class="viz-tools viz-layers"></div>
 <div class="viz-maps"></div>
 <p>端口功率按流入元件为正。光储标签及曲线按向母线注入为正。奖励和信用沿用文件定义，不能单凭功率差推断贡献。</p>
 <div data-k="pair"></div><div data-k="summary" hidden></div><p data-k="unitTitle" hidden></p><div data-k="unit"></div>
 </div>`;
  const el = (k) => root.querySelector('[data-k="' + k + '"]');
  const body = root.querySelector(".viz-body"),
    maps = root.querySelector(".viz-maps"),
    error = root.querySelector("[role=alert]"),
    file = root.querySelector("input[type=file]");
  const network = el("network"),
    device = el("device"),
    a = el("reference"),
    b = el("comparison"),
    speed = el("speed"),
    slider = el("seek");
  let data,
    panes = [],
    index = 0,
    series,
    ticket = 0;
  const clock = createPlaybackClock({
    move: render,
    onPlaying: (playing) =>
      (el("play").textContent = playing ? "暂停" : "播放"),
  });
  const switches = {};
  for (const [key, label] of Object.entries({
    heat: "电压热图",
    flow: "有功流向",
    values: "功率与电压",
    weather: "分区天气",
    agents: "智能体",
  })) {
    const btn = document.createElement("button");
    switches[key] = true;
    btn.textContent = label;
    btn.setAttribute("aria-pressed", "true");
    btn.onclick = () => {
      switches[key] = !switches[key];
      btn.setAttribute("aria-pressed", String(switches[key]));
      render(index);
    };
    root.querySelector(".viz-layers").append(btn);
  }
  const paired = createPairedPlot(el("pair"), seek, fmt);
  const summary = createRunSummary(el("summary"), (run, i, key) => {
    clock.pause();
    if (+b.value !== run) {
      b.value = run;
      mount();
    }
    paired.select(key, "all");
    seek(i);
  });
  el("pair").addEventListener("change", () =>
    summary.select(paired.selection()?.metric),
  );
  const unit = createUnitSeries(el("unit"), seek);
  function render(i) {
    index = i;
    slider.value = i;
    el("time").textContent =
      stamp(data.times[i]) + " · " + (i + 1) + " / " + data.times.length;
    el("prev").disabled = i === 0;
    el("next").disabled = i === data.times.length - 1;
    for (const pane of panes)
      pane.render(
        pane.run.frames[i],
        network.value,
        device.value,
        data.catalogs.get(network.value),
        switches,
      );
    unit(series, i);
    paired.paint(i);
    summary.paint(i);
  }
  function seek(i) {
    clock.pause();
    render(i);
  }
  function pick(id, focus = false) {
    device.value = id;
    for (const { view } of panes) focus ? view.focus(id) : view.select(id);
    const n = network.value;
    series = unitSeries(data.runs[+a.value], n, id, data.catalogs.get(n)[id]);
    el("unitTitle").hidden = !series;
    el("unitTitle").textContent = "单设备量测 · " + data.runs[+a.value].id;
    render(index);
    const channels =
      data.runs.length > 1 ? comparison(data, n, id, +a.value, +b.value) : null;
    paired.load(channels, index);
    summary.load(
      channels,
      data.runs,
      n,
      id,
      +a.value,
      +b.value,
      index,
      paired.selection()?.metric,
    );
  }
  function camera(origin, state) {
    for (const { view } of panes) if (view !== origin) view.camera(state);
  }
  function openNetwork(preferred) {
    const catalog = data.catalogs.get(network.value);
    const ids = Object.keys(catalog);
    device.replaceChildren(...ids.map((id) => opt(id, id)));
    for (const { view } of panes)
      view.open(
        network.value,
        catalog,
        data.layoutName === "feeder" ? undefined : data.layoutName,
      );
    pick(
      (typeof preferred === "string" && Object.hasOwn(catalog, preferred)
        ? preferred
        : null) ??
        ids.find((id) => catalog[id].kind === "Storage") ??
        ids.find((id) => catalog[id].kind === "PVSystem") ??
        ids[0],
    );
  }
  function resetPanes() {
    for (const p of panes) p.view.destroy();
    panes = [];
    maps.replaceChildren();
  }
  function mount() {
    resetPanes();
    const runs =
      data.runs.length > 1
        ? [data.runs[+a.value], data.runs[+b.value]]
        : [data.runs[0]];
    maps.classList.toggle("dual", runs.length > 1);
    panes = runs.map((run) => makePane(maps, run, pick, camera));
    openNetwork(device.value);
  }
  function install(next, pair) {
    clock.pause();
    data = next;
    index = 0;
    body.hidden = false;
    slider.max = data.times.length - 1;
    el("play").disabled = data.times.length < 2;
    const rates = [0.25, 1, 2, 5, 10, 60, 600, 3600, 7200];
    speed.replaceChildren(...rates.map((v) => opt(v + "×", v)));
    speed.value = data.times[1] - data.times[0] >= 600 ? "3600" : "1";
    network.replaceChildren(
      ...Array.from(data.catalogs.keys(), (n) => opt(n, n)),
    );
    device.replaceChildren();
    for (const select of [a, b])
      select.replaceChildren(...data.runs.map((r, i) => opt(r.id, i)));
    b.parentElement.hidden = data.runs.length === 1;
    a.selectedIndex = pair?.[0] ?? 0;
    b.selectedIndex = pair?.[1] ?? Math.min(1, data.runs.length - 1);
    mount();
  }
  async function load(kind, source) {
    const revision = ++ticket;
    clock.pause();
    error.textContent = "";
    try {
      if (source?.size > 64 * 1024 * 1024) throw Error("文件超过 64 MiB");
      const raw = source
        ? JSON.parse(await source.text())
        : await (
            await fetch(
              kind === "example" ? "/visualization.json" : "/replay.json",
            )
          ).json();
      if (revision !== ticket) return;
      install(
        kind === "recording" ? adaptRecording(raw) : adaptVisualization(raw),
      );
    } catch (e) {
      if (revision === ticket) error.textContent = "加载失败 · " + e.message;
    }
  }
  function close() {
    ticket++;
    clock.pause();
    root.hidden = true;
    if (new URLSearchParams(location.search).has("view")) {
      const url = new URL(location.href);
      url.searchParams.delete("view");
      history.replaceState(history.state, "", url);
    }
    document.body.classList.remove("viewing-experiment");
    window.dispatchEvent(new Event("resize"));
  }
  function open(kind) {
    pauseHost();
    document.body.classList.add("viewing-experiment");
    root.hidden = false;
    el("host").hidden = !host.available();
    if (kind === "file") file.click();
    else if (!kind && host.available()) el("host").click();
    else if (kind || !data) load(kind ?? "example");
    window.scrollTo(0, 0);
  }
  for (const select of [a, b])
    select.onchange = () => {
      if (a.value === b.value && data.runs.length > 1)
        (select === a ? b : a).selectedIndex =
          (select.selectedIndex + 1) % data.runs.length;
      mount();
    };
  network.onchange = openNetwork;
  device.onchange = () => pick(device.value, true);
  el("prev").onclick = () => seek(index - 1);
  el("next").onclick = () => seek(index + 1);
  slider.oninput = () => seek(+slider.value);
  const play = () => clock.play(data.times, index, +speed.value);
  el("play").onclick = () => (clock.playing ? clock.pause() : play());
  speed.onchange = () => {
    if (clock.playing) play();
  };
  file.onchange = () => {
    if (file.files[0]) load("file", file.files[0]);
    file.value = "";
  };
  el("load").onclick = () => file.click();
  el("host").onclick = () => {
    ticket++;
    clock.pause();
    try {
      const snapshot = host.read();
      install(snapshot.data, snapshot.pair);
      if (snapshot.network) {
        network.value = snapshot.network;
        openNetwork();
      }
      if (snapshot.device && data.catalogs.get(network.value)[snapshot.device])
        pick(snapshot.device);
      seek(snapshot.index);
      error.textContent = "";
    } catch (e) {
      error.textContent = e.message;
    }
  };
  el("example").onclick = () => load("example");
  el("recording").onclick = () => load("recording");
  el("close").onclick = close;
  return { open, close };
}
