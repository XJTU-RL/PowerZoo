import { createUnitSeries } from "./unit-series.js";
import { laboratory, physicalDetail } from "./lab.js";
import { cockpit, syncControl } from "./control.js";
import { weatherPlot } from "./weather.js";
import { diagnostics, drawLoadCurve } from "./equipment.js";
import { editor } from "./modeling.js";
import { renderLineEditor } from "./line_editor.js";
import { analysisPanel, incomingVoltage, minimumVoltage as minV } from "./analysis.js";
import { playback } from "./replay.js";
import { Schematic } from "./schematic.js";
import { Scene, names, phases, category, displayKind, deviceStatus } from "./scene.js";
const $ = (id) => document.getElementById(id);
const icons = {
  list: "M8 6h13M8 12h13M8 18h13M3 6h.5M3 12h.5M3 18h.5",
  layers: "M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  fit: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
  pause: "M8 5v14M16 5v14",
  play: "M7 4l12 8-12 8z",
  step: "M5 5l11 7-11 7zM19 5v14",
  tune: "M3 7h4m4 0h10M3 17h11m4 0h3M7 4h4v6H7zM14 14h4v6h-4z",
  compare: "M3 6h6v14H3zM15 3h6v17h-6z",
  undo: "M9 5l-6 6 6 6M3 11h11q7 0 7 8",
  reset: "M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7",
  close: "M6 6l12 12M6 18 18 6",
};
const icon = (k) =>
  '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  icons[k] +
  '"/></svg>';
document
  .querySelectorAll("[data-icon]")
  .forEach((b) => b.insertAdjacentHTML("afterbegin", icon(b.dataset.icon)));
const esc = (v) =>
  String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const num = (v, n = 2) =>
  Number.isFinite(v) ? (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n) : "缺测";
const percent = (v) => (v == null ? "未评级" : num(v * 100, 1) + "%");
const row = (label, value) =>
  '<div class="row"><span>' + esc(label) + "</span><span>" + esc(value) + "</span></div>";
const content = $("content"),
  panel = $("panel");
let parentSession,
  runRate = 1;
let pauseReplay,
  manual,
  model,
  frame,
  previous,
  reference,
  token,
  busy = false,
  page = "",
  key = "",
  lineDraft = null,
  alerts = [],
  query = "";
let csvDraft = {
  kind: "synthetic",
  site: "",
  source: "",
  tz_offset: "",
  missing: "reject",
  open: false,
  error: "",
};
let csvReport = null;
let assets,
  diagnosisPanel,
  continuous = false,
  timer;
let defaultMode = location.search === "?control=manual" ? "manual" : "native";
function stopRun() {
  clearTimeout(timer);
  continuous = false;
  $("continuous").textContent = "连跑";
}
async function advance() {
  if (!continuous) return;
  await run("step");
  if (continuous) timer = setTimeout(advance, 800 / runRate);
}
$("continuous").onclick = () => {
  if (continuous) return stopRun();
  if (busy || manual) return;
  continuous = true;
  $("continuous").textContent = "停止";
  advance();
};
const scene = new Scene($("city"), $("motion"), hover, select);
const schematic = new Schematic($("topoCard"), {
  onHover: (id) => scene.setHover(id),
  onSelect: (id) => select(id, true),
  brief: (id) => (frame && model?.devices[id] ? brief(id) : ""),
  title: (id) => (model?.devices[id] ? title(id) : id),
});
const isBus = (id) => model.devices[id].kind === "Bus";
function title(id) {
  const d = model.devices[id];
  if (d.switch) return "开关线";
  if (displayKind(id, d) === "SVG") return "SVG 静止无功发生器";
  if (displayKind(id, d) === "VariableLoad") return "可变负荷";
  return d.profile || names[d.kind];
}
const firstP = (r) => r.powers?.[0]?.[0] ?? undefined;
const peak = (r) => (r.currents_a?.length ? Math.max(...r.currents_a) : null);
const all = "Load.*";
function brief(id, f = frame) {
  const r = f.readings[id];
  const d = model.devices[id];
  const dk = displayKind(id, d);
  const status = deviceStatus(dk, d, r);
  if (status) return status.text;
  if (r.enabled === false) return "停用";
  if (dk === "VariableLoad") {
    if (!f.converged) return "未收敛";
    if (!Number.isFinite(firstP(r)) || !Number.isFinite(r.powers?.[0]?.[1])) return "读数缺失";
    return num(firstP(r), 1) + " kW / " + num(r.powers[0][1], 1) + " kvar";
  }
  if (r.voltage) {
    const alarm = scene.busAlerts.get(id);
    if (!alarm) return "最低 " + num(minV(r), 3) + " pu";
    const w = alarm.worst;
    return alarm.name + (w ? ` · ${w.phase} ${w.actual} pu` : "");
  }
  if (r.tap != null) return "Tap " + num(r.tap, 5);
  if (r.state != null) return r.state ? "已投入" : "已切除";
  if (r.soc != null) return percent(r.soc) + " · " + num(-firstP(r), 1) + " kW";
  if (r.closed === false) return "断开";
  if ("loading_pu" in r) return percent(r.loading_pu) + " · " + num(firstP(r), 1) + " kW";
  return num(firstP(r) * (id.startsWith("Load.") ? 1 : -1), 1) + " kW";
}
function hover(id, x, y) {
  const el = $("tip");
  el.hidden = !id;
  $("city").style.cursor = id ? "pointer" : "grab";
  schematic.setHighlight(id, key);
  if (!id) return;
  el.textContent =
    title(id) +
    " · " +
    id +
    "\n" +
    (scene.busAlerts.get(id)?.details.join("\n") || brief(id)) +
    (id.startsWith("Line.") ? "\n" + (model.devices[id].rating_source || "模型额定值未核实") : "");
  el.style.left = Math.max(0, Math.min(x + 14, innerWidth - el.offsetWidth - 8)) + "px";
  el.style.top = Math.max(0, Math.min(y + 16, innerHeight - el.offsetHeight - 8)) + "px";
}
async function api(data, endpoint = "/api") {
  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch {
    throw Error("无法连接本地 Studio 服务，请确认后端服务仍在运行后刷新页面");
  }
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "请求被拒绝");
  return result;
}
function closeSession(id) {
  if (id)
    navigator.sendBeacon(
      "/api",
      new Blob([JSON.stringify({ op: "close", token: id })], { type: "application/json" }),
    );
}
window.addEventListener("pagehide", () => {
  closeSession(token);
  closeSession(parentSession?.token);
});
function error(message) {
  $("error").textContent = message + " · 点击关闭";
  $("error").hidden = false;
}
$("error").onclick = () => ($("error").hidden = true);
async function run(op, args = {}) {
  if (busy || manual) return;
  if (op !== "step") stopRun();
  busy = true;
  $("status").textContent = "求解中…";
  $("error").hidden = true;
  $("edition").disabled =
    $("controller").disabled =
    $("case").disabled =
    $("network").disabled =
      true;
  try {
    const data = await api(
      op === "resume" ? { op, ...parentSession } : { op, token, version: frame?.version, ...args },
    );
    if (["open", "fork", "resume"].includes(op)) {
      if (op === "fork") parentSession = { token, version: frame.version };
      else {
        closeSession(token);
        if (op === "open") closeSession(parentSession?.token);
        parentSession = null;
      }
      token = data.token;
      model = data.model;
      frame = previous = reference = null;
      csvReport = null;
      csvDraft.error = "";
      query = "";
      hide();
      scene.home();
      if (op !== "open" || args.step_s) page = "lab";
    } else if (data.token !== token || data.frame.version <= frame.version) return;
    if (op === "scenario_csv") {
      csvDraft.error = "";
      csvReport = data.frame.import_report || null;
    } else if (["weather", "weather_off", "scenario", "reset"].includes(op)) {
      csvReport = null;
      csvDraft.error = "";
    }
    if (["model", "reload", "defaults"].includes(op)) {
      const last = args.plan?.changes.at(-1);
      const addedKind =
        last?.kind === "SVG" ? "Generator" : last?.kind === "VariableLoad" ? "Load" : last?.kind;
      const added = addedKind ? addedKind + "." + last.name : null;
      const target = added || key;
      model = data.model;
      previous = reference = null;
      frame = data.frame;
      hide();
      scene.home();
      refresh(false);
      if (op !== "model") show("cockpit");
      else if (model.devices[target]) select(target, true);
      return;
    }
    previous = frame;
    frame = data.frame;
    refresh();
  } catch (e) {
    stopRun();
    $("status").textContent = frame ? "上次有效帧" : "加载失败";
    if (op === "scenario_csv") {
      csvDraft.error = e.message;
      csvDraft.open = true;
      if (page === "sky") show("sky");
    } else if (op === "model" && page === "line" && lineDraft) {
      lineDraft.serverError = e.message;
      show("line");
    }
    error(e.message);
  } finally {
    busy = false;
    if (model?.modes && frame) syncControl(model, frame);
    $("network").value = model?.network || "13Bus";
    $("network").disabled = false;
    $("case").value = model?.preset || (model?.pv ? "hybrid" : model?.wind ? "wind" : "base");
    $("case").disabled = false;
  }
}
function refresh(animate = true) {
  if (page === "diagnosis") hide();
  hover();
  scene.update(model, frame, animate);
  schematic.update(model, frame, key, scene.threshold);
  $("status").textContent = manual
    ? (frame.branch ? "单区间试验" : $("arm").selectedOptions[0].text) + " · 已收敛"
    : "已收敛";
  $("time").textContent =
    (manual ? "场景 " : model.branch ? "分支 T + " : "T + ") +
    num(frame.seconds / 3600, model.step % 3600 ? 2 : 0) +
    " h · 第 " +
    frame.version +
    " 帧";
  $("undo").disabled = !frame.undo;
  updateSky();
  counts();
  if (page) show(page);
  document.body.dataset.frame = frame.version;
  performance.mark("sandbox-frame");
}
$("stats").onclick = () => {
  hide();
  const expanded = document.body.classList.toggle("expanded");
  $("stats").setAttribute("aria-expanded", String(expanded));
};
function toggleReplay(active) {
  document.body.classList.remove("expanded");
  $("stats").setAttribute("aria-expanded", "false");
  document.body.classList.toggle("playback", active);
  for (const id of ["replayName", "score", "transport"]) $(id).hidden = !active;
  hide();
  query = "";
}
function leave() {
  toggleReplay(false);
  ({ model, frame, reference, previous, query } = manual);
  scene.zoom = manual.zoom;
  scene.pan = manual.pan;
  scene.paused = manual.paused;
  manual = null;
  syncControl(model, frame);
  refresh(false);
}
async function openReplay(offline = false) {
  stopRun();
  if (busy || manual || (!frame && !offline)) return;
  busy = true;
  $("error").hidden = true;
  try {
    const res = await fetch("/replay.json");
    const data = await res.json();
    if (!res.ok) throw Error(data.error);
    manual = {
      replay: data,
      model,
      frame,
      reference,
      previous,
      query,
      zoom: scene.zoom,
      pan: scene.pan,
      paused: scene.paused,
    };
    $("leave").hidden = offline;
    toggleReplay(true);
    scene.home();
    scene.paused = false;
    model = data.model;
    manual.experiment = data.experiment;
    pauseReplay = playback(
      data,
      (active, other, animate) => {
        frame = active;
        reference = other;
        previous = null;
        refresh(animate);
      },
      select,
      leave,
    );
  } catch (e) {
    if (manual && !offline) leave();
    error(e.message);
  } finally {
    busy = false;
  }
}
function counts() {
  const ids = Object.keys(frame.readings);
  const buses = [...scene.busAlerts.keys()];
  const over = ids.filter((id) => category(frame.readings[id], scene.threshold) === "over");
  const heavy = ids.filter((id) => category(frame.readings[id], scene.threshold) === "heavy");
  alerts = [...buses, ...over, ...heavy];
  $("issues").textContent =
    buses.length + " 母线异常  ·  " + heavy.length + " 重载 / " + over.length + " 超模型值";
  const t = Math.round(100 * scene.threshold);
  $("busLimits").textContent = "相电压 " + model.limits.join("–") + " pu";
  $("normal").textContent = "<" + t + "%";
  $("heavy").textContent = t + "–100%";
}
function hide() {
  if (page === "diagnosis") content.replaceChildren();
  scene.impact = null;
  page = key = "";
  lineDraft = null;
  scene.draftLine = null;
  panel.hidden = true;
  scene.panelFit(false);
  scene.selected = null;
  scene.setHover(null);
  schematic.setHighlight(null, null);
  scene.draw();
}
function select(id, locate = false) {
  if (page === "line" && lineDraft?.picking) {
    if (!id) return;
    if (model.devices[id]?.kind === "Bus") {
      const slot = lineDraft.picking;
      lineDraft[slot] = id;
      lineDraft.serverError = "";
      lineDraft.pickNote = "";
      if (slot === "bus1" && !lineDraft.bus2) lineDraft.picking = "bus2";
      else lineDraft.picking = null;
      show("line");
    } else {
      lineDraft.pickNote = "请点击母线对象（" + id + " 不是母线）。";
      show("line");
    }
    return;
  }
  if (!id) {
    hide();
    return;
  }
  key = id;
  scene.panelFit(false);
  scene.selected = id;
  schematic.setHighlight(null, id);
  if (locate || scene.covered(id)) scene.focus(id);
  else scene.draw();
  show("detail");
}
function openLineEditor(initialBus1 = "") {
  if (!model?.plan || manual) return;
  lineDraft = {
    bus1: initialBus1,
    bus2: "",
    phases: "",
    name: "",
    length: "0.25",
    unit: "km",
    normAmps: "",
    picking: initialBus1 ? "bus2" : "bus1",
    serverError: "",
    pickNote: "",
    attempted: false,
  };
  show("line");
}
function linePanel() {
  if (!lineDraft) return hide();
  renderLineEditor(content, model, lineDraft, {
    onDraftChange: (draftState) => {
      scene.draftLine = draftState;
      scene.motion();
    },
    onSubmit: (change) =>
      run("model", { plan: { ...model.plan, changes: [...model.plan.changes, change] } }),
    onCancel: hide,
  });
}
function show(which) {
  if (!frame) return;
  hover();
  if (scene.impact) {
    scene.impact = null;
    scene.draw();
  }
  const same = page === which;
  page = which;
  if (which !== "detail") deviceSeries(null);
  const labels = {
    cockpit: "控制与算例校验",
    lab: "研究台",
    list: "设备清单",
    layers: "专业分析与显示设置",
    issues: "告警设备",
    diagnosis: key + " · 反事实诊断",
    compare: "工况对比",
    scale: "全网负荷",
    detail: key,
    sky: "风光与天气",
    loads: "负荷分类",
    line: "新增双端线路",
  };
  $("panelHead").querySelector("strong").textContent = labels[page];
  const scroll = same ? panel.scrollTop : 0;
  panel.hidden = false;
  scene.panelFit(
    ["loads", "sky", "scale", "compare", "line", "diagnosis", "cockpit", "lab"].includes(which),
  );
  const views = {
    lab: () =>
      laboratory(content, model, frame, {
        run,
        esc,
        row,
        num,
        rate: runRate,
        setRate: (v) => (runRate = v),
        error,
        stopRun,
        read: async (args) => {
          const version = frame.version,
            session = token;
          const result = await api({ token, version, ...args });
          if (frame.version !== version || session !== token || page !== "lab")
            throw Error("研究结果已过期");
          return result;
        },
      }),
    cockpit: () => cockpit(content, model, frame, { run, esc, row, num }),
    list: () => list(false),
    issues: () => list(true),
    diagnosis: () =>
      diagnosisPanel(content, scene, {
        bus: key,
        phase: scene.busAlerts.get(key)?.worst?.node ?? Object.keys(frame.readings[key].status)[0],
        readings: frame.readings,
        token,
        version: frame.version,
        sha: model.sha,
        api,
        esc,
      }),
    layers,
    sky: climate,
    loads,
    compare,
    scale: () => edit(all),
    detail,
    line: linePanel,
  };
  views[page]();
  panel.scrollTop = scroll;
}
function item(id) {
  return (
    '<button class="item" data-id="' +
    esc(id) +
    '"><span>' +
    esc(title(id)) +
    " · " +
    esc(id.split(".")[1]) +
    "</span><small>" +
    esc(brief(id)) +
    "</small></button>"
  );
}
content.onclick = (e) => {
  const button = e.target.closest("[data-id]");
  if (button) select(button.dataset.id, true);
};
function list(issues) {
  const ids = issues ? alerts : Object.keys(model.devices);
  content.innerHTML =
    (issues ? '<p class="note">按母线计数，同一母线可有多相异常。点击查看逐相判据。</p>' : "") +
    '<input id="find" type="search" placeholder="名称、设备 ID 或异常类型"><div id="results"></div>';
  const search = $("find");
  function filter() {
    const results = ids.filter((id) =>
      [
        id,
        title(id),
        names[model.devices[id].kind],
        scene.busAlerts.get(id)?.name,
        ...(model.devices[id].parents || []),
      ]
        .join(" ")
        .toLowerCase()
        .includes(search.value.trim().toLowerCase()),
    );
    $("results").innerHTML =
      "<p class=note>" +
      results.length +
      " / " +
      ids.length +
      " 个对象 · 点击定位</p>" +
      results.map(item).join("");
  }
  if (!issues) search.value = query;
  search.oninput = () => {
    if (!issues) query = search.value;
    filter();
  };
  filter();
  search.focus();
}
function layers() {
  content.innerHTML =
    Object.entries({
      names: "名称与运行状态",
      reasons: "异常母线 · 相别与原因",
      flow: "有功流向",
      heat: "电压热图",
      green: "街区与景观",
      environment: "局地云影与光伏辐照",
      phase: "分相电压 · pu",
      demand: "负荷类型与实际功率",
    })
      .map(
        ([k, label]) =>
          '<label class="row">' +
          label +
          '<input type="checkbox" id="' +
          k +
          '" ' +
          (scene.layers[k] ? "checked" : "") +
          "></label>",
      )
      .join("") +
    '<h3>重载预警 <span id="threshold"></span></h3><input type="range" min="40" max="99" id="warning"><p class="note">仅改变预警显示。条纹表示超过模型额定值，灰色表示断开或无评级。线路 NormalAmps 未核实。母线按相对中性点 ' +
    model.limits.join("–") +
    ' pu 判断。</p><p class="note">' +
    esc(model.solver?.name || "OpenDSS") +
    " · " +
    (manual
      ? "策略回放"
      : esc($("controller").value === "native" ? "原生自动调节" : "原生自动调节关闭")) +
    "。箭头为端口 1 的有功，≤ 0.01 kW 停止。</p>";
  if (assets) {
    const palettes = document.createElement("select");
    palettes.id = "palette";
    palettes.setAttribute("aria-label", "街区配色");
    palettes.add(new Option("默认配色", ""));
    assets.palettes.forEach((p, i) => palettes.add(new Option(p.name, i)));
    palettes.value = scene.palette ? String(assets.palettes.indexOf(scene.palette)) : "";
    palettes.onchange = () => {
      scene.palette = assets.palettes[palettes.value];
      scene.draw();
    };
    const info = document.createElement("p");
    info.className = "note";
    info.textContent = assets.id + " · v" + assets.version;
    info.title = assets.digest;
    content.append(palettes, info);
  }
  analysisPanel(content, scene, frame, layers);
  for (const k in scene.layers)
    $(k).onchange = (e) => {
      scene.layers[k] = e.target.checked;
      scene.draw();
    };
  $("warning").value = scene.threshold * 100;
  $("warning").oninput = (e) => {
    scene.threshold = e.target.value / 100;
    $("threshold").textContent = e.target.value + "%";
    counts();
    scene.draw();
    schematic.setThreshold(scene.threshold);
  };
  $("warning").dispatchEvent(new Event("input"));
}
function delta(value, before, n) {
  if (!Number.isFinite(value) || !Number.isFinite(before)) return "";
  const d = value - before;
  return "  (" + (d >= 0.5 * 10 ** -n ? "+" : "") + num(d, n) + ")";
}
function metric(label, value, old, n = 2) {
  return row(label, num(value, n) + delta(value, old, n));
}
function extreme(f, kind) {
  if (!f) return;
  const rows = Object.values(f.readings);
  const values =
    kind === "voltage"
      ? rows.filter((r) => r.voltage).map(minV)
      : rows.filter((r) => r.closed != null).map(peak);
  const valid = values.filter(Number.isFinite);
  if (!valid.length) return;
  return kind === "voltage" ? Math.min(...valid) : Math.max(...valid);
}
const pv = "PVSystem.solar",
  turbine = "Generator.wind";
const hasPv = () => Boolean(model?.devices?.[pv]);
const hasWind = () =>
  Boolean(model?.devices?.[turbine] && displayKind(turbine, model.devices[turbine]) !== "SVG");
const output = (id, f = frame) => (f?.readings[id] ? -firstP(f.readings[id]) : null);
const weatherIcon =
  '<svg width="36" height="34" viewBox="0 0 42 37"><circle cx="16" cy="15" r="10" fill="#ffb439"/><path d="M16 0v3M1 15h3M5 4l3 3m19-3-3 3M1 25l5-3" stroke="#efa02f" stroke-width="2.6" stroke-linecap="round"/><path d="M14 32a7 7 0 0 1-1-14 10 10 0 0 1 19 1 6.5 6.5 0 0 1 1 13Z" fill="#a9dff3" stroke="#589cbc" stroke-width="1.4"/></svg>';
function updateSky() {
  const w = frame.weather;
  const pvPresent = hasPv(),
    windPresent = hasWind();
  const powerLine =
    pvPresent || windPresent
      ? [
          pvPresent ? "光伏 " + num(output(pv), 1) + " kW" : "",
          windPresent ? "风电 " + num(output(turbine), 1) + " kW" : "",
        ]
          .filter(Boolean)
          .join("　")
      : "无光伏/风机 · 仅昼夜/分时负荷与画面";
  $("sky").innerHTML =
    (w?.rain > 0
      ? "☂"
      : w?.settings.cycle && (w.hour <= w.settings.sunrise || w.hour >= w.settings.sunset)
        ? "☾"
        : weatherIcon) +
    (w
      ? "<span>" +
        (w.settings.cycle ? String(w.hour).padStart(2, "0") + ":00 · " : "") +
        num(w.sun, 0) +
        " W/m² · " +
        num(w.ambient, 1) +
        " °C · " +
        num(w.speed, 1) +
        " m/s<small>" +
        powerLine +
        "</small></span>"
      : "<span>天气与环境<small>" +
        (pvPresent || windPresent ? "当前未开启天气" : "点击开启（不重置拓扑）") +
        "</small></span>");
}
function gauge(amount, max) {
  return (
    '<meter min="0" max="' + max + '" value="' + Math.min(max, Math.max(0, amount)) + '"></meter>'
  );
}
function energy(id) {
  const d = model.devices[id];
  return item(id) + gauge(output(id), d.kva);
}
function climate() {
  const w = frame.weather;
  const pvPresent = hasPv(),
    windPresent = hasWind();
  if (!w) {
    const scopeNote =
      !pvPresent && !windPresent
        ? "当前算例为原生馈线（不含光伏与风机）。开启后可保留当前全部建模设备，用于昼夜光照、导入气象 CSV 以及勾选「分时负荷与温度响应」时的气温调荷；辐照与风速不会凭空产生发电。"
        : windPresent && !pvPresent
          ? "当前算例仅含示例风机、不含光伏。开启后风速将驱动风电出力，且保留当前拓扑。"
          : "当前算例已含示例风机与光伏，可直接重新开启天气驱动。";
    content.innerHTML =
      "<p>当前未启用天气与环境层。</p>" +
      '<p class="note">' +
      scopeNote +
      "</p>" +
      '<button class="primary" id="enableWeather">在当前馈线开启天气与环境</button>' +
      (!pvPresent || !windPresent
        ? '<p class="note">如需体验预设风光发电，可切换含示例风光的底图（会重置当前建模方案）：</p>' +
          '<button id="hybrid">切换至含示例风光算例</button>'
        : "");
    $("enableWeather").onclick = () =>
      run("weather", {
        sun: 800,
        ambient: 24,
        speed: 9,
        spread: 0,
        seed: 34,
        schedule: false,
        cycle: false,
        start_hour: 12,
        direction: 270,
        cloud: 0,
        rain: 0,
        persistence: 0,
        sunrise: 6,
        sunset: 18,
      });
    if ($("hybrid")) $("hybrid").onclick = () => openCase("hybrid");
    return;
  }
  const t = w.settings;
  const inputs = [
    ["sun", "辐照度", "W/m²", 10],
    ["ambient", "环境温度", "°C", 1],
    ["speed", "风速", "m/s", 0.1],
    ["spread", "随机波动", "%", 1],
    ["cloud", "云量", "%", 1],
    ["rain", "降雨", "mm/h", 1],
    ["direction", "来风方向", "°", 1],
    ["persistence", "相邻时段平滑", "%", 1],
    ["sunrise", "日出", "时", 0.5],
    ["sunset", "日落", "时", 0.5],
  ];
  const presets = {
    晴朗: [960, 28, 5, 0, 0, 0, 270, 0, 6, 18],
    多云: [640, 21, 8, 35, 75, 0, 220, 60, 6, 18],
    大风: [650, 18, 14, 20, 35, 0, 315, 40, 6, 18],
    夜间: [0, 16, 4, 0, 10, 0, 270, 0, 6, 18],
    阵雨: [820, 22, 11, 45, 92, 36, 235, 70, 5.5, 19],
  };
  const prodCards = [pvPresent ? energy(pv) : "", windPresent ? energy(turbine) : ""]
    .filter(Boolean)
    .join("");
  const notice =
    !pvPresent && !windPresent
      ? '<div class="weatherNotice">当前馈线未接入光伏与风机：辐照度（POA）与风速不会改变发电出力；仅在开启「分时负荷与温度响应」时由气温调整负荷，云量/雨强/风向仅影响画面。</div>'
      : windPresent && !pvPresent
        ? '<div class="weatherNotice">当前馈线仅含示例风机、未接入光伏：风速驱动风电出力，辐照度（POA）暂不改变发电。</div>'
        : "";
  content.innerHTML =
    (prodCards ? '<div class="production">' + prodCards + "</div>" : "") +
    notice +
    '<p class="note">组件平面辐照（POA） ' +
    num(w.sun, 0) +
    " W/m² · 组件 " +
    num(w.panel, 1) +
    " °C · 风速 " +
    num(w.speed, 1) +
    " m/s</p>" +
    '<button id="disableWeather" type="button">关闭当前天气（保留拓扑）</button>' +
    '<div class="instrument" id="weatherSeries"><strong>' +
    (w.series
      ? "载入天气 · " + esc(w.index + "/" + w.series.intervals) + " h"
      : "人工天气 · 虚拟站点") +
    "</strong>" +
    (w.series
      ? esc(w.timestamp) + "<br><small>SHA-256 · " + esc(w.series.sha256.slice(0, 12)) + "</small>"
      : "") +
    row("气温", num(w.ambient, 1) + " °C") +
    row("云量 / 雨强", num(w.cloud, 0) + "% · " + num(w.rain, 1) + " mm/h") +
    row("来风方向 · 正北为 0°", num(w.direction, 0) + "°") +
    '<canvas id="weatherPlot" width="580" height="180" aria-label="辐照、风速与逐时质量色带" aria-describedby="weatherQuality"></canvas><small class="seriesKey">辐照 0–1200 W/m²　<span>风速 0–35 m/s</span></small>' +
    '<div id="weatherQuality"></div>' +
    '<p class="note">POA 与组件温度用于光伏，风速用于风电。' +
    (t.schedule ? "气温参与分时负荷响应。" : "分时负荷已关闭，气温不调整负荷。") +
    (w.series ? "云量不再衰减已载入的 POA。" : "合成时，云量衰减辐照，气温用于估算组件温度。") +
    "雨强和风向仅影响画面。</p>" +
    '<button id="weatherSave">' +
    (w.series ? "导出当前序列" : "导出 24 h 序列") +
    "</button>" +
    '<button id="weatherOpen">载入序列</button><input type="file" id="weatherFile" hidden accept=".json">' +
    (csvReport && w.series?.sha256 === csvReport.sha256
      ? '<small id="csvReport">CSV 导入摘要 · ' +
        [
          Object.keys(csvReport.conversions || {}).length
            ? "已换算 " + Object.values(csvReport.conversions).join("、")
            : "标准协议单位",
          csvReport.imputed_rows?.length
            ? "第 " + csvReport.imputed_rows.join(",") + " 行线性插补（已标为填补）"
            : "无自动插补",
          csvReport.derived_panel ? "组件温度按空气温度+POA估算" : "",
          csvReport.visual_only_defaults?.length
            ? csvReport.visual_only_defaults.join("/") + " 使用中性显示默认值（仅影响画面）"
            : "",
        ]
          .filter(Boolean)
          .map(esc)
          .join("；") +
        "</small>"
      : "") +
    '<details id="weatherCsvBox"' +
    (csvDraft.open ? " open" : "") +
    "><summary>导入本地气象 CSV</summary>" +
    '<label class="row">来源类型<select id="csvKind" aria-label="来源类型">' +
    '<option value="synthetic">合成 (synthetic)</option>' +
    '<option value="forecast">预报 (forecast)</option>' +
    '<option value="reanalysis">再分析 (reanalysis)</option>' +
    '<option value="observed">实测 (observed)</option>' +
    "</select></label>" +
    '<label class="row">站点名称<input id="csvSite" placeholder="例如 sample_site"></label>' +
    '<label class="row">来源声明<input id="csvSource" placeholder="合成样例请注明非真实观测"></label>' +
    '<label class="row">显式时区偏移<input id="csvTz" placeholder="留空需自带偏移，如 +08:00"></label>' +
    '<label class="row">缺测策略<select id="csvMissing" aria-label="缺测策略">' +
    '<option value="reject">拒绝缺测（不自动填零）</option>' +
    '<option value="interpolate">仅内部缺测线性插补并标为填补</option>' +
    "</select></label>" +
    '<p class="note">必填列：timestamp（整点 ISO 含偏移或指定时区）、poa_w_m2/poa_kw_m2、air_c/air_k/air_f、wind_m_s/wind_km_h/wind_mph。可选：panel_c/k/f、quality、wind_from_deg、cloud_pct、rain_mm_h（后三项仅影响画面，不改潮流）。</p>' +
    '<button id="weatherCsvOpen" type="button">选择 CSV 文件并导入</button>' +
    '<input type="file" id="weatherCsvFile" hidden accept=".csv,text/csv">' +
    '<div id="csvError" class="alert" role="alert"' +
    (csvDraft.error ? "" : " hidden") +
    ">" +
    esc(csvDraft.error) +
    "</div></details></div>" +
    (w.series
      ? '<p class="note">当前按导入样本求解。下方为合成器设置，预览将退出序列模式。</p>'
      : "") +
    '<div class="flex presets">' +
    Object.keys(presets)
      .map((p) => "<button>" + p + "</button>")
      .join("") +
    "</div>" +
    inputs
      .map(([key, label, unit, step]) => {
        const [min, max] = model.weather_bounds[key];
        return (
          '<label class="weatherInput">' +
          label +
          " <small>" +
          unit +
          '</small><output id="' +
          key +
          'Value">' +
          t[key] +
          '</output><input id="' +
          key +
          '" type="range" min="' +
          min +
          '" max="' +
          max +
          '" step="' +
          step +
          '" value="' +
          t[key] +
          '"></label>'
        );
      })
      .join("") +
    '<div class="flex"><label for="seed">随机种子</label><input type="number" id="seed" min="0" max="999999" value="' +
    t.seed +
    '"></div>' +
    '<label class="row">日照随时刻变化<input type="checkbox" id="cycle" ' +
    (t.cycle ? "checked" : "") +
    "></label>" +
    '<label class="row">起始小时 · 当前 ' +
    w.hour +
    ' 时<input id="startHour" type="number" min="0" max="23" step="1" value="' +
    t.start_hour +
    '"></label>' +
    '<label class="row">启用分时负荷与温度响应<input type="checkbox" id="schedule" ' +
    (t.schedule ? "checked" : "") +
    "></label>" +
    '<button id="applyWeather" class="primary">预览天气</button>' +
    '<p class="note">人工情景 · 滑块为中心值。波动 100% 时辐照度、气温、风速的扰动上限分别为 ±400 W/m²、±6 °C、±6 m/s。相同种子和时刻复用样本，单步才换样。开启日照周期后，辐照度滑块为正午基准，日出至日落按正弦缩放，再按云量衰减。导出以已预览的设置从零时刻生成。</p>';
  const canvas = $("weatherPlot");
  const sequence = api({ op: "export_weather", token, version: frame.version });
  sequence
    .then((data) => {
      if (canvas.isConnected && data.version === frame.version)
        weatherPlot(canvas, data.series, w.index, $("weatherQuality"));
    })
    .catch((err) => {
      if (canvas.isConnected) error(err.message);
    });
  $("disableWeather").onclick = () => run("weather_off");
  $("weatherOpen").onclick = () => $("weatherFile").click();
  $("weatherFile").onchange = async (e) => {
    try {
      const file = e.target.files[0];
      if (!file) return;
      if (file.size > 63000) throw Error("天气文件过大，请限制在 63 kB 内");
      await run("scenario", { series: JSON.parse(await file.text()) });
    } catch (err) {
      error(err.message);
    }
    e.target.value = "";
  };
  $("csvKind").value = csvDraft.kind;
  $("csvSite").value = csvDraft.site;
  $("csvSource").value = csvDraft.source;
  $("csvTz").value = csvDraft.tz_offset;
  $("csvMissing").value = csvDraft.missing;
  $("weatherCsvBox").ontoggle = () => (csvDraft.open = $("weatherCsvBox").open);
  $("csvKind").onchange = () => (csvDraft.kind = $("csvKind").value);
  $("csvSite").oninput = () => (csvDraft.site = $("csvSite").value);
  $("csvSource").oninput = () => (csvDraft.source = $("csvSource").value);
  $("csvTz").oninput = () => (csvDraft.tz_offset = $("csvTz").value);
  $("csvMissing").onchange = () => (csvDraft.missing = $("csvMissing").value);
  $("weatherCsvOpen").onclick = () => {
    csvDraft.error = "";
    $("csvError").hidden = true;
    if (!csvDraft.site.trim() || !csvDraft.source.trim()) {
      csvDraft.error = "请先填写站点名称与来源声明（合成样例请注明非真实观测）";
      $("csvError").textContent = csvDraft.error;
      $("csvError").hidden = false;
      return;
    }
    $("weatherCsvFile").click();
  };
  $("weatherCsvFile").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    try {
      if (file.size > 60000) throw Error("CSV 文件过大，请限制在 60 kB 内");
      const payload = {
        csv_text: await file.text(),
        kind: csvDraft.kind,
        site: csvDraft.site.trim(),
        source: csvDraft.source.trim(),
        missing: csvDraft.missing,
      };
      if (csvDraft.tz_offset.trim()) payload.tz_offset = csvDraft.tz_offset.trim();
      await run("scenario_csv", payload);
    } catch (err) {
      csvDraft.error = err.message;
      $("csvError").textContent = err.message;
      $("csvError").hidden = false;
      error(err.message);
    }
  };
  $("weatherSave").onclick = async () => {
    try {
      const data = await sequence;
      if (data.version !== frame.version) return;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(data.series)], { type: "application/json" }),
      );
      link.download = "weather.json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    } catch (err) {
      error(err.message);
    }
  };
  for (const [id] of inputs) $(id).oninput = () => ($(id + "Value").textContent = $(id).value);
  document.querySelectorAll(".presets button").forEach(
    (btn) =>
      (btn.onclick = () => {
        inputs.forEach(([id], i) => {
          $(id).value = presets[btn.textContent][i];
          $(id).oninput();
        });
      }),
  );
  $("applyWeather").onclick = () =>
    run("weather", {
      ...Object.fromEntries(inputs.map(([id]) => [id, $(id).valueAsNumber])),
      seed: $("seed").valueAsNumber,
      schedule: $("schedule").checked,
      cycle: $("cycle").checked,
      start_hour: $("startHour").valueAsNumber,
    });
}
function loads() {
  const groups = {};
  for (const [id, d] of Object.entries(model.devices)) {
    if (!d.profile || d.device_type === "variable_load") continue;
    (groups[d.profile] ??= []).push(id);
  }
  const total = (ids) => ids.reduce((s, id) => s + (firstP(frame.readings[id]) ?? 0), 0);
  content.innerHTML =
    "<strong>实际用电　" +
    num(frame.load, 1) +
    ' kW</strong><p class="note">按馈线内相对铭牌功率假设用途，保留原生负荷模型。类别倍率会覆盖该组的单台倍率。</p>' +
    (frame.weather?.settings.schedule
      ? "<p>示例时刻 " + frame.weather.hour + " 时 · 已叠加温度与时段系数</p>"
      : "") +
    Object.entries(groups)
      .sort((a, b) => total(b[1]) - total(a[1]))
      .map(([name, ids]) => {
        const kw = total(ids);
        const scales = new Set(ids.map((k) => frame.values[k]));
        const ratio = frame.load > 0 ? kw / frame.load : null;
        return (
          '<section class="loadGroup"><b>' +
          name +
          " · " +
          ids.length +
          " 台</b><strong>" +
          num(kw, 1) +
          " kW　" +
          (ratio == null ? "—" : percent(ratio)) +
          "</strong>" +
          gauge(kw, frame.load || 1) +
          '<div class="flex">倍率 <input aria-label="' +
          name +
          '倍率" type="number" min="0" max="2" step=".01" placeholder="混合" value="' +
          (scales.size === 1 ? frame.values[ids[0]] : "") +
          '"><button data-profile="' +
          name +
          '">预览</button><small>时温 ×' +
          num(frame.multipliers[name] ?? 1, 2) +
          "</small></div>" +
          "<details><summary>查看设备</summary>" +
          ids.map(item).join("") +
          "</details></section>"
        );
      })
      .join("");
  document.querySelectorAll("[data-profile]").forEach(
    (button) =>
      (button.onclick = () =>
        run("group", {
          profile: button.dataset.profile,
          value: button.previousElementSibling.valueAsNumber,
        })),
  );
}

function summary() {
  const ref = reference || previous;
  return (
    '<p class="note">第 ' +
    frame.version +
    " 帧" +
    (ref ? " · 括号为相对第 " + ref.version + " 帧的变化" : "") +
    "</p>" +
    metric("主网进口 kW", frame.grid[0], ref?.grid[0]) +
    (frame.weather
      ? metric("光伏实发 kW", output(pv), output(pv, ref)) +
        metric("风电实发 kW", output(turbine), output(turbine, ref))
      : "") +
    metric("实际负荷 kW", frame.load, ref?.load) +
    metric("网损 kW", frame.losses[0], ref?.losses[0]) +
    metric("全网最低相电压 pu", extreme(frame, "voltage"), extreme(ref, "voltage"), 5) +
    metric("最大支路电流 A", extreme(frame, "current"), extreme(ref, "current"))
  );
}
function compare() {
  const ref = reference || previous;
  content.innerHTML =
    summary() +
    '<button class="primary" id="pin">' +
    (reference ? "取消固定" : "固定当前帧作参考") +
    "</button>" +
    '<p class="note">未固定时自动对比上一帧。切换算例会清空参考。</p>' +
    Object.entries(frame.readings)
      .map(([id, r]) => {
        const old = ref?.readings[id];
        if (r.voltage) return metric(id + " 最低 pu", minV(r), old && minV(old), 4);
        if (r.closed != null) return metric(id + " 峰值 A", peak(r), old && peak(old));
        return "";
      })
      .join("");
  $("pin").onclick = () => {
    reference = reference ? null : frame;
    compare();
  };
}
function edit(id) {
  if (frame.locked?.includes(id)) {
    content.insertAdjacentHTML(
      "beforeend",
      id.startsWith("Load.") || frame.physics?.ev === id
        ? '<p class="note">当前由区间事件或电动车计划接管，可在研究台更改。</p>'
        : '<p class="note">当前由控制器接管。切至手动可调整。</p>',
    );
    return;
  }
  const spec = model.controls[id];
  if (id === all)
    content.innerHTML =
      summary() + '<p class="note">按各台铭牌同时缩放 P 和 Q，覆盖单台倍率。预览不推进时钟。</p>';
  if (!spec) return;
  const values = [
    ...new Set(
      Object.keys(frame.values)
        .filter((k) => k.startsWith("Load."))
        .map((k) => frame.values[k]),
    ),
  ];
  const value = id === all ? (values.length === 1 ? values[0] : 1) : frame.values[id];
  const attrs =
    ' min="' + spec.min + '" max="' + spec.max + '" step="' + spec.step + '" value="' + value + '"';
  content.insertAdjacentHTML(
    "beforeend",
    '<div id="edit"><b>' +
      spec.label +
      '</b><div class="note">' +
      spec.min +
      " – " +
      spec.max +
      " · 步长 " +
      spec.step +
      (id === all && values.length > 1 ? " · 当前为混合倍率" : "") +
      '</div><div class="flex"><input type="range" id="slider" aria-label="调整"' +
      attrs +
      '><input type="number" aria-label="输入值" id="number"' +
      attrs +
      '></div><button id="preview" class="primary">预览当前工况</button></div>',
  );
  $("slider").oninput = (e) => ($("number").value = e.target.value);
  $("number").oninput = (e) => ($("slider").value = e.target.value);
  $("preview").onclick = () => run("preview", { key: id, value: $("number").valueAsNumber });
}
function trace(data) {
  function values(fields) {
    return Object.entries(fields || {})
      .map(
        ([k, v]) =>
          num(v, k === "tap" ? 5 : k === "state" ? 0 : 2) +
          " " +
          { kw: "kW", kvar: "kvar", tap: "Tap", state: "投切" }[k],
      )
      .join(" / ");
  }
  return (
    row("请求", values(data.requested)) +
    row("应用", values(data.applied)) +
    row("实测", values(data.measured)) +
    (data.limit_reason ? '<b class="alert">' + esc(data.limit_reason) + "</b>" : "")
  );
}
function voltages(r, old) {
  let html = "";
  for (const [n, s] of Object.entries(r.status)) {
    html += metric(phases[n] + " 相 · " + s + " pu", r.voltage[n], old?.voltage[n], 5);
  }
  const pairs = Object.entries(r.line_voltage);
  html += pairs.length
    ? pairs
        .map(([p, v]) =>
          metric(phases[p[0]] + phases[p[1]] + " 线间 pu", v, old?.line_voltage[p], 5),
        )
        .join("")
    : row("线间电压", "无成对相量");
  return html;
}
function ports(d, r) {
  if (!r.powers) return '<p class="note">无独立功率端口或设备停用</p>';
  return r.powers
    .map(([p, q], i) => {
      let html =
        "<h3>端口 " +
        (i + 1) +
        " · " +
        esc(d.buses[i]) +
        "</h3>" +
        row("流入 kW / kvar", num(p, 4) + " / " + num(q, 4));
      for (let j = 0; j < d.conductors; j++) {
        const k = i * d.conductors + j;
        html += row(
          phases[d.nodes[k]] + " · A / kW / kvar",
          [r.currents_a[k], ...r.conductor_pq[k]].map((v) => num(v, 3)).join(" / "),
        );
      }
      return html;
    })
    .join("");
}
async function properties(id, el) {
  const version = frame.version;
  try {
    const result = await api({ op: "properties", token, version, key: id });
    if (!el.isConnected || version !== frame.version) return;
    const entries = Object.entries(result.properties);
    el.innerHTML =
      '<input type="search" placeholder="检索 ' + entries.length + ' 个属性及原生说明"><div></div>';
    const search = el.firstChild;
    search.oninput = () => {
      el.lastChild.innerHTML = entries
        .filter(([k, v]) => [k, ...v].join(" ").toLowerCase().includes(search.value.toLowerCase()))
        .map(
          ([k, [value, description]]) =>
            "<details><summary>" +
            esc(k) +
            " · " +
            esc(value === null ? "不可读" : value === "" ? "空值" : value) +
            '</summary><p class="note">' +
            esc(description || "原生未提供单位或说明") +
            "</p></details>",
        )
        .join("");
    };
    search.oninput();
  } catch (e) {
    el.textContent = e.message;
  }
}
function trial(id) {
  const f = frame;
  const section = document.createElement("div");
  section.id = "trial";
  content.append(section);
  if (f.branch) {
    section.innerHTML =
      "<b>隔离试验 · 仅本区间</b>" +
      row("改动设备", f.branch) +
      metric("进口 kW", f.grid[0], reference.grid[0]) +
      metric("损耗 kW", f.losses[0], reference.losses[0]) +
      metric("越限相点", f.violations, reference.violations, 0) +
      "<small>时间轴与左侧曲线保留原轨迹。切换区间即退出。</small>";
    return;
  }
  const spec = model.interventions[id];
  section.innerHTML =
    '<b>如果改变这次动作</b><label class="row">' +
    esc(spec.label) +
    '<input id="intervention" type="number" required></label><button class="primary" id="tryAction">隔离求解</button><small>复现同一区间起点，仅替换一条指令。</small>';
  const input = $("intervention");
  Object.assign(input, {
    min: spec.min,
    max: spec.max,
    step: spec.step,
    value: f.readings[id].state != null ? 1 - f.readings[id].state : spec.initial,
  });
  input.onfocus = () => pauseReplay();
  $("tryAction").onclick = async (e) => {
    pauseReplay();
    if (!input.reportValidity()) return;
    e.currentTarget.disabled = true;
    try {
      const result = await api(
        { arm: $("arm").value, version: f.version, key: id, value: input.valueAsNumber },
        "/experiment",
      );
      if (!section.isConnected || f !== frame) return;
      reference = frame;
      frame = { ...result, branch: id };
      $("restoreArm").hidden = false;
      $("score").classList.add("original");
      refresh(false);
    } catch (e) {
      if (section.isConnected) {
        error(e.message);
        $("tryAction").disabled = false;
      }
    }
  };
}
const deviceSeries = createUnitSeries($("singleSeries"), (i) => {
  if (!manual || frame.branch) return;
  $("seek").value = i + 1;
  $("seek").dispatchEvent(new Event("input"));
});
let previousSeries;
function singleTelemetry(d, kind) {
  if (!["Storage", "PVSystem"].includes(kind)) {
    deviceSeries(null);
    return;
  }
  const arm = manual && !frame.branch ? $("arm").value : null;
  const records = arm ? manual.replay[arm] : [frame];
  const index = arm ? Number($("seek").value) - 1 : 0;
  if (previousSeries?.records !== records || previousSeries.id !== key) {
    const scale = (x, factor) => (Number.isFinite(x) ? x * factor : null);
    const controller = (f) =>
      f.trace?.[key]?.applied != null
        ? arm
          ? $("arm").selectedOptions[0].text + " · 回放指令"
          : "仿真指令"
        : f.field?.[key]
          ? "天气驱动"
          : null;
    const series = {
      station: model.network,
      id: key,
      kind: kind === "Storage" ? "battery" : "pv",
      bus: d.buses?.[0] ?? d.parents?.[0]?.replace(/^Bus\./, ""),
      source: "simulation",
      timeUnit: "s",
      roleLabel: arm ? "单网设备 · 仿真回放" : "单网设备 · 当前帧",
      samples: records.map((f) => {
        const r = f.readings[key];
        if (!r) return { t: f.seconds };
        return {
          t: f.seconds,
          controller: controller(f),
          p_mw: scale(r.powers?.[0]?.[0], -0.001),
          q_mvar: scale(r.powers?.[0]?.[1], -0.001),
          soc: r.soc,
          energy_mwh: scale(d.max_kwh, 0.001),
          rated_mw: scale(d.max_kw, 0.001),
        };
      }),
    };
    previousSeries = { records, id: key, series };
  }
  deviceSeries(previousSeries.series, index);
}

function detail() {
  const d = model.devices[key],
    r = frame.readings[key],
    ref = reference || previous,
    old = ref?.readings[key];
  const kind = displayKind(key, d);
  singleTelemetry(d, kind);
  const editable = model.controls[key] && !frame.locked?.includes(key),
    tr = frame.trace[key];
  let html =
    '<div class="flex"><strong>' +
    esc(title(key)) +
    " · " +
    esc(brief(key)) +
    '</strong><button id="locate">定位</button></div>' +
    '<div class="note">第 ' +
    frame.version +
    " 帧 · " +
    (editable
      ? "手动控制"
      : kind === "VariableLoad"
        ? "24 h 曲线驱动"
        : frame.weather && (key === pv || (key === turbine && kind !== "SVG"))
          ? "天气驱动"
          : !manual && model.parameters?.[key]
            ? "可编辑固有属性"
            : "只读") +
    (manual
      ? " · Δ 相对同刻" + (frame.branch ? "原策略" : esc($("rival").selectedOptions[0].text))
      : ref
        ? " · Δ 相对第 " + ref.version + " 帧"
        : "") +
    "</div>";
  const alarm = scene.busAlerts.get(key);
  if (alarm) {
    html +=
      '<section class="busReason"><strong>异常判据 · 相对中性点</strong>' +
      alarm.details.map((reason) => "<p>" + esc(reason) + "</p>").join("");
    if (alarm.worst) {
      const { node, phase } = alarm.worst;
      const incoming = incomingVoltage(key, node, model.devices, frame.readings);
      if (incoming.length) {
        html += "<strong>" + esc(phase) + " 相 · 来电侧对照</strong>";
        for (const { other, line, value, status, delta } of incoming) {
          html +=
            '<button class="item" data-id="' +
            esc(other) +
            '"><span>' +
            esc(other) +
            " ↗</span><small>" +
            num(value, 5) +
            " pu · " +
            esc(status) +
            '</small></button><button class="item" data-id="' +
            esc(line) +
            '"><span>' +
            esc(line) +
            " ↗</span><small>本端 " +
            (delta > 0 ? "+" : "") +
            num(delta, 5) +
            " pu</small></button>";
        }
        html +=
          "<small>差值为本端减来电侧。仅比较同相、同基准的线路端点，不能据此判定故障根因。</small>";
      }
    }
    html += "</section>";
  }
  if (
    r.voltage &&
    diagnosisPanel &&
    !manual &&
    Object.values(r.status).some((s) => ["低压", "高压", "正常"].includes(s))
  )
    html += '<button class="primary" id="diagnose">逐台试算 · 查看影响路径</button>';
  if (r.voltage)
    html +=
      voltages(r, old) +
      (Number.isFinite(r.vuf_pct)
        ? metric("电压不平衡度 %", r.vuf_pct, old?.vuf_pct, 4)
        : row("电压不平衡度", "缺序分量或不适用"));
  if (r.loading_pu != null) html += gauge(r.loading_pu, 1);
  html += diagnostics(
    r,
    frame.interval?.[key]?.energy,
    { row, num, percent, gauge },
    key === pv
      ? {
          ...model.parameters?.[key],
          kva: d.kva,
          pmpp: d.pmpp,
          panel: frame.field?.[key]?.panel ?? frame.weather?.panel,
        }
      : null,
  );
  if (r.soc != null) {
    html +=
      gauge(r.soc, 1) +
      metric("储能量 kWh", d.max_kwh * r.soc, old && d.max_kwh * old.soc) +
      row("高于保留线的电量", num(Math.max(0, r.soc - d.reserve) * d.max_kwh) + " kWh") +
      row("实测功率 · 放正充负", num(-firstP(r)) + " kW");
  }
  if (kind === "SVG") {
    const qActual = r.powers?.[0] ? -r.powers[0][1] : null;
    const oldQ = old?.powers?.[0] ? -old.powers[0][1] : undefined;
    html +=
      metric("实测无功注入 kvar", qActual, oldQ) +
      row("无功口径", "流出为发出(+)，流入为吸收(−)") +
      row(
        "容量 / 额定电流",
        "−" +
          num(d.kvar_max_abs, 1) +
          " ~ +" +
          num(d.kvar_max, 1) +
          " kvar / " +
          num(d.rated_current_a, 2) +
          " A",
      );
  }
  if (r.state != null)
    html +=
      metric("无功注入 kvar", -r.powers[0][1], old && -old.powers[0][1]) +
      row("开关状态", d.steps > 1 ? r.state + " / " + d.steps + " 组" : r.state ? "投入" : "切除");
  if (key === pv || (key === turbine && kind !== "SVG")) {
    html += metric("实际发出 kW", output(key), output(key, ref)) + gauge(output(key), d.kva);
    if (frame.weather) {
      const w = { ...frame.weather, ...frame.field?.[key] };
      html +=
        key === pv
          ? row("辐照度 W/m²", num(w.sun, 1)) +
            row("环境 / 组件 °C", num(w.ambient, 1) + " / " + num(w.panel, 1)) +
            row("峰值 / 逆变器", d.pmpp + " kW / " + d.kva + " kVA")
          : row("风速 m/s", num(w.speed, 2)) +
            row("曲线设定 kW", num(w.wind_kw)) +
            "<small>3 m/s 切入，12 m/s 额定，25 m/s 切出。电压影响实发。</small>";
      html += '<button id="adjustWeather">调节天气</button>';
    }
  }
  if (r.enabled === false) html += row("状态", "停用，量测不可用");
  if (d.kind === "Line") {
    const lp = model.parameters?.[key];
    const lineNodes = d.nodes?.slice(0, d.conductors || d.phases || Math.floor(d.nodes.length / 2));
    const phaseText = lineNodes?.length
      ? lineNodes.map((n) => phases[n] || "?").join("")
      : "不可用";
    const endpointText =
      d.buses?.length >= 2
        ? d.buses.join(" → ")
        : d.parents?.length >= 2
          ? d.parents.join(" → ")
          : "不可用";
    const lenText = Number.isFinite(lp?.Length)
      ? num(lp.Length, 4) + " " + (lp?.units || "不可用")
      : "不可用";
    const p2 = r.powers?.[1];
    html +=
      row("线路端点", endpointText) +
      row("接入相别", phaseText) +
      row("长度与单位", lenText) +
      row("端口 2 流入 kW / kvar", p2 ? num(p2[0], 3) + " / " + num(p2[1], 3) : "不可用");
  }
  if (r.powers?.[0])
    html +=
      metric("端口 1 流入 kW", firstP(r), old && firstP(old)) +
      metric("端口 1 kvar", r.powers[0][1], old?.powers?.[0]?.[1]) +
      metric("最大电流 A", peak(r), old && peak(old));
  else if (d.kind === "Line" && r.enabled !== false)
    html += row("端口 1 流入 kW / kvar", "不可用") + row("最大电流 A", "不可用");
  if (r.losses)
    html +=
      metric("有功损耗 kW", r.losses[0], old?.losses[0], 4) +
      row("负载率", r.loading_pu == null ? "不可用（未评级）" : percent(r.loading_pu));
  else if (d.kind === "Line" && r.enabled !== false)
    html += row("有功损耗 kW", "不可用") + row("负载率", "不可用");
  if (d.rating_source)
    html += '<p class="note">' + d.normal_a + " A · " + esc(d.rating_source) + "</p>";
  if (frame.field?.[key]) html += physicalDetail(frame, key, { row, num });
  if (r.closed != null) html += row("导通", r.closed ? "闭合" : "存在断开导体");
  if (d.link) html += item(d.link);
  if (r.tap != null)
    html +=
      row("监测 / 执行绕组", d.winding + " / " + d.tap_winding) +
      metric("变比", r.tap, old?.tap, 5);
  if (r.soc != null)
    html +=
      metric("SOC %", 100 * r.soc, old && 100 * old.soc) +
      row("额定 / 保留", d.max_kwh + " kWh / " + percent(d.reserve));
  if (d.kind === "Load" && d.device_type === "variable_load") {
    const vl = r.variable_load;
    const meta = d.load_curve_meta || {};
    const pMeas = r.powers?.[0]?.[0];
    const qMeas = r.powers?.[0]?.[1];
    const validMeas = frame.converged && Number.isFinite(pMeas) && Number.isFinite(qMeas);
    const hourText = vl
      ? `T + ${num(vl.seconds / 3600, 0)} h · 第 ${String(vl.hour).padStart(2, "0")}:00 时`
      : "不可用";
    html +=
      '<section class="instrument" id="variableLoadPanel"><strong>可变负荷 · 24 h 曲线求解结果</strong>' +
      (!frame.converged
        ? '<b class="alert">当前潮流未收敛，实测读数不可用</b>'
        : !validMeas
          ? '<b class="alert">OpenDSS 端口实测 P/Q 缺失</b>'
          : "") +
      row("设备类型", d.device_type) +
      row("当前时刻", hourText) +
      row("当前曲线倍率", vl ? "× " + num(vl.multiplier, 3) : "不可用") +
      row(
        "基准铭牌 kW / kvar",
        num(meta.base_kw ?? d.kw, 2) + " / " + num(meta.base_kvar ?? d.kvar, 2),
      ) +
      row(
        "OpenDSS 实测端口 P / Q",
        validMeas ? num(pMeas, 3) + " kW / " + num(qMeas, 3) + " kvar" : "不可用",
      ) +
      '<canvas id="vloadCurveCanvas" width="500" height="130" aria-label="24 小时负荷倍率曲线"></canvas>' +
      "<small>规则：24 点逐小时无量纲倍率（1 h 间隔），以铭牌 P/Q 为基准按固定功率因数等比例缩放；上方 P/Q 为 OpenDSS 实测端口流入功率。</small>" +
      "</section>";
  }
  if (d.kind === "Load")
    html +=
      row("铭牌 kW / kvar", d.kw + " / " + d.kvar) +
      row("原生模型 / 假设用途", d.load_model + " / " + d.profile) +
      (d.device_type === "variable_load"
        ? row("负荷驱动", "24 小时倍率曲线（固定功率因数）")
        : manual
          ? row("负荷来源", "回放场景")
          : row("时段与温度系数", num(frame.multipliers[d.profile] ?? 1, 3)));
  if (d.kind === "Generator" && kind !== "SVG")
    html +=
      '<p class="note">' +
      esc(d.buses[0]) +
      " 三相 · " +
      d.kva +
      " kVA · PQ 模型，Q=0。人工假设出力。</p>";
  content.innerHTML = html;
  edit(key);
  if (manual?.experiment && model.interventions?.[key]) trial(key);
  if (!manual && model.plan && !model.branch)
    editor(content, model, key, (plan) => run("model", { plan }), assets?.presets, openLineEditor);
  html = tr ? trace(tr) : "";
  if (frame.interval?.[key])
    html +=
      "<details><summary>刚完成区间的指令与实测</summary>" +
      trace(frame.interval[key]) +
      "</details>";
  if (!r.voltage) {
    if (!manual)
      html +=
        '<details id="native"><summary>检索全部后端原生属性</summary><div>读取中…</div></details>';
    html += "<details><summary>端子、分相量测与接线</summary>" + ports(d, r);
    for (const id of d.parents) html += item(id) + voltages(frame.readings[id], ref?.readings[id]);
    html += "</details>";
  } else {
    html +=
      row("相基准 kV", num(d.base_kv, 5)) +
      row("DSS 坐标", d.xy?.join(", ") || "缺测 · 示意补位") +
      "<h3>关联对象</h3>";
    html += Object.keys(model.devices)
      .filter((id) => model.devices[id].parents?.includes(key))
      .map(item)
      .join("");
  }
  html +=
    "<details><summary>模型来源与映射</summary><p>" +
    esc(model.network) +
    " / " +
    esc(model.master) +
    model.overlays.map((name) => " + " + esc(name)).join("") +
    "</p><small>SHA-256 · " +
    model.sha +
    "</small>" +
    Object.entries(d)
      .map(([k, v]) => row(k, JSON.stringify(v)))
      .join("") +
    "</details>";
  content.insertAdjacentHTML("beforeend", html);
  if ($("vloadCurveCanvas") && d.load_curve) {
    drawLoadCurve($("vloadCurveCanvas"), d.load_curve, r.variable_load?.hour ?? null);
  }
  $("locate").onclick = () => scene.focus(key);
  if ($("diagnose"))
    $("diagnose").onclick = () => {
      scene.home();
      show("diagnosis");
    };
  if ($("adjustWeather")) $("adjustWeather").onclick = () => show("sky");
  if ($("native"))
    $("native").ontoggle = (e) => {
      const el = e.target;
      if (el.open && !el.dataset.loaded) {
        el.dataset.loaded = 1;
        properties(key, el.lastChild);
      }
    };
}
$("panelHead").querySelector("button").onclick = hide;
for (const id of ["list", "layers", "issues", "compare", "scale", "loads", "sky"])
  $(id).onclick = () => (page === id ? hide() : show(id));
$("addLine").onclick = () => (page === "line" ? hide() : openLineEditor());
for (const op of ["undo", "reset", "step"]) $(op).onclick = () => run(op);
$("fit").onclick = () => {
  hide();
  scene.home();
};
$("plus").onclick = () => scene.scale(1.3);
$("minus").onclick = () => scene.scale(1 / 1.3);
$("pause").innerHTML = icon("pause");
$("pause").onclick = () => {
  scene.paused = !scene.paused;
  $("pause").innerHTML = icon(scene.paused ? "play" : "pause");
  $("pause").title = scene.paused ? "继续动画" : "仅暂停视觉动画";
};
$("controller").onchange = () => run("controller", { mode: $("controller").value });
$("lab").onclick = () => {
  stopRun();
  page === "lab" ? hide() : show("lab");
};
$("cockpit").onclick = () => (page === "cockpit" ? hide() : show("cockpit"));
$("edition").onchange = () => openCase($("case").value);
function openCase(mode) {
  return run("open", {
    mode: frame?.mode === "manual" ? "manual" : defaultMode,
    edition: $("network").value === "13Bus" ? $("edition").value : "research",
    carry:
      !!frame?.weather &&
      !!token &&
      (model?.network !== $("network").value ||
        model?.edition !== $("edition").value ||
        mode === "hybrid"),
    network: $("network").value,
    wind: mode === "wind",
    weather: mode === "hybrid",
  });
}
$("case").onchange = $("network").onchange = () => openCase($("case").value);
window.onkeydown = (e) => {
  if (e.key === "Escape") hide();
};
$("replay").onclick = () => openReplay();
async function bootstrap() {
  const config = await (await fetch("/studio.json")).json();
  if (config.default_mode === "manual") defaultMode = "manual";
  if (config.protocol !== 1) throw Error("Studio 协议不兼容");
  assets = config.assets;
  if (config.diagnosis) diagnosisPanel = (await import("./diagnosis.js")).panel;
  $("network").replaceChildren(...config.networks.map((n) => new Option(n, n)));
  if (!config.networks.length) await openReplay(true);
  else await openCase("base");
}
bootstrap().catch((e) => error(e.message));
