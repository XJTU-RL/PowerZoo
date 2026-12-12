import { Scene, names, phases, category } from "./scene.js";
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
let model,
  frame,
  previous,
  reference,
  token,
  busy = false,
  page = "",
  key = "",
  alerts = [],
  query = "";
const scene = new Scene($("city"), $("motion"), hover, select);
const isBus = (id) => model.devices[id].kind === "Bus";
const title = (id) => (model.devices[id].switch ? "开关线" : names[model.devices[id].kind]);
const firstP = (r) => r.powers?.[0][0];
const peak = (r) => (r.currents_a?.length ? Math.max(...r.currents_a) : null);
const minV = (r) => (Object.values(r.voltage).length ? Math.min(...Object.values(r.voltage)) : null);
const alertsFor = (r) =>
  Object.entries(r.status)
    .filter(([, v]) => v !== "正常")
    .map(([n, v]) => phases[n] + v);
const all = "Load.*";
function brief(id, f = frame) {
  const r = f.readings[id];
  if (r.enabled === false) return "停用";
  if (r.voltage) return num(minV(r), 3) + " pu " + alertsFor(r).join(" ");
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
  if (!id) return;
  el.textContent =
    title(id) + " · " + id + "\n" + brief(id) + (id.startsWith("Line.") ? "\n模型额定值未核实" : "");
  el.style.left = Math.max(0, Math.min(x + 14, innerWidth - el.offsetWidth - 8)) + "px";
  el.style.top = Math.max(0, Math.min(y + 16, innerHeight - el.offsetHeight - 8)) + "px";
}
async function api(data) {
  const response = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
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
window.addEventListener("pagehide", () => closeSession(token));
function error(message) {
  $("error").textContent = message + " · 点击关闭";
  $("error").hidden = false;
}
$("error").onclick = () => ($("error").hidden = true);
async function run(op, args = {}) {
  if (busy) return;
  busy = true;
  $("status").textContent = "求解中…";
  $("error").hidden = true;
  $("case").disabled = true;
  try {
    const data = await api({ op, token, version: frame?.version, ...args });
    if (op === "open") {
      closeSession(token);
      token = data.token;
      model = data.model;
      frame = previous = reference = null;
      query = "";
      hide();
      scene.home();
    } else if (data.token !== token || data.frame.version <= frame.version) return;
    previous = frame;
    frame = data.frame;
    scene.update(model, frame);
    $("status").textContent = "已收敛";
    $("time").textContent =
      "T + " + num(frame.seconds / 3600, 0) + " h    ·    第 " + frame.version + " 帧";
    $("undo").disabled = !frame.undo;
    counts();
    if (page) show(page);
    document.body.dataset.frame = frame.version;
    performance.mark("sandbox-frame");
  } catch (e) {
    $("status").textContent = frame ? "上次有效帧" : "加载失败";
    error(e.message);
  } finally {
    busy = false;
    $("case").value = model?.wind ? "wind" : "base";
    $("case").disabled = false;
  }
}
function counts() {
  const ids = Object.keys(frame.readings);
  const buses = ids.filter((id) => isBus(id) && alertsFor(frame.readings[id]).length);
  const over = ids.filter((id) => category(frame.readings[id], scene.threshold) === "over");
  const heavy = ids.filter((id) => category(frame.readings[id], scene.threshold) === "heavy");
  alerts = [...buses, ...over, ...heavy];
  $("issues").textContent =
    buses.length + " 母线异常  ·  " + heavy.length + " 重载 / " + over.length + " 超模型值";
  const t = Math.round(100 * scene.threshold);
  $("normal").textContent = "<" + t + "%";
  $("heavy").textContent = t + "–100%";
}
function hide() {
  page = key = "";
  panel.hidden = true;
  scene.selected = null;
  scene.draw();
}
function select(id, locate = false) {
  if (!id) {
    hide();
    return;
  }
  key = id;
  scene.selected = id;
  if (locate || scene.covered(id)) scene.focus(id);
  else scene.draw();
  show("detail");
}
function show(which) {
  if (!frame) return;
  hover();
  const same = page === which;
  page = which;
  const labels = {
    list: "设备清单",
    layers: "显示设置",
    issues: "告警设备",
    compare: "工况对比",
    scale: "全网负荷",
    detail: key,
  };
  $("panelHead").querySelector("strong").textContent = labels[page];
  const scroll = same ? panel.scrollTop : 0;
  panel.hidden = false;
  const views = {
    list: () => list(false),
    issues: () => list(true),
    layers,
    compare,
    scale: () => edit(all),
    detail,
  };
  views[page]();
  panel.scrollTop = scroll;
}
function item(id) {
  return (
    '<button class="item" data-id="' +
    esc(id) +
    '"><span>' +
    title(id) +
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
    '<input id="find" type="search" placeholder="名称、类型、母线或设备 ID"><div id="results"></div>';
  const search = $("find");
  function filter() {
    const results = ids.filter((id) =>
      [id, title(id), ...(model.devices[id].parents || [])]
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
      flow: "有功流向",
      green: "街区与景观",
      phase: "分相电压 · pu",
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
    ' pu 判断。</p><p class="note">OpenDSS · 手动模式，原生自动控制已停用。箭头为端口 1 的有功，≤ 0.01 kW 停止。</p>';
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
function summary() {
  const ref = reference || previous;
  return (
    '<p class="note">第 ' +
    frame.version +
    " 帧" +
    (ref ? " · 括号为相对第 " + ref.version + " 帧的变化" : "") +
    "</p>" +
    metric("主网进口 kW", frame.grid[0], ref?.grid[0]) +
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
    (data.limit_reason ? '<b class="alert">' + data.limit_reason + "</b>" : "")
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
        .map(([p, v]) => metric(phases[p[0]] + phases[p[1]] + " 线间 pu", v, old?.line_voltage[p], 5))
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
function detail() {
  const d = model.devices[key],
    r = frame.readings[key],
    ref = reference || previous,
    old = ref?.readings[key];
  const editable = model.controls[key],
    tr = frame.trace[key];
  let html =
    '<div class="flex"><strong>' +
    title(key) +
    " · " +
    esc(brief(key)) +
    '</strong><button id="locate">定位</button></div>' +
    '<div class="note">第 ' +
    frame.version +
    " 帧 · " +
    (editable ? "手动控制" : "只读") +
    (ref ? " · Δ 相对第 " + ref.version + " 帧" : "") +
    "</div>";
  if (r.voltage) html += voltages(r, old);
  if (r.enabled === false) html += row("状态", "停用，量测不可用");
  if (r.powers)
    html +=
      metric("端口 1 流入 kW", firstP(r), old && firstP(old)) +
      metric("端口 1 kvar", r.powers[0][1], old?.powers?.[0][1]) +
      metric("最大电流 A", peak(r), old && peak(old));
  if (r.losses)
    html += metric("有功损耗 kW", r.losses[0], old?.losses[0], 4) + row("负载率", percent(r.loading_pu));
  if (d.rating_source) html += '<p class="note">' + d.normal_a + " A · " + d.rating_source + "</p>";
  if (r.closed != null) html += row("导通", r.closed ? "闭合" : "存在断开导体");
  if (d.link) html += item(d.link);
  if (r.tap != null)
    html +=
      row("监测 / 执行绕组", d.winding + " / " + d.tap_winding) + metric("变比", r.tap, old?.tap, 5);
  if (r.soc != null)
    html +=
      metric("SOC %", 100 * r.soc, old && 100 * old.soc) +
      row("额定 / 保留", d.max_kwh + " kWh / " + percent(d.reserve));
  if (d.kind === "Load") html += row("铭牌 kW / kvar", d.kw + " / " + d.kvar);
  if (d.kind === "Generator")
    html += '<p class="note">680 三相 · 600 kVA · 恒 PQ，Q=0。人工假设出力，无实测曲线。</p>';
  content.innerHTML = html;
  edit(key);
  html = tr ? trace(tr) : "";
  if (frame.interval?.[key])
    html +=
      "<details><summary>刚完成区间的指令与实测</summary>" + trace(frame.interval[key]) + "</details>";
  if (!r.voltage) {
    html +=
      '<details id="native"><summary>检索全部 OpenDSS 原生属性</summary><div>读取中…</div></details>';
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
    "<details><summary>模型来源与映射</summary><p>13Bus / " +
    esc(model.master) +
    (model.wind ? " + wind.dss" : "") +
    "</p><small>SHA-256 · " +
    model.sha +
    "</small>" +
    Object.entries(d)
      .map(([k, v]) => row(k, JSON.stringify(v)))
      .join("") +
    "</details>";
  content.insertAdjacentHTML("beforeend", html);
  $("locate").onclick = () => scene.focus(key);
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
for (const id of ["list", "layers", "issues", "compare", "scale"])
  $(id).onclick = () => (page === id ? hide() : show(id));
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
$("case").onchange = (e) => run("open", { wind: e.target.value === "wind" });
window.onkeydown = (e) => {
  if (e.key === "Escape") hide();
};
run("open", { wind: false });
