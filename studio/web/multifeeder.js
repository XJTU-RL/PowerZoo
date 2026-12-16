import {
  layoutControls,
  packLayout,
  resolveLayout,
} from "./experiment-layout.js";
import { isDeviceProtocol } from "./feeder-protocol.js";
import { traceFiles, feederFile, bindFeederFile } from "./feeder-flow.js";
import { createDecisionPair } from "./decision-pair.js";
import { createMechanical } from "./mechanical.js";
import { createCatalog, fingerprint } from "./experiment-catalog.js";
import { createDiff, incompatibility } from "./experiment-diff.js";
import {
  createDecisionView,
  decisionFile,
  bindDecisionFile,
} from "./decision-view.js";
import { comparisonBoard } from "./comparison-board.js";
import { gridMap, readGridFile } from "./grid-map.js";
import { readMatrix } from "./matrix.js";
import {
  readInput,
  policyName,
  dispatchText,
  modeName,
  transferPanel,
  transferLabel,
  continuousLabel,
  deviceTeam,
} from "./matrix-input.js";
import {
  zonePanel,
  readWeatherFile,
  exampleWeather,
  validatePreview,
  weatherElapsed,
} from "./zone-panel.js";
import { feederPanel, hasFeederDevice } from "./feeder-panel.js";
import { draw } from "./archipelago.js";
import {
  demo,
  readHolds,
  stations,
  gap,
  holdIndex,
  controllers,
  storageState,
  flowReading,
  batteryRamp,
} from "./holds.js";

const $ = (id) => document.getElementById(id);
const panel = feederPanel(seek, {
  onSelect: (...args) => board.pick(...args),
  onCamera: (s) => board.camera(s),
  onHeat: update,
});
const board = comparisonBoard(panel, enter, refreshGrid);
const renderPair = createDecisionPair($("decisionPair"), seek);
const differences = createDiff($("comparison"), seek, {
  pause,
  renderPair,
  locate(i, target, run) {
    const station = stations.indexOf(target.station);
    if (station < 0) return;
    pause();
    $("traceRun").selectedIndex = board.runs.indexOf(run);
    if (selected !== String(station)) {
      const url = "#" + target.station;
      if (inside) history.replaceState(history.state, "", url);
      else
        history.pushState(
          { sandbox: true, fromGrid: transmission, previous: location.hash },
          "",
          url,
        );
      route();
    }
    seek(i);
    panel.locateUnit(target.id);
    renderPair.selectMetric(target.metric);
    $("jumpPair").parentElement.scrollIntoView({ block: "start" });
  },
});
const mechanics = createMechanical($("mechanical"));
const decisions = new Map();

async function traceDigest(data) {
  const file = traceFiles.get(data);
  return file ? fingerprint(file) : null;
}
let previousRuns;
function renderDecisions(runs, unit) {
  const picker = $("traceRun");
  if (previousRuns !== runs) {
    const last = previousRuns?.[+picker.value];
    for (const [run, panel] of decisions)
      if (!runs.includes(run)) {
        panel.el.remove();
        decisions.delete(run);
      }
    picker.replaceChildren(
      ...runs.map((run, i) => new Option(run.label, String(i))),
    );
    picker.selectedIndex = Math.max(0, runs.indexOf(last));
    $("traceChoice").hidden = runs.length === 1;
    previousRuns = runs;
  }
  const run = runs[+picker.value];
  if (!decisions.has(run)) {
    const el = document.createElement("div");
    $("decisions").append(el);
    decisions.set(run, {
      el,
      render: createDecisionView(el, seek, { traceDigest }),
    });
  }
  for (const [key, panel] of decisions) panel.el.hidden = key !== run;
  decisions.get(run).render(run.frames, index, selected, unit);
}
$("traceRun").onchange = update;
$("jumpPair").onclick = () =>
  $("decisionPair").scrollIntoView({ block: "center" });
let inside = false,
  transmission = false;
const gridView = gridMap(enter, refreshGrid);
function refreshGrid() {
  plots = null;
  update();
}
$("genMetric").onchange = refreshGrid;
const canvas = $("primaryMap").querySelector("canvas");
const names = ["总览", "主网", ...stations];
const keys = ["overview", "grid", "0", "1", "2"];
let selected = "grid",
  frames,
  index,
  timer,
  source,
  sample,
  display,
  plots;
const fmt = (v, d = 2) =>
  Number.isFinite(v) ? Number(v.toFixed(d)).toFixed(d) : "缺测";

// 源轨迹和导出 CSV 始终用 kW，只有屏幕读数按轨迹版本换算。
function presentation(meta) {
  if (!meta)
    return {
      grid: "IEEE9",
      order: "请求",
      unit: "kW",
      power: (kw) => fmt(kw),
      shortfall: (s) => Math.max(0, s.request - s.delivered),
    };
  return {
    grid: meta.frequency_source === "coi" ? "三机等值" : "IEEE9",
    controller: meta.matrix
      ? policyName(meta.arm, meta.source, meta)
      : controllers.get(meta.arm),
    order:
      meta.matrix || ["fixed", "adaptive"].includes(meta.arm) ? "分配" : "请求",
    unit: "MW",
    power: (kw) => (Number.isFinite(kw) ? fmt(kw / 1000, 3) : "缺测"),
    shortfall: gap,
  };
}

const sum = (rows, key) => rows.reduce((acc, s) => acc + s[key], 0);
const series = (key) =>
  frames.map((f) =>
    selected === "grid" ? sum(f.sites, key) : f.sites[selected][key],
  );

function plot(el, lines, label) {
  const w = el.clientWidth,
    h = el.clientHeight,
    left = 70,
    right = w - 12;
  const generator = el.classList.contains("genCurve"),
    frequency = el.id === "hz" || generator,
    full = !!frames.meta;
  const times = frequency
    ? (frames.trace?.map((r) => r[0]) ??
      frames.map((f) => (generator ? f.t : f.sampleTime)))
    : frames.map((f) => f.t);
  const first = times[0],
    last = frames.meta?.duration_s ?? times.at(-1);
  const x = (t) => left + ((right - left) * (t - first)) / (last - first || 1);
  const values = lines.flatMap((l) => l.values).filter(Number.isFinite);
  if (!values.length) {
    el.innerHTML =
      '<text x="50%" y="55%" text-anchor="middle" fill="#688190">无可用量测</text>';
    el.onclick = null;
    return () => {};
  }
  let lo = Math.min(...values),
    hi = Math.max(...values);
  if (lo === hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  const y = (v) => 10 + ((h - 34) * (hi - v)) / (hi - lo);
  let svg = [lo, (hi + lo) / 2, hi]
    .map(
      (v) =>
        `<path d="M${left} ${y(v)}H${right}" stroke="#dce6ed"/><text x="0" y="${y(v) + 4}">${label(v)}</text>`,
    )
    .join("");
  for (const { values, color } of lines) {
    // Preserve all 20 ms samples. A held power never ramps between frames.
    const segments = values
      .map((v, i) => {
        if (!Number.isFinite(v)) return "|";
        const point = x(times[i]) + "," + y(v);
        return !frequency && full
          ? point + " " + x(frames[i].end) + "," + y(v)
          : point;
      })
      .join(" ")
      .split("|");
    for (const points of segments) {
      if (points.trim())
        svg += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.4"/>`;
    }
    svg += `<circle r="4" fill="${color}" stroke="white"/>`;
  }
  svg += `<line y1="3" y2="${h - 20}" stroke="#426579" stroke-dasharray="3 3"/>`;
  for (const t of new Set([first, (first + last) / 2, last]))
    svg += `<text text-anchor="${t === last ? "end" : "middle"}" x="${x(t)}" y="${h - 3}">${fmt(t, 2)} s</text>`;
  el.innerHTML = `<g font-size="11" fill="#4d687f">${svg}</g>`;
  el.onclick = (e) => {
    const portion = Math.max(
      0,
      Math.min(
        1,
        (e.clientX - el.getBoundingClientRect().left - left) / (right - left),
      ),
    );
    const t = first + portion * (last - first);
    if (full) return seekSample(sampleAt(t));
    seek(Math.round(portion * (frames.length - 1)));
  };
  const cursor = el.querySelector("line");
  const markers = el.querySelectorAll("circle");
  return () => {
    const i = frequency && full ? sample : index;
    const cx = x(full ? frames.trace[sample][0] : times[i]);
    cursor.setAttribute("x1", cx);
    cursor.setAttribute("x2", cx);
    markers.forEach((marker, j) => {
      const value = lines[j].values[i];
      marker.style.display = Number.isFinite(value) ? "" : "none";
      if (!Number.isFinite(value)) return;
      marker.setAttribute("cx", cx);
      marker.setAttribute("cy", y(value));
    });
  };
}

function exchangeText(actual) {
  const [p, q] = Array.isArray(actual?.pcc) ? actual.pcc : [];
  const active = Number.isFinite(p)
    ? (p < 0 ? "配网 → 主网反送 " : p > 0 ? "主网 → 配网进口 " : "净交换 ") +
      fmt(Math.abs(p)) +
      " kW"
    : "有功缺测";
  const reactive = Number.isFinite(q) ? "Q " + fmt(q) + " kvar" : "无功缺测";
  return "PCC " + active + " · " + reactive;
}

function updateCells(site, actual) {
  const levels = Number.isFinite(site.soc)
    ? [site.soc]
    : Array.isArray(actual?.soc_after)
      ? actual.soc_after
      : [];
  const root = $("cells");
  if (root.childElementCount !== levels.length) {
    root.replaceChildren(
      ...levels.map(() => {
        const label = document.createElement("span");
        label.innerHTML = "<i><b></b></i><small></small>";
        return label;
      }),
    );
  }
  levels.forEach((v, i) => {
    const cell = root.children[i];
    const valid = Number.isFinite(v) && v >= 0 && v <= 1;
    cell.querySelector("i").hidden = !valid;
    const fill = cell.querySelector("b");
    fill.style.width = valid ? v * 100 + "%" : "0";
    fill.style.backgroundColor = v <= 0.2 ? "#e99220" : "#008875";
    cell.querySelector("small").textContent =
      (Number.isFinite(site.soc) ? "站级" : "储能 " + (i + 1)) +
      " SOC " +
      (valid ? fmt(v * 100) + "%" : "缺测");
  });
}

function stationContext(i) {
  if (!frames.meta) return "";
  const copies = frames.meta.feeder_copies?.[stations[i]];
  const rate = batteryRamp(frames[index - 1], frames[index], i);
  return (
    (copies ? "代表 " + copies + " 份馈线 · " : "") +
    "储能爬坡（差分）" +
    (rate == null ? "缺测" : display.power(rate) + " MW/s")
  );
}

function timeline(meta) {
  const root = $("phases");
  root.replaceChildren();
  root.hidden = $("origin").hidden = !meta;
  if (!meta) return;
  const { start_s, stop_s } = meta.event;
  const times = [meta.start_s ?? 0, start_s, stop_s, meta.duration_s];
  if (isDeviceProtocol(meta.protocol)) {
    root.hidden = true;
    $("origin").textContent =
      (meta.protocol === "r510"
        ? "R5.10 · 冻结互换 · " + meta.policyLabel
        : "R5.9 · " + meta.arm + " · " + meta.plan) +
      " · " +
      meta.step_mw +
      " MW · 工况 " +
      meta.case +
      " · external-bus8 无支援外部输入 · 执行 29.9–59.8 s，到账窗口 [30, 60) s";
    return;
  }
  ["稳态", "扰动", "恢复"].forEach((name, i) => {
    const duration = times[i + 1] - times[i];
    if (!duration) return;
    const button = document.createElement("button");
    button.textContent = name + " " + times[i] + "–" + times[i + 1] + " s";
    button.style.flex = String(duration);
    button.dataset.start = times[i];
    button.dataset.stop = times[i + 1];
    button.onclick = () => seekSample(sampleAt(times[i]));
    root.append(button);
  });
  const labels = [
    meta.source === "external-bus8"
      ? (meta.protocol === "r57" ? "R5.7" : "R5.6") +
        " · external-bus8 外部输入 · 无闭环频率"
      : meta.matrix
        ? "R5.5 · 固定输入诊断 · 无闭环频率"
        : meta.frequency_source === "bus8"
          ? "原生 Bus8"
          : "三机等值 COI",
    display.controller,
  ];
  if (meta.protocol === "r57")
    labels.push("下层 " + meta.controller.lower, meta.arm);
  else if (meta.source === "external-bus8") labels.push(meta.arm);
  else if (meta.matrix) labels.push(meta.arm, "底层执行器固定");
  if (Number.isInteger(meta.case)) labels.push("工况 " + meta.case);
  if (meta.electrical_step_s)
    labels.push("电气步长 " + meta.electrical_step_s + " s");
  if (meta.fixed_input_gate != null)
    labels.push(
      "固定输入时钟核验" +
        (meta.fixed_input_gate ? "通过" : "未通过") +
        "，不代表策略改善",
    );
  if (typeof meta.study_commit === "string")
    labels.push("研究版本 " + meta.study_commit.slice(0, 8));
  $("origin").textContent = labels.join(" · ");
}

function stationOverlay(f, site) {
  const actual = f.actual?.[stations[selected]];
  const { power, unit } = display;
  const value = (kw) => (Number.isFinite(kw) ? power(kw) + " " + unit : "缺测");

  $("stationPower").textContent =
    (frames.meta?.source === "external-bus8"
      ? display.mode(site) + " · "
      : "") +
    (display.deviceLevel && site.devices.some((d) => d.agent_id)
      ? "仅指有功分配偏好，设备仍可出力 · "
      : "") +
    "站级储能" +
    storageState(site.battery) +
    " " +
    value(site.battery) +
    " · 光伏实发 " +
    value(site.pv) +
    (site.raw
      ? " · PCC 无功实交 " + fmt(site.raw.delivered_mvar, 4) + " Mvar"
      : "") +
    (frames.meta ? " · " + stationContext(selected) : "");
  updateCells(site, actual);
  $("scaleCaption").textContent =
    " 0.95 · 1.00 · 1.05 pu　" +
    (display.deviceLevel ? "仅设备接入点 · " : "") +
    (f.demoVoltage
      ? "合成示意 · 未求解"
      : (stations[selected] === "IEEE37" ? "线电压" : "相电压") +
        " · 取偏离 1 最大的量测");
  const thermal = actual?.thermal_coverage?.loading_pu;
  $("thermalLegend").hidden = !thermal;
  $("exchange").textContent =
    (display.deviceLevel
      ? "上层派单 " +
        (f.issued == null ? "无" : fmt(f.issued, 1) + " s") +
        " → 设备执行 " +
        fmt(f.device, 1) +
        " s → PCC 到账 " +
        fmt(f.receive, 1) +
        " s · "
      : "") +
    "PCC 相对基线实交 " +
    value(site.delivered) +
    " · " +
    (actual?.pcc ? exchangeText(actual) : "未提供绝对潮流") +
    (Number.isFinite(actual?.max_loading)
      ? " · 最大负载率 " + fmt(actual.max_loading * 100) + "%"
      : "");
}

// 光伏含基态，单独定标以免遮住储能的小幅变化。
function sitePlots() {
  const root = $("sitePlots");
  root.replaceChildren();
  const { power, unit } = display;
  const metrics = [
    ["battery", "储能实发", "#087970"],
    ["pv", "光伏实发", "#b55d12"],
  ];
  return stations.map((name, i) => {
    const card = document.createElement("div");
    card.className = "site-card";
    card.innerHTML = `<div class="site-head"><strong>${name} · Bus ${[8, 6, 5][i]}</strong><span></span></div>
      <div class="site-flow"></div><div class="site-ramp"></div>
      ${metrics
        .map(
          ([
            key,
            label,
            color,
          ]) => `<div class="site-reading" style="color:${color}">${label}<b data-value="${key}"></b></div>
      <svg role="img" aria-label="${name} ${label}（${unit}）"></svg>`,
        )
        .join("")}
      <div class="site-delta"></div>`;
    root.append(card);
    const curves = metrics.map(([key, , color], j) => {
      const values = frames.map((f) => f.sites[i][key]);
      const cursor = plot(
        card.querySelectorAll("svg")[j],
        [{ values, color }],
        power,
      );
      const readout = card.querySelector('[data-value="' + key + '"]');
      return (site) => {
        readout.textContent = Number.isFinite(site[key])
          ? power(site[key]) + " " + unit
          : "缺测";
        cursor();
      };
    });
    const soc = card.querySelector("span"),
      flow = card.querySelector(".site-flow"),
      ramp = card.querySelector(".site-ramp"),
      delta = card.querySelector(".site-delta");
    return (f) => {
      const site = f.sites[i];
      soc.textContent =
        storageState(site.battery) +
        (Number.isFinite(site.soc)
          ? " · SOC " + fmt(site.soc * 100) + "%"
          : "");
      ramp.textContent = stationContext(i);
      flow.textContent =
        (frames.meta?.matrix
          ? (display.r59 ? "本拍能力 " : "上报 ") +
            power(site.offer) +
            (frames.meta.source === "external-bus8"
              ? " · " + display.mode(site)
              : " · 出价位 " + (site.bid ?? "缺测")) +
            " · "
          : display.order === "分配"
            ? "上报缺测 · "
            : "") +
        display.order +
        " " +
        power(site.request) +
        " · PCC 实交 " +
        power(site.delivered) +
        " " +
        unit;
      delta.textContent = frames.meta
        ? "光伏增量 " +
          (Number.isFinite(site.pvDelta)
            ? power(site.pvDelta) + " " + unit
            : "缺测")
        : f.actual?.[name]?.pcc
          ? exchangeText(f.actual[name])
          : "";
      if (site.raw)
        delta.textContent +=
          " · PCC 无功实交 " +
          fmt(site.raw.delivered_mvar, 4) +
          " Mvar · " +
          (site.raw.q_used
            ? "已用无功校正"
            : site.raw.q_used === false
              ? "未用无功校正"
              : "无功状态缺测");
      curves.forEach((render) => render(site));
    };
  });
}

function machinePlots() {
  const rows = transmission ? gridView.readings(frames) : null;
  $("genPlots").hidden = !rows;
  if (!rows) return [];
  const key = $("genMetric").value;
  return [...document.querySelectorAll(".genCurve")].map((el, i) => {
    const values = rows.map((row) => row?.generators?.["G" + (i + 1)]?.[key]);
    return plot(
      el,
      [{ values, color: ["#087970", "#3867b0", "#b76715"][i] }],
      (v) => fmt(v, key === "speed_pu" ? 5 : 3),
    );
  });
}
function makePlots() {
  const request = series("request"),
    delivered = series("delivered");
  const kw = plot(
    $("kw"),
    [
      { values: request, color: "#cc681c" },
      { values: delivered, color: "#087970" },
    ],
    display.power,
  );
  const hz = plot(
    $("hz"),
    [
      {
        values: frames.trace?.map((r) => r[1]) ?? frames.map((f) => f.hz),
        color: "#3867b0",
      },
    ],
    (v) => fmt(v, 5),
  );
  if (frames.meta) {
    const { start_s, stop_s } = frames.meta.event;
    let peak = 0,
      energy = 0;
    frames.forEach((f, i) => {
      if (frames.meta.matrix) {
        if (f.receive < start_s || f.receive >= stop_s) return;
        if (frames[peak].receive < start_s || delivered[i] > delivered[peak])
          peak = i;
        energy += delivered[i] * frames.meta.hold_s;
        return;
      }
      if (delivered[i] > delivered[peak]) peak = i;
      energy +=
        delivered[i] *
        Math.max(0, Math.min(stop_s, f.end) - Math.max(start_s, f.t));
    });
    $("peak").textContent =
      (frames.meta.matrix ? "扰动峰值 · 执行 " : "实交峰值 · ") +
      fmt(frames[peak].t) +
      " s";
    $("peak").onclick = () => seek(peak);
    $("statistics").textContent =
      (selected === "grid" ? "三站合计" : stations[selected]) +
      (frames.meta.matrix
        ? " · 按接收时刻统计 · 扰动期峰值 "
        : " · 实交峰值 ") +
      fmt(delivered[peak] / 1000, 6) +
      " MW · " +
      start_s +
      "–" +
      stop_s +
      " s 平均实交 " +
      fmt(energy / (stop_s - start_s) / 1000, 6) +
      " MW";
  }
  return {
    request,
    delivered,
    kw,
    hz,
    machines: machinePlots(),
    sites: inside ? [] : sitePlots(),
  };
}

function update() {
  const f = frames[index],
    grid = selected === "grid",
    s = f.sites[selected],
    meta = frames.meta;
  const { grid: model, controller, power, unit, shortfall } = display;
  const [time, reading] = frames.trace?.[sample] ?? [f.sampleTime, f.hz];
  display.weather = zones.render(
    weatherElapsed(meta ? time : f.t, frames[0].t),
    selected,
  );
  $("stamp").textContent = fmt(meta ? time : f.t, 3) + " s";
  $("scrub").value = sample;
  $("prev").disabled = sample === 0;
  $("next").disabled = sample === +$("scrub").max;
  $("role").textContent = grid
    ? model + " · " + (controller || "慢层调度")
    : stations[selected] + " · Bus " + [8, 6, 5][selected];
  $("description").textContent = isDeviceProtocol(meta?.protocol)
    ? meta.step_mw +
      " MW 扰动 · " +
      (meta.policyLabel ?? "方案 " + meta.plan) +
      "。设备指令和 OpenDSS 端口读回分列。能力为当前拍记录。"
    : meta?.source === "external-bus8"
      ? meta.step_mw +
        " MW 扰动 · " +
        meta.arm +
        (meta.protocol === "r57"
          ? "。下层 " +
            meta.controller.lower +
            " · 设备端口为 OpenDSS 仿真读回。"
          : "。按生效订单展示站间转移和站内执行模式。")
      : meta?.matrix
        ? `${meta.step_mw} MW 扰动 · ${meta.arm}。表中上报和分配按正在执行的派单对齐。学习策略仅调整站级出价。`
        : meta
          ? `${meta.nominal_hz} Hz · Bus ${meta.event.bus} 扰动 ${meta.step_mw} MW（${meta.event.start_s}–${meta.event.stop_s} s）。` +
            (meta.arm === "droop"
              ? "本地下垂按快层频率控制，无慢层派单。"
              : meta.arm === "none"
                ? "无支援对照，无慢层派单。"
                : `${controller}每 ${meta.dispatch_s} 秒分配一次。`)
          : grid
            ? "PPO 每 2 秒选择三站优先次序。下垂规则给出需求，各站按可用能力接收分配。"
            : "快层每秒依次选择储能和光伏动作。三站共享两套冻结策略参数。光伏实发含基态功率。";
  const rows = meta?.matrix
    ? [
        ["备用容量", fmt(meta.contract_mw) + " MW"],
        ["派单 / 执行周期", "0.2 s / 0.1 s"],
        [
          "执行对应系统请求",
          f.systemRequest == null ? "缺测" : power(f.systemRequest) + " MW",
        ],
      ]
    : meta
      ? [
          [
            "调频合约容量",
            Number.isFinite(meta.contract_mw)
              ? meta.contract_mw + " MW"
              : "未提供",
          ],
          [
            "下垂增益",
            Number.isFinite(meta.gain_mw_per_hz)
              ? meta.gain_mw_per_hz + " MW/Hz"
              : "未提供",
          ],
          [
            "上行 / 下行延时",
            [meta.uplink_s, meta.downlink_s]
              .map((v) =>
                Number.isFinite(v) ? fmt(v * 1000, 0) + " ms" : "缺测",
              )
              .join(" / "),
          ],
          [
            "功率更新 / 频率采样",
            meta.hold_s + " s / " + meta.measurement_s + " s",
          ],
        ]
      : grid
        ? [
            ["慢层 · 站点优先序", "1 个策略"],
            ["快层 · 储能与光伏", "3 站 × 2 角色"],
          ]
        : [
            ["储能智能体 → 电池组", s.battery],
            ["光伏智能体 → 光伏阵列", s.pv],
          ];
  $("agents").innerHTML = rows
    .map(
      ([name, v]) =>
        `<div><span>${name}</span><b>${grid || meta ? v : v == null ? "缺测" : fmt(v) + " kW"}</b></div>`,
    )
    .join("");
  $("portRows").innerHTML = f.sites
    .map(
      (r, i) =>
        `<tr class="${String(i) === selected ? "active" : ""}"><td>${stations[i]}</td>${display.order === "分配" ? "<td>" + power(r.offer) + "</td>" : ""}<td>${power(r.request)}</td><td>${power(r.delivered)}</td><td>${power(shortfall(r))}</td></tr>`,
    )
    .join("");
  mechanics(frames, index, selected);
  $("operations").hidden = inside;
  plots ??= makePlots();
  const { request, delivered } = plots;
  $("power").innerHTML =
    `${grid ? "三站合计" : stations[selected]}　<i>${display.order} ${power(request[index])}</i>　<em>PCC 实交 ${power(delivered[index])}</em>${meta && !grid ? "　缺口 " + power(shortfall(s)) : ""} ${unit}`;
  const location =
    meta?.source === "external-bus8"
      ? "external-bus8 · 无支援外部输入 · 非闭环"
      : meta?.matrix
        ? "无支援输入 · 非闭环"
        : meta
          ? meta.frequency_source === "bus8"
            ? "原生 Bus8"
            : "三机等值 · 惯量中心 COI"
          : "主网采样频率";
  $("frequency").textContent =
    location +
    " " +
    (reading == null ? "缺测" : fmt(reading, 6) + " Hz") +
    " · " +
    fmt(time, 3) +
    " s";
  $("clock").hidden = !meta;
  if (meta) {
    for (const button of $("phases").children) {
      const active =
        time >= +button.dataset.start &&
        (time < +button.dataset.stop ||
          (time === meta.duration_s &&
            button === $("phases").lastElementChild));
      button.setAttribute("aria-current", active ? "step" : "false");
    }
    display.renderTransfer?.(f, selected);
    if (meta.matrix)
      $("dispatch").textContent = isDeviceProtocol(meta.protocol)
        ? "按协议对齐订单、执行与到账。能力取本拍记录。" +
          (f.device < 30.6 ? "策略选择前" : "30.6 s 选择的偏好持续生效。")
        : dispatchText(f, time);
    const stamp = (v) => (v == null ? "无" : fmt(v, 3) + " s");
    const label = meta.arm === "droop" ? "本地测频" : "派单";
    const endNote =
      sample === frames.trace.length - 1
        ? meta.matrix
          ? "终点无新功率段 · "
          : `${time} 秒仅有频率采样，功率显示上一段 · `
        : "";
    $("clock").textContent = display.deviceLevel
      ? endNote +
        "上层派单 " +
        stamp(f.issued) +
        " · 设备执行 " +
        stamp(f.device) +
        " · PCC 到账 " +
        stamp(f.receive)
      : endNote +
        `功率区间 [${fmt(f.t, 1)}, ${fmt(f.end, 1)}) s · ${label} ${stamp(f.issued)} · 执行 ${stamp(f.device)} · 主网接收 ${stamp(meta.matrix ? f.receive : f.t)}`;
  }
  plots.kw();
  plots.hz();
  plots.machines.forEach((render) => render());
  if (!inside) {
    $("siteTime").textContent =
      (meta
        ? "功率段 [" + fmt(f.t, 1) + ", " + fmt(f.end, 1) + ")"
        : fmt(f.t, 3)) +
      " s · " +
      unit;
    plots.sites.forEach((render) => render(f));
  }
  if (inside) {
    stationOverlay(f, s);
    panel.update(
      f,
      power,
      display.weather?.[selected],
      reduced.matches ? 0 : zones.time(),
      frames,
      index,
    );
  } else {
    const delta = flowReading(f, 0).kind === "delta";
    $("flowNote").textContent = delta
      ? "紫色箭头表示相对基线的调节方向，指向主网表示减少进口。绝对潮流未知。"
      : "蓝色箭头表示 PCC 实际有功方向。零功率或缺测时不显示。";
    if (display.signals && frames.meta?.matrix && !transmission)
      $("flowNote").textContent +=
        " 青色圆点为上报，橙色方块为生效指令。动画速度仅作示意。";
    if (transmission)
      gridView.render(
        f,
        meta,
        meta ? time : f.t,
        display,
        reduced.matches ? 0 : performance.now() / 1000,
      );
    else
      draw(
        canvas,
        selected,
        enter,
        reduced.matches ? 0 : performance.now() / 1000,
        f,
        display,
      );
  }
  analysis(meta ? time : f.t, reduced.matches ? 0 : performance.now() / 1000);
}
function analysis(time, motion) {
  const unit = inside ? panel.unitId() : null;
  const runs = board.runs;
  $("comparison").hidden = runs.length < 2;
  if (runs.length > 1) {
    board.render({
      index,
      selected,
      unitId: unit,
      transmission,
      time,
      motion,
      asset: $("asset").value,
    });
  }
  differences(runs, index, selected, unit);
  $("jumpPair").hidden = $("decisionPair").hidden;
  renderDecisions(runs, unit);
}
function enter(key) {
  const hash =
    key === "overview" ? "" : key === "grid" ? "#IEEE9" : "#" + stations[key];
  if (location.hash === hash) return;
  if (history.state?.sandbox && history.state.previous === hash) {
    history.back();
    return;
  }
  if (inside && key !== "grid" && key !== "overview")
    history.replaceState(history.state, "", hash);
  else
    history.pushState(
      { sandbox: true, fromGrid: transmission, previous: location.hash },
      "",
      hash || location.pathname,
    );
  route();
}
function route() {
  const dest = location.hash.slice(1),
    idx = stations.indexOf(dest);
  if (inside) panel.close();
  transmission = dest === "IEEE9";
  inside = idx >= 0;
  $("transmission").hidden = $("gridInfo").hidden = !transmission;
  $("inside").hidden = $("inventory").hidden = !inside;
  document.querySelector(".map").hidden = inside || transmission;
  $("summary").hidden = inside;
  $("hint").textContent = inside
    ? "拖动平移 · 滚轮缩放 · 选择设备查看量测"
    : transmission
      ? "点选机组、母线或支路查看属性 · 点击配网岛下钻"
      : "点击主网查看九母线接线，点击配网岛进入站内沙盘";
  if (inside) panel.open(stations[idx]);
  $("back").textContent = history.state?.fromGrid ? "← 返回主网" : "← 返回总览";
  select(inside ? String(idx) : "grid");
}
function back() {
  if (inside && history.state?.sandbox) history.back();
  else enter("overview");
}
$("back").onclick = back;
$("gridBack").onclick = () => enter("overview");
window.addEventListener("keydown", (e) => {
  if ((inside || transmission) && e.key === "Escape") back();
});
window.addEventListener("popstate", route);
function select(key) {
  selected = key;
  plots = null;
  document
    .querySelectorAll("#workspace nav button")
    .forEach((b, i) =>
      b.setAttribute(
        "aria-pressed",
        String(keys[i] === (!inside && !transmission ? "overview" : key)),
      ),
    );
  update();
}
names.forEach((name, i) => {
  const button = document.createElement("button");
  button.textContent = name;
  button.onclick = () => enter(keys[i]);
  document.querySelector("#workspace nav").append(button);
});
function pause() {
  cancelAnimationFrame(timer);
  timer = null;
  $("play").textContent = "▶ 播放";
}
function move(i) {
  sample = Math.max(0, Math.min(+$("scrub").max, i));
  index = frames.trace ? holdIndex(frames, frames.trace[sample][0]) : sample;
  update();
}
function sampleAt(t) {
  return Math.round((t - frames.trace[0][0]) / frames.meta.measurement_s);
}
function seekSample(i) {
  pause();
  move(i);
}
function seek(i) {
  seekSample(frames.meta ? sampleAt(frames[i].t) : i);
}
function play() {
  if (sample === +$("scrub").max) move(0);
  const origin = sample,
    start = performance.now();
  const interval =
    (1000 * (frames.meta?.measurement_s ?? 1)) / Number($("speed").value);
  $("play").textContent = "Ⅱ 暂停";
  function tick(now) {
    const target = origin + Math.floor(Math.max(0, now - start) / interval);
    if (target !== sample) move(target);
    if (sample === +$("scrub").max) return pause();
    timer = requestAnimationFrame(tick);
  }
  timer = requestAnimationFrame(tick);
}
$("play").onclick = () => (timer ? pause() : play());
$("speed").onchange = () => {
  if (timer) {
    pause();
    play();
  }
};
$("prev").onclick = () => seekSample(sample - 1);
$("next").onclick = () => seekSample(sample + 1);
$("scrub").oninput = (e) => seekSample(+e.target.value);
let revision = 0;
function runLabel(file, data, slot) {
  return String.fromCharCode(65 + slot) + " · " + file;
}
const inputFiles = new WeakMap();
async function readExperiment(file, frequency) {
  const data = await (/\.json(?:\.gz)?$/i.test(file.name)
    ? readMatrix(file)
    : readHolds(file));
  if (frequency && data.meta?.matrix)
    data.trace = await readInput(frequency, data);
  traceFiles.set(data, file);
  if (frequency && data.meta?.matrix) inputFiles.set(data, frequency);
  return data;
}
function makePeer(file, data, slot) {
  const label = runLabel(file.name, data, slot);
  const peer = {
    slot,
    frames: data,
    label,
    display: presentation(data.meta),
  };
  peer.display.deviceLevel = data.meta?.protocol === "r57";
  if (data.meta?.source === "external-bus8") {
    peer.display.mode = peer.display.deviceLevel
      ? deviceTeam
      : (s) => modeName(s.raw.mode);
    peer.display.shiftLabel = peer.display.deviceLevel
      ? continuousLabel
      : transferLabel;
  }
  if (isDeviceProtocol(data.meta?.protocol)) configure59(peer.display);
  return peer;
}
async function loadExperiment(file, slot = 0, frequency = null) {
  if (slot && frames[0].synthetic) throw Error("请先载入 A 作为基准");
  const ticket = ++revision;
  pause();
  const data = await readExperiment(file, frequency);
  if (ticket !== revision) throw Error("已切换载入任务");
  if (slot === 0) {
    install(data, "本地轨迹 · 未核验来源 · " + file.name, 0, file.name);
    if (frequency && data.meta?.matrix)
      $("inputStatus").textContent =
        frequency.name + " · 无支援外部输入，仅供对照";
  } else {
    for (const run of board.runs) {
      if (run.slot === slot) continue;
      const reason = incompatibility(run.frames, data);
      if (reason) throw Error(reason);
    }
    const peer = makePeer(file, data, slot);
    board.set(
      [...board.runs.filter((r) => r.slot !== slot), peer].sort(
        (a, b) => a.slot - b.slot,
      ),
    );
    refreshGrid();
  }
}
function configure59(style) {
  style.r59 = true;
  style.deviceLevel = true;
  style.mode = (site) => "损耗 " + fmt(site.raw.loss_mw, 2) + " MW";
  style.shiftLabel = null;
}
function install(data, label, start, filename = label) {
  revision++;
  pause();
  gridView.reset();
  frames = data;
  zones.reset(!!data[0].synthetic);
  source = label;
  index = start;
  sample = start;
  display = presentation(data.meta);
  display.signals = $("signals").getAttribute("aria-pressed") === "true";
  $("signals").hidden = !data.meta?.matrix;
  display.particles = $("particles").getAttribute("aria-pressed") === "true";
  timeline(data.meta);
  $("reportHead").hidden = display.order !== "分配";
  $("allocation").textContent = display.order;
  $("powerUnit").textContent = display.unit;
  $("gapLabel").textContent = data.meta ? "方向缺口" : "正欠交";
  $("gapNote").textContent = data.meta
    ? "实交为并网点相对基线的功率变化，正值表示减少进口。按请求方向计算缺口，无请求时实交为残余。"
    : "正欠交按站取请求减实交的正部。PCC 实交包含网损等影响，与设备出力之和可能不同。";
  $("csv").textContent = data.meta ? "导出 CSV（kW）" : "导出 CSV";
  $("matrixTools").hidden = !data.meta?.matrix;
  display.renderTransfer = transferPanel($("transfer"), data, seek);
  display.deviceLevel = data.meta?.protocol === "r57";
  display.mode = display.deviceLevel
    ? deviceTeam
    : display.renderTransfer
      ? (site) => modeName(site.raw.mode)
      : null;
  $("unitCsv").hidden =
    !display.deviceLevel && !isDeviceProtocol(data.meta?.protocol);
  display.shiftLabel = display.deviceLevel
    ? continuousLabel
    : display.renderTransfer
      ? transferLabel
      : null;
  if (isDeviceProtocol(data.meta?.protocol)) configure59(display);
  $("reportHead").textContent = display.r59 ? "能力" : "上报";
  $("inputStatus").textContent =
    (display.r59 || display.renderTransfer ? "external-bus8 · " : "") +
    "无支援输入缺测 · 未产生策略闭环频率";
  $("peak").hidden = $("statistics").hidden = !data.trace;
  setNadir(data);
  $("error").textContent = "";
  $("source").textContent = label;
  $("scrub").max = (frames.trace ?? frames).length - 1;
  board.set([
    { slot: 0, frames: data, label: runLabel(filename, data, 0), display },
  ]);
  select(selected);
}
function setNadir(data) {
  $("nadir").hidden = !Number.isFinite(data.trace?.[0]?.[1]);
  if (!$("nadir").hidden) {
    const low = data.trace.reduce(
      (best, row, i) => (row[1] < data.trace[best][1] ? i : best),
      0,
    );
    const [time, hz] = data.trace[low];
    $("nadir").textContent =
      (isDeviceProtocol(data.meta.protocol)
        ? "窗口输入"
        : data.meta.matrix
          ? "输入"
          : "") + `最低 ${fmt(hz, 6)} Hz · ${fmt(time)} s`;
    $("nadir").onclick = () => seekSample(low);
  } else $("nadir").onclick = null;
}
$("inputLoad").onclick = () => $("inputFile").click();
$("inputFile").onchange = async (e) => {
  const data = frames,
    file = e.target.files[0];
  e.target.value = "";
  if (!file || !data.meta?.matrix) return;
  pause();
  try {
    const trace = await readInput(file, data);
    if (frames !== data) return;
    for (const run of board.runs.slice(1)) {
      if (
        run.frames.trace.some(
          ([, hz], i) =>
            Number.isFinite(hz) && Math.abs(hz - trace[i][1]) > 1e-8,
        )
      )
        throw Error("外部频率与对照轨迹不一致");
    }
    data.trace = trace;
    inputFiles.set(data, file);
    $("inputStatus").textContent =
      (display.r59 || display.renderTransfer ? "external-bus8 · " : "") +
      file.name +
      " · 无支援输入，仅供对照，来源未核验" +
      (data.meta.protocol === "r510" ? " · 未核验输入指纹" : "");
    $("error").textContent = "";
    setNadir(data);
    plots = null;
    update();
  } catch (err) {
    if (frames === data)
      $("error").textContent = "输入导入失败，保留原状态。" + err.message;
  }
};
$("load").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  pause();
  $("load").disabled = $("reset").disabled = true;
  try {
    await loadExperiment(file);
  } catch (err) {
    $("error").textContent = "导入失败，保留原轨迹。" + err.message;
  } finally {
    e.target.value = "";
    $("load").disabled = $("reset").disabled = false;
  }
};
$("reset").onclick = () => install(demo(), "合成演示 · 未求解", 8);
$("csv").onclick = () => {
  const r59 = isDeviceProtocol(frames.meta?.protocol);
  const metered = frames.meta?.protocol === "r57" || r59;
  const r56 = !metered && frames.meta?.source === "external-bus8";
  const rows = [
    (frames.meta?.matrix
      ? "source,execution_s,input_sample_s,no_support_input_hz,station,allocation_kw,pcc_delta_kw,"
      : "source,write_s,sample_s,hz,station,request_kw,pcc_delta_kw,") +
      (frames.meta
        ? "directional_gap_kw,battery_kw,pv_kw,pv_delta_kw,residual_kw,soc_after"
        : "positive_gap_kw,battery_kw,pv_kw") +
      (r59
        ? ",issued_s,receive_s,system_request_kw,offer_kw,pcc_delta_mvar,q_used,input_source,policy,plan,loss_mw,tap_request,tap_ops,cap_request,cap_ops,rejected,raw_violation,vmin,vmax"
        : metered
          ? ",issued_s,receive_s,system_request_kw,offer_kw,pcc_delta_mvar,q_used,input_source,policy,contract_base_mw,order_delta_mw,battery_set_mw,pv_delta_set_mw"
          : r56
            ? ",issued_s,receive_s,system_request_kw,offer_kw,pcc_delta_mvar,q_used,input_source,policy,transfer_action,contract_base_mw,order_delta_mw,mode,battery_target_mw,pv_target_mw"
            : frames.meta?.matrix
              ? ",issued_s,receive_s,system_request_kw,offer_kw,bid_bit,pcc_delta_mvar,q_used"
              : ""),
  ];
  for (const [slot, f] of frames.entries())
    f.sites.forEach((s, i) =>
      rows.push(
        [
          '"' + source.replaceAll('"', '""') + '"',
          f.t,
          ...(frames.meta?.matrix
            ? frames.trace[slot * 5][1] == null
              ? [null, null]
              : frames.trace[slot * 5]
            : [f.sampleTime, f.hz]),
          stations[i],
          s.request,
          s.delivered,
          display.shortfall(s),
          s.battery,
          s.pv,
          ...(frames.meta
            ? [s.pvDelta, s.request === 0 ? s.delivered : 0, s.soc]
            : []),
          ...(frames.meta?.matrix
            ? [
                f.issued,
                f.receive,
                f.systemRequest,
                s.offer,
                ...(r56 || metered ? [] : [s.bid]),
                s.raw.delivered_mvar,
                s.raw.q_used,
                ...(r59
                  ? [
                      frames.meta.source,
                      frames.meta.arm,
                      frames.meta.plan,
                      s.raw.loss_mw,
                      s.raw.tap_request,
                      s.raw.tap_ops,
                      s.raw.cap_name ? s.raw.cap_request : null,
                      s.raw.cap_name ? s.raw.cap_ops : null,
                      s.raw.rejected,
                      s.raw.raw_violation,
                      s.raw.vmin,
                      s.raw.vmax,
                    ]
                  : metered
                    ? [
                        frames.meta.source,
                        frames.meta.arm,
                        s.baseMW,
                        s.shiftMW,
                        s.raw.battery_mw,
                        s.raw.pv_delta_mw,
                      ]
                    : r56
                      ? [
                          frames.meta.source,
                          frames.meta.arm,
                          f.transfer?.action,
                          s.baseMW,
                          s.shiftMW,
                          s.raw.mode,
                          s.raw.battery_target_mw,
                          s.raw.pv_target_mw,
                        ]
                      : []),
              ]
            : []),
        ].join(","),
      ),
    );
  downloadCsv(rows, "PowerZoo-" + source);
};
$("unitCsv").onclick = () => {
  if (!display.deviceLevel) return;
  const fields = [
    "id",
    "bus",
    "kind",
    "agent_id",
    "active",
    "target_mw",
    "p_mw",
    "q_mvar",
    "terminal_p_mw",
    "terminal_q_mvar",
    "meter_source",
    "soc",
    "available_mw",
    "ramp_mw_s",
    "ramp_limited",
  ];
  if (display.r59)
    fields.push("target_mvar", "cap_mw", "next_lower_mw", "next_upper_mw");
  const phases = ["A", "B", "C", "AB", "BC", "CA"];
  const rows = [
    [
      "execution_s",
      "station",
      ...fields.map((k) => (["p_mw", "q_mvar"].includes(k) ? "set_" + k : k)),
      ...phases.map((ph) => "voltage_" + ph + "_pu"),
      "control_source",
    ].join(","),
  ];
  const cell = (v) =>
    typeof v === "string"
      ? '"' + (/^[=+@\-\s]/.test(v) ? "'" : "") + v.replaceAll('"', '""') + '"'
      : v;
  for (const f of frames)
    f.sites.forEach((site, i) => {
      for (const u of site.devices)
        rows.push(
          [
            f.t,
            stations[i],
            ...fields.map((k) => cell(u[k])),
            ...phases.map((ph) => cell(u.voltage_pu?.[ph])),
            u.agent_id === null ? "rule" : u.agent_id ? "agent" : "missing",
          ].join(","),
        );
    });
  downloadCsv(rows, "PowerZoo-devices-" + source);
};
function downloadCsv(rows, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\uFEFF" + rows.join("\r\n")], {
      type: "text/csv;charset=utf-8",
    }),
  );
  a.download = name + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const catalogSnapshot = createCatalog($("catalogBody"), loadExperiment);
function saveLayout() {
  const weather = zones.snapshot();
  const runs = board.runs.map((r) => ({
    slot: r.slot,
    trace: traceFiles.get(r.frames),
    frequency: inputFiles.get(r.frames),
    decisions: decisionFile(r.frames),
    feeder: feederFile(r.frames),
    ...(r.slot === 0
      ? {
          weather: weather.file,
          example: weather.example,
          grid: gridView.file(),
        }
      : {}),
  }));
  return packLayout(runs, {
    sample,
    pair: differences.selection(),
    decision: runs[$("traceRun").selectedIndex].slot,
    view: {
      network: inside
        ? stations[selected]
        : transmission
          ? "IEEE9"
          : "overview",
      device: inside ? panel.selection() : null,
      plot: renderPair.selection(),
      asset: $("asset").value,
      generator: $("genMetric").value,
      weatherMetric: weather.metric,
      preview: weather.manual,
    },
  });
}
async function restoreLayout(doc) {
  const catalog = catalogSnapshot(),
    prior = board.runs,
    gridRev = gridView.revision(),
    zoneRev = zones.revision(),
    ticket = ++revision;
  pause();
  const files = await resolveLayout(doc, catalog, exampleWeather);
  const { grid, weather } = files[0];
  const gridInput = grid ? await readGridFile(grid) : null;
  const weatherInput = weather
    ? await readWeatherFile(
        weather,
        !!doc.runs.find((r) => r.slot === 0).weather.example,
      )
    : null;
  const { asset, generator, weatherMetric, preview = null } = doc.view ?? {};
  validatePreview(weatherInput, preview);
  for (const [id, v] of [
    ["asset", asset],
    ["genMetric", generator],
    ["zoneMetric", weatherMetric],
  ]) {
    if (v !== undefined && ![...$(id).options].some((o) => o.value === v))
      throw Error("配置的主网元件或曲线指标无效");
  }
  const prepared = [];
  for (const { slot, file, csv, decisions, feeder } of files) {
    const data = await readExperiment(file, csv);
    if (csv && !data.meta?.matrix) throw Error("此轨迹不接受外部频率文件");
    for (const peer of prepared) {
      const reason = incompatibility(peer.data, data);
      if (reason) throw Error(reason);
    }
    try {
      if (decisions) await bindDecisionFile(decisions, data, traceDigest);
      if (feeder) await bindFeederFile(feeder, data);
    } catch (err) {
      throw Error(
        String.fromCharCode(65 + slot) + " 屏附件校验失败 · " + err.message,
      );
    }
    prepared.push({ data, slot, file, csv });
  }
  const [{ data, file, csv }, ...others] = prepared;
  const { network, device, plot } = doc.view ?? {};
  const station = stations.indexOf(network);
  if (
    !["overview", "IEEE9", ...stations].includes(network) ||
    doc.sample >= (data.trace ?? data).length
  )
    throw Error("地图或采样位置无效");
  const frame = data.trace
    ? data[holdIndex(data, data.trace[doc.sample][0])]
    : data[doc.sample];
  if (
    station >= 0
      ? !hasFeederDevice(network, frame.sites[station], device)
      : device !== null
  )
    throw Error("所选设备不在对应配网");
  if (
    !catalog.current() ||
    ticket !== revision ||
    prior !== board.runs ||
    gridRev !== gridView.revision() ||
    zoneRev !== zones.revision()
  )
    throw Error("目录或回放已切换");
  const peers = others.map((r) => makePeer(r.file, r.data, r.slot));
  install(data, "配置回放 · " + file.name, 0, file.name);
  if (csv)
    $("inputStatus").textContent =
      csv.name + " · 无支援外部输入，仅供对照 · 与配置指纹一致";
  if (asset) gridView.choose(asset);
  if (generator) $("genMetric").value = generator;
  if (weatherMetric) $("zoneMetric").value = weatherMetric;
  if (gridInput) gridView.reset(gridInput);
  if (weatherInput) zones.reset(false, weatherInput, preview);
  if (peers.length) board.set([board.runs[0], ...peers]);
  history.replaceState(
    null,
    "",
    network === "overview" ? location.pathname : "#" + network,
  );
  route();
  $("traceRun").selectedIndex = board.runs.findIndex(
    (r) => r.slot === doc.decision,
  );
  seekSample(doc.sample);
  if (device !== null) {
    panel.pick(device);
    update();
  }
  if (doc.pair) differences.choose(doc.pair);
  if (plot) renderPair.selectMetric(plot.metric, plot.range);
}
layoutControls($("layoutControls"), saveLayout, restoreLayout);
$("showCatalog").onclick = () => {
  $("catalog").open = true;
  $("catalog").scrollIntoView({ block: "start" });
};
$("showDecisions").onclick = () =>
  $("decisionSection").scrollIntoView({ block: "start" });
const zones = zonePanel(update);
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
$("signals").onclick = () => {
  display.signals = !display.signals;
  $("signals").setAttribute("aria-pressed", String(display.signals));
  update();
};
$("particles").onclick = () => {
  display.particles = !display.particles;
  $("particles").setAttribute("aria-pressed", String(display.particles));
  update();
};
$("reset").click();
route();
window.addEventListener("resize", () => {
  plots = null;
  update();
});
let last = 0;
function animate(t) {
  if (!inside && !reduced.matches && t - last > 50) {
    if (transmission) gridView.paint(t / 1000);
    else draw(canvas, selected, enter, t / 1000, frames[index], display);
    board.animate(t / 1000);
    last = t;
  }
  if (!reduced.matches) requestAnimationFrame(animate);
}
reduced.onchange = () => {
  update();
  if (!reduced.matches) requestAnimationFrame(animate);
};
if (!reduced.matches) requestAnimationFrame(animate);
