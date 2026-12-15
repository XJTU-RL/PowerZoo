import { createView } from "./feeder-view.js";
import { catalogs } from "./feeder-catalog.js";
import { stations, storageState } from "./holds.js";
import { names } from "./scene.js";

const $ = (id) => document.getElementById(id);
const unit = (v, s, n = 2) =>
  Number.isFinite(v) ? Number(v.toFixed(n)).toFixed(n) + " " + s : "缺测";
const pct = (v) => (Number.isFinite(v) ? unit(v * 100, "%") : "缺测");
const label = (k) => (k === "Generator" ? "占位机组" : (names[k] ?? k));
const batteryIndex = (key) => Number(key.match(/(?:batt|lfc)(\d+)$/i)?.[1]) - 1;
function busPhases(id, network, actual) {
  const phases = network === "IEEE37" ? ["AB", "BC", "CA"] : ["A", "B", "C"];
  const bus = id.toLowerCase().slice(4);
  return phases
    .map((ph, i) => [ph, actual?.voltage?.[bus + "." + (i + 1)]])
    .filter(([, v]) => Number.isFinite(v));
}

function measurements(id, d, network, actual) {
  const key = id.toLowerCase();
  const load = actual?.thermal_coverage?.loading_pu;
  if (d.kind === "Bus") {
    return (
      busPhases(id, network, actual)
        .map(([ph, v]) => ph + " " + unit(v, "pu", 4))
        .join(" · ") || "母线电压缺测"
    );
  }
  if (d.kind === "Line") return "负载率 " + pct(load?.[key]);
  if (d.kind === "Transformer")
    return (
      Object.keys(load ?? {})
        .filter((k) => k.startsWith(key + ":"))
        .map((k) => "绕组 " + k.split(":")[1] + " " + pct(load[k]))
        .join(" · ") || "绕组负载率缺测"
    );
  if (d.kind === "Storage") {
    // case_a.json 与 heterogeneous_feeders.py 按设备编号从 1 起依次记录。
    const index = batteryIndex(key);
    return (
      "储能智能体 · " +
      storageState(actual?.battery_kw?.[index]) +
      " · 实发 " +
      unit(actual?.battery_kw?.[index], "kW") +
      " · 末端 SOC " +
      pct(actual?.soc_after?.[index])
    );
  }
  if (d.kind === "PVSystem")
    return "光伏智能体 · 含基态实发 " + unit(actual?.pv_kw, "kW");
  return "轨迹未提供此设备的独立量测";
}
export function feederPanel() {
  let network, devices, chosen, actual, aggregate, power;
  const view = createView($("feeder"), (id) => pick(id, false));
  let weather, weatherTime;
  let heatEnabled = true;
  const heat = $("heat");
  heat.onclick = () => {
    heatEnabled = !heatEnabled;
    refreshMap();
  };
  function refreshMap() {
    const levels = new Map();
    if (!aggregate && (actual?.voltage || lastFrame.demoVoltage)) {
      for (const [id, d] of Object.entries(devices)) {
        if (d.kind !== "Bus") continue;
        if (lastFrame.demoVoltage) {
          const pu = lastFrame.demoVoltage(network, id.slice(4));
          if (Number.isFinite(pu)) levels.set(id, pu);
          continue;
        }
        for (const [, v] of busPhases(id, network, actual)) {
          if (!levels.has(id) || Math.abs(v - 1) > Math.abs(levels.get(id) - 1))
            levels.set(id, v);
        }
      }
    }
    heat.disabled = !levels.size;
    const visible = heatEnabled && !heat.disabled;
    heat.setAttribute("aria-pressed", String(visible));
    heat.title = heat.disabled
      ? "当前帧缺少母线电压"
      : "按偏离 1 pu 最大的有效相着色";
    $("heatLegend").hidden = !visible;
    view.update({
      ...telemetry(
        lastFrame.sites[stations.indexOf(network)],
        !!aggregate || !actual,
      ),
      voltages: visible ? levels : null,
      weather,
      weatherTime,
    });
  }
  function demoReading(id) {
    if (!lastFrame?.demoVoltage || devices[id].kind !== "Bus")
      return "无设备级量测";
    return (
      "合成电压示意 · " +
      unit(lastFrame.demoVoltage(network, id.slice(4)), "pu", 4)
    );
  }
  function telemetry(site, stationOnly) {
    const format = (kw) =>
      Number.isFinite(kw) ? power(kw) + (aggregate ? " MW" : " kW") : "缺测";
    return {
      loading: actual?.thermal_coverage?.loading_pu,
      detail: (id) =>
        !stationOnly && actual
          ? measurements(id, devices[id], network, actual)
          : demoReading(id),
      role(id) {
        const prefix = stationOnly ? "站级" : "";
        if (devices[id].kind === "Storage") {
          const kw = stationOnly
            ? site.battery
            : actual?.battery_kw?.[batteryIndex(id)];
          const state = storageState(kw);
          return [
            prefix + "储能" + state + " " + format(kw),
            {
              充电: "#2369ac",
              放电: "#007969",
              待机: "#576a7a",
              缺测: "#576a7a",
            }[state],
          ];
        }
        return [
          prefix + "光伏 " + format(stationOnly ? site.pv : actual?.pv_kw),
          "#ac5806",
        ];
      },
    };
  }
  let lastFrame;
  function detail() {
    const d = devices[chosen];
    if (!d) return;
    const title = document.createElement("b");
    title.textContent = label(d.kind) + " · " + chosen;
    const terminals = document.createElement("p");
    terminals.textContent =
      d.kind === "Bus"
        ? "相邻元件 " +
          Object.values(devices).filter((v) => v.parents?.includes(chosen))
            .length
        : "接入 " + (d.buses ?? d.parents ?? []).join(" → ");
    const reading = document.createElement("p");
    if (aggregate) {
      const mw = (n) => (Number.isFinite(n) ? power(n) + " MW" : "缺测");
      reading.textContent =
        "单机量测缺测 · 仅站级合计 · 储能 " +
        mw(aggregate.battery) +
        " · SOC " +
        pct(aggregate.soc) +
        " · 光伏 " +
        mw(aggregate.pv) +
        " · 增量 " +
        mw(aggregate.pvDelta);
    } else
      reading.textContent = actual
        ? measurements(chosen, d, network, actual)
        : demoReading(chosen);
    $("detail").replaceChildren(title, terminals, reading);
  }
  function pick(id, focus) {
    if (!devices[id]) return;
    chosen = id;
    if (focus) view.focus(id);
    detail();
    for (const b of $("devices").children)
      b.setAttribute("aria-pressed", String(b.dataset.key === id));
  }
  function list() {
    const q = $("search").value.trim().toLowerCase();
    $("devices").replaceChildren();
    for (const [id, d] of Object.entries(devices)) {
      if ($("kind").value && d.kind !== $("kind").value) continue;
      const buses = (d.parents ?? []).join(" → ");
      if (![id, label(d.kind), buses].join(" ").toLowerCase().includes(q))
        continue;
      const b = document.createElement("button");
      b.dataset.key = id;
      b.textContent = label(d.kind) + " · " + id;
      if (buses) {
        const span = document.createElement("span");
        span.textContent = buses;
        b.append(span);
      }
      b.onclick = () => pick(id, true);
      b.setAttribute("aria-pressed", String(id === chosen));
      $("devices").append(b);
    }
    if (!$("devices").childElementCount)
      $("devices").textContent = "没有匹配的设备";
  }
  $("kind").onchange = list;
  $("search").oninput = list;
  $("minus").onclick = () => view.zoom(0.8);
  $("plus").onclick = () => view.zoom(1.25);
  $("fit").onclick = () => view.fit();
  function open(name) {
    lastFrame = actual = aggregate = null;
    network = name;
    devices = catalogs[name];
    $("network").textContent = name + " 沙盘";
    const entries = Object.entries(devices);
    const counts = {};
    for (const [, d] of entries) counts[d.kind] = (counts[d.kind] ?? 0) + 1;
    $("inventoryTitle").textContent =
      name +
      " · " +
      counts.Bus +
      " 母线 / " +
      (entries.length - counts.Bus) +
      " 元件";
    $("kind").replaceChildren(
      new Option("全部类型", ""),
      ...Object.entries(counts).map(
        ([kind, n]) => new Option(label(kind) + " " + n, kind),
      ),
    );
    $("search").value = "";
    $("shortcut").replaceChildren();
    for (const kind of ["Storage", "PVSystem"]) {
      const b = document.createElement("button");
      b.textContent =
        (kind === "Storage" ? "储能" : "光伏") +
        "位置 · " +
        (counts[kind] ?? 0) +
        " 台";
      b.onclick = () => {
        $("search").value = "";
        $("kind").value = kind;
        list();
        const first = $("devices").firstElementChild;
        if (first) first.click();
      };
      $("shortcut").append(b);
    }
    chosen =
      entries.find(([, d]) => d.kind === "Storage")?.[0] ?? entries[0][0];
    view.open(name, devices);
    list();
  }
  return {
    open,
    close: () => view.close(),
    update: (f, formatPower, sample = null, time = 0) => {
      if (
        f === lastFrame &&
        ((!weather && !sample) || (weather === sample && weatherTime === time))
      )
        return;
      weather = sample;
      weatherTime = time;
      lastFrame = f;
      power = formatPower;
      $("network").textContent =
        network + (f.aggregate ? " 代表馈线示意" : " 沙盘");
      actual = f.actual?.[network];
      aggregate = f.aggregate ? f.sites[stations.indexOf(network)] : null;
      refreshMap();
      detail();
    },
  };
}
