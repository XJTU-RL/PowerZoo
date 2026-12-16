import { isDeviceProtocol, hasTerminal } from "./feeder-protocol.js";
import { flowControls, feederFlow } from "./feeder-flow.js";
import { switchState } from "./mechanical.js";
import { createUnitSeries, unitKey, preferenceLabel } from "./unit-series.js";
import { createView } from "./feeder-view.js";
import { catalogs } from "./feeder-catalog.js";
import { stations, storageState } from "./holds.js";
import { names } from "./scene.js";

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
      "储能设备 · " +
      storageState(actual?.battery_kw?.[index]) +
      " · 实发 " +
      unit(actual?.battery_kw?.[index], "kW") +
      " · 末端 SOC " +
      pct(actual?.soc_after?.[index])
    );
  }
  if (d.kind === "PVSystem")
    return "光伏设备 · 含基态实发 " + unit(actual?.pv_kw, "kW");
  return "轨迹未提供此设备的独立量测";
}
// 同类馈线聚合单元只借用接线目录中的母线，绝不套用旧单机位置。
function unitCatalog(base, units) {
  if (!units) return base;
  const catalog = Object.fromEntries(
    Object.entries(base).filter(
      ([, d]) => d.kind !== "Storage" && d.kind !== "PVSystem",
    ),
  );
  for (const [id, u] of units) {
    const parent = "Bus." + u.bus;
    catalog[id] = {
      kind: u.kind === "battery" ? "Storage" : "PVSystem",
      parents: [parent],
      unplaced: base[parent]?.kind !== "Bus",
    };
  }
  return catalog;
}

export function hasFeederDevice(network, site, id) {
  if (!site || !Object.hasOwn(catalogs, network) || typeof id !== "string")
    return false;
  const units = site.devices
    ? new Map(site.devices.map((d) => ["Unit." + d.id, d]))
    : null;
  return Object.hasOwn(unitCatalog(catalogs[network], units), id);
}

// 合并视图以端口读回绘曲线，原始执行设定另存；两者不得互相补缺。
export function unitSample(row, t, protocol) {
  if (!row) return { t };
  if (!hasTerminal(protocol)) return { ...row, t };
  return {
    ...row,
    t,
    set_p_mw: row.p_mw,
    set_q_mvar: row.q_mvar,
    p_mw: row.terminal_p_mw ?? null,
    q_mvar: row.terminal_q_mvar ?? null,
    controller: isDeviceProtocol(protocol)
      ? "设备策略（未记录独立 ID）"
      : row.agent_id === null
        ? "规则执行"
        : (row.agent_id ?? "控制者缺测"),
  };
}

function unitReading(u, compact = false) {
  const fields = [
    (Object.hasOwn(u, "set_p_mw") ? "端口 P " : "P ") + unit(u.p_mw, "MW", 4),
    "Q " + unit(u.q_mvar, "Mvar", 5),
  ];
  if (!compact) {
    fields.push("额定 " + unit(u.rated_mw, "MW", 4));
    if (u.kind === "battery")
      fields.push(
        storageState(Number.isFinite(u.p_mw) ? u.p_mw * 1000 : null),
        "SOC " + pct(u.soc),
        "额定能量 " + unit(u.energy_mwh, "MWh", 3),
      );
    else fields.push("光伏有功含基态", "可用 " + unit(u.available_mw, "MW", 4));
    fields.push(
      "爬坡上限 " + unit(u.ramp_mw_s, "MW/s", 3),
      u.ramp_limited == null
        ? "指令限坡标记缺测"
        : u.ramp_limited
          ? "指令变化超爬坡上限"
          : "指令变化未超爬坡上限",
    );
  }
  return fields.join(" · ");
}

export function feederPanel(
  seek,
  {
    lookup = document.getElementById.bind(document),
    onSelect = () => {},
    onCamera,
    onHeat = () => {},
    peer = false,
  } = {},
) {
  const $ = lookup;
  const renderUnit = createUnitSeries($("unitSeries"), seek);
  let frames, frameIndex, series, seriesKey;
  let mechanical = new Map();
  function controller(id = chosen) {
    if (isDeviceProtocol(frames?.meta?.protocol))
      return mechanical.has(id) ? "机械控制" : "设备策略";
    if (frames?.meta?.protocol === "r57") {
      const u = units?.get(id);
      return preferenceLabel(u);
    }
    if (frames?.meta?.source === "external-bus8") return network + " 站级策略";
    if (frames?.meta?.matrix) return network + " 固定执行器";
    return "未提供";
  }
  function historyForDevice() {
    const desc = devices[chosen];
    if (!["Storage", "PVSystem"].includes(desc?.kind)) return null;
    const u = units?.get(chosen),
      id = u?.id ?? chosen;
    const bus = u?.bus ?? desc.parents?.[0]?.replace(/^Bus\./, "");
    const key = unitKey(network, id);
    if (seriesKey === key && series?.bus === bus) return series;
    const siteIndex = stations.indexOf(network),
      kind = desc.kind === "Storage" ? "battery" : "pv";
    const singlePV =
      Object.values(devices).filter((d) => d.kind === "PVSystem").length === 1;
    const samples = frames.map((f) => {
      if (u) {
        const row = f.sites[siteIndex]?.devices?.find(
          (d) => d.id === id && d.bus === bus && d.kind === kind,
        );
        return unitSample(row, f.t, frames.meta?.protocol);
      }
      if (f.aggregate || f.synthetic) return { t: f.t };
      const actual = f.actual?.[network];
      const j = batteryIndex(chosen);
      const p =
        kind === "battery"
          ? actual?.battery_kw?.[j]
          : singlePV
            ? actual?.pv_kw
            : null;
      return {
        t: f.t,
        p_mw: Number.isFinite(p) ? p / 1000 : null,
        soc: kind === "battery" ? actual?.soc_after?.[j] : null,
      };
    });
    seriesKey = key;
    series = {
      station: network,
      id,
      bus,
      kind,
      protocol: frames.meta?.protocol,
      controller: frames.meta?.protocol === "r57" ? null : controller(),
      timeUnit: "s",
      samples,
      source: frames[0].synthetic ? "synthetic" : "simulation",
      roleLabel: u
        ? "同类馈线聚合单元"
        : frames[0].aggregate || frames[0].synthetic
          ? "接线示意 · 无设备级量测"
          : "设备",
    };
    return series;
  }
  let units, signature;
  let network, devices, chosen, actual, aggregate, power;
  const view = createView(
    $("feeder"),
    (id, focus = false) => pick(id, focus),
    onCamera,
  );
  let electrical;
  const layers = flowControls($, () => {
    if (lastFrame) {
      refreshMap();
      detail();
    }
  });
  let weather, weatherTime;
  let heatEnabled = true;
  const heat = $("heat");
  heat.onclick = () => {
    heatEnabled = !heatEnabled;
    refreshMap();
    onHeat();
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
    if (hasTerminal(frames?.meta?.protocol)) {
      for (const u of units.values()) {
        const id = "Bus." + u.bus;
        for (const v of Object.values(u.voltage_pu ?? {})) {
          if (
            Number.isFinite(v) &&
            (!levels.has(id) || Math.abs(v - 1) > Math.abs(levels.get(id) - 1))
          )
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
    const site = lastFrame.sites[stations.indexOf(network)];
    const stationOnly = !!aggregate || !actual;
    const side = layers(frames, lastFrame, network);
    electrical = feederFlow(devices, units, actual, stationOnly, side);
    const [p, q] = Array.isArray(actual?.pcc) ? actual.pcc : [];
    const powerText = (v, reactive = false) =>
      Number.isFinite(v)
        ? power(v) +
          (aggregate
            ? reactive
              ? " Mvar"
              : " MW"
            : reactive
              ? " kvar"
              : " kW")
        : "缺测";
    const meter = units
      ? hasTerminal(frames.meta?.protocol)
        ? "设备端口读回"
        : "设备执行设定"
      : lastFrame.synthetic
        ? "合成演示 · 未求解"
        : aggregate
          ? "代表馈线示意"
          : "设备回放";
    $("flowHud").hidden = !side.values;
    $("flowHud").textContent = [
      Number.isFinite(p)
        ? "PCC " +
          (p > 0 ? "进口 → " : p < 0 ? "反送 ← " : "净交换 ") +
          powerText(Math.abs(p))
        : "PCC 实交 ΔP " + powerText(site.delivered),
      Number.isFinite(p) ? "Q " + powerText(q, true) : "绝对潮流缺测",
      Number.isFinite(p) ? "实交 ΔP " + powerText(site.delivered) : "",
      "储能 " + powerText(site.battery),
      "光伏 " + powerText(site.pv),
      Number.isFinite(site.raw?.loss_mw)
        ? "网损 " + unit(site.raw.loss_mw, "MW", 3)
        : Number.isFinite(actual?.max_loading)
          ? "最高负载 " + pct(actual.max_loading)
          : "",
    ]
      .filter(Boolean)
      .join("\n");
    $("branchLegend").textContent =
      meter +
      " · 储能百分比为 SOC · " +
      (electrical.branches
        ? electrical.branches + " 条支路有端口量测"
        : "支路 P/Q 缺测") +
      " · 箭头沿有功方向，零值、缺测和断开不画箭头。";
    view.update({
      ...telemetry(site, stationOnly),
      ...electrical,
      time: lastFrame.t,
      voltages: visible ? levels : null,
      weather,
      weatherTime,
    });
  }
  function connectionReading(id) {
    if (!hasTerminal(frames.meta?.protocol) || devices[id].kind !== "Bus")
      return null;
    const unitAtBus = [...units.values()].find(
      (u) => "Bus." + u.bus === id && u.voltage_pu,
    );
    if (!unitAtBus) return "未提供该母线量测";
    return (
      Object.entries(unitAtBus.voltage_pu)
        .map(([ph, v]) => ph + " " + unit(v, "pu", 5))
        .join(" · ") || "接入电压缺测"
    );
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
      controller: (id) => {
        const u = units?.get(id);
        if (frames.meta?.protocol === "r57" && u?.agent_id)
          return (
            (u.active === true
              ? "可选 "
              : u.active === false
                ? "无可选 "
                : "缺测 ") + u.agent_id
          );
        return controller(id) === "未提供" ? "控制者未提供" : controller(id);
      },
      detail: (id) =>
        electrical.extra.get(id) ??
        (stationOnly && ["Line", "Transformer"].includes(devices[id].kind)
          ? "支路 P/Q 缺测"
          : units?.has(id)
            ? unitReading(units.get(id), true)
            : !stationOnly && actual
              ? measurements(id, devices[id], network, actual)
              : (connectionReading(id) ?? demoReading(id))),
      role(id) {
        if (mechanical.has(id)) {
          const kind = mechanical.get(id);
          const status = switchState(site.raw, kind);
          const equipment = kind === "tap" ? "调压组" : "电容组";
          return [
            equipment + " · " + status.split(" · ").slice(1).join(" · "),
            "#644697",
          ];
        }
        const u = units?.get(id);
        const battery = devices[id].kind === "Storage";
        const type = battery ? "储能" : "光伏";
        const name = u?.id ?? id.split(".").slice(1).join(".");
        const kw = electrical.rows.get(id)?.injection;
        const color = battery
          ? ({ 充电: "#2369ac", 放电: "#007969" }[storageState(kw)] ??
            "#576a7a")
          : "#a95408";
        return [type + " " + name + " · " + format(kw), color];
      },
    };
  }
  let lastFrame;
  function detail() {
    if (peer) return;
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
    if (units?.has(chosen)) {
      const u = units.get(chosen);
      title.textContent =
        (u.kind === "pv" ? "光伏" : "储能") + "聚合单元 · " + u.id;
      terminals.textContent =
        "接入母线 " + u.bus + (d.unplaced ? " · 目录缺少此母线，未定位" : "");
      if (frames?.meta?.protocol === "r57")
        terminals.textContent += " · " + controller();
      reading.textContent = unitReading(u);
    } else if (mechanical.has(chosen)) {
      reading.textContent = switchState(
        lastFrame.sites[stations.indexOf(network)].raw,
        mechanical.get(chosen),
      );
    } else if (
      (units || aggregate || !actual) &&
      ["Line", "Transformer"].includes(d.kind)
    ) {
      reading.textContent = "此拍缺少支路 P/Q，不能用站级实交推算。";
    } else if (units) {
      reading.textContent =
        connectionReading(chosen) ?? "接线示意 · 此元件无独立量测";
    } else if (aggregate) {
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
    if (electrical?.extra.has(chosen)) {
      const extra = electrical.extra.get(chosen);
      if (
        devices[chosen].kind === "Bus" ||
        (!aggregate && actual && !electrical.rows.has(chosen))
      )
        reading.textContent += " · " + extra;
      else reading.textContent = extra;
    }
    $("detail").replaceChildren(title, terminals, reading);
    renderUnit(historyForDevice(), frameIndex);
  }
  function pick(id, focus, notify = true) {
    if (!devices[id]) return;
    chosen = id;
    if (focus) view.focus(id);
    else view.select(id);
    detail();
    if (notify) onSelect(id, focus);
    for (const b of $("devices").children)
      b.setAttribute("aria-pressed", String(b.dataset.key === id));
  }
  function list() {
    if (peer) return;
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
    if (network !== name) chosen = null;
    network = name;
    units = signature = seriesKey = null;
  }
  function configure(name, site) {
    devices = unitCatalog(catalogs[name], units);
    mechanical = new Map();
    if (isDeviceProtocol(frames.meta?.protocol)) {
      const keys = Object.keys(devices);
      const register = (kind, prefix, names) => {
        let marker = false;
        for (const label of names) {
          const id = keys.find(
            (k) =>
              k.toLowerCase() === (prefix + "." + label.trim()).toLowerCase(),
          );
          if (!id) continue;
          mechanical.set(id, kind);
          if (!marker) {
            devices[id] = { ...devices[id], groupMarker: true };
            marker = true;
          }
        }
      };
      register("tap", "RegControl", site.raw.tap_name?.split(",") ?? []);
      register(
        "cap",
        "Capacitor",
        site.raw.cap_name ? [site.raw.cap_name] : [],
      );
    }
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
        (units ? " 组" : " 台");
      b.onclick = () => {
        $("search").value = "";
        $("kind").value = kind;
        list();
        const first = $("devices").firstElementChild;
        if (first) first.click();
      };
      $("shortcut").append(b);
    }
    chosen = Object.hasOwn(devices, chosen)
      ? chosen
      : (entries.find(([, d]) => d.kind === "Storage")?.[0] ?? entries[0][0]);
    electrical = null;
    view.open(name, devices);
    view.select(chosen);
    list();
  }
  return {
    open,
    heatEnabled: () => heatEnabled,
    syncHeat: (value) => {
      if (value !== heatEnabled) {
        heatEnabled = value;
        lastFrame = null;
      }
    },
    selection: () => chosen,
    unitId: () => units?.get(chosen)?.id ?? null,
    locateUnit(id) {
      const key = "Unit." + id;
      if (!units?.has(key)) return;
      $("search").value = $("kind").value = "";
      list();
      pick(key, true);
    },
    pick: (id, focus = false) => pick(id, focus, false),
    camera: view.camera,
    snapshot: view.snapshot,
    destroy: view.destroy,
    close: () => {
      view.close();
      renderUnit(null);
      series = frames = null;
    },
    update: (f, formatPower, sample, time, timeline, index) => {
      if (frames !== timeline) {
        seriesKey = null;
        frames = timeline;
      }
      frameIndex = index;
      if (
        f === lastFrame &&
        ((!weather && !sample) || (weather === sample && weatherTime === time))
      )
        return;
      const rows = f.sites[stations.indexOf(network)].devices;
      units = rows
        ? new Map(
            rows.map((u) => [
              "Unit." + u.id,
              unitSample(u, f.t, frames.meta?.protocol),
            ]),
          )
        : null;
      const next = rows
        ? JSON.stringify(
            rows
              .map(({ id, bus, kind }) => [id, bus, kind])
              .sort((a, b) => a[0].localeCompare(b[0])),
          )
        : "legacy";
      const site = f.sites[stations.indexOf(network)];
      const layoutKey = JSON.stringify([
        next,
        frames.meta?.protocol,
        site.raw?.tap_name,
        site.raw?.cap_name,
      ]);
      if (signature !== layoutKey) {
        signature = layoutKey;
        configure(network, site);
      }
      weather = sample;
      weatherTime = time;
      lastFrame = f;
      power = formatPower;
      $("network").textContent =
        network +
        (units ? " · 聚合单元" : f.aggregate ? " 代表馈线示意" : " 沙盘");
      actual = f.actual?.[network];
      aggregate = f.aggregate ? f.sites[stations.indexOf(network)] : null;
      refreshMap();
      detail();
    },
  };
}
