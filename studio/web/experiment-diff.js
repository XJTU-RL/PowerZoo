import { feederProfile, hasTerminal } from "./feeder-protocol.js";
import { stations } from "./holds.js";

const valid = Number.isFinite;
const same = (x, y) =>
  x === y || (valid(x) && valid(y) && Math.abs(x - y) < 1e-8);
const mw = (v) => (valid(v) ? v / 1000 : null);
const diff = (a, b) => (valid(a) && valid(b) ? b - a : null);

// 数据源负责明确定义时间窗权重。仅在双侧均有值的区间统计。
export function pairedStats(a, b, weights) {
  if (a.length !== b.length || a.length !== weights.length)
    throw Error("配对长度不一致");
  let sumA = 0,
    sumB = 0,
    abs = 0,
    span = 0,
    window = 0,
    peak = null;
  for (let i = 0; i < a.length; i++) {
    const w = weights[i];
    if (!valid(w) || w < 0) throw Error("无效时长");
    window += w;
    const delta = diff(a[i], b[i]);
    if (w === 0 || delta == null) continue;
    sumA += a[i] * w;
    sumB += b[i] * w;
    abs += Math.abs(delta) * w;
    span += w;
    if (!peak || Math.abs(delta) > Math.abs(peak.delta))
      peak = { index: i, delta };
  }
  return {
    span,
    window,
    peak,
    meanA: span ? sumA / span : null,
    meanB: span ? sumB / span : null,
    delta: span ? (sumB - sumA) / span : null,
    mae: span ? abs / span : null,
  };
}

function deviceKey(u) {
  return JSON.stringify([u.id, u.bus, u.kind]);
}
function alignedSites(a, b) {
  if (a.length !== b.length) return false;
  return a.every((s, i) => {
    const left = s.devices ?? [],
      right = b[i].devices ?? [];
    if (left.length !== right.length) return false;
    const keys = new Set(left.map(deviceKey));
    return (
      keys.size === left.length &&
      new Set(left.map((d) => d.id)).size === left.length &&
      right.every((d) => keys.delete(deviceKey(d)))
    );
  });
}

export function incompatibility(a, b) {
  if (!a?.length || a.length !== b?.length) return "执行段数量不同";
  if (
    a.trace?.length !== b.trace?.length ||
    a.trace?.some(
      ([t], i) =>
        !valid(t) ||
        !same(t, b.trace[i][0]) ||
        (i > 0 &&
          (t <= a.trace[i - 1][0] || b.trace[i][0] <= b.trace[i - 1][0])),
    )
  )
    return "采样时间轴不一致";
  const l = a.meta,
    r = b.meta;
  if (
    l?.matrix &&
    r?.matrix &&
    a.trace?.some(
      ([, hz], i) =>
        valid(hz) && valid(b.trace[i][1]) && !same(hz, b.trace[i][1]),
    )
  )
    return "外部频率输入不同";
  if (!!l !== !!r || !!a[0].synthetic !== !!b[0].synthetic)
    return "轨迹类型不同";
  for (const key of [
    "protocol",
    "plan",
    "demand",
    "matrix",
    "source",
    "schema",
    "case",
    "step_mw",
    "contract_mw",
    "nominal_hz",
    "frequency_source",
    "duration_s",
    "measurement_s",
    "hold_s",
    "dispatch_s",
    "electrical_step_s",
    "uplink_s",
    "downlink_s",
    "deadband_hz",
    "gain_mw_per_hz",
  ]) {
    if (l?.[key] !== r?.[key]) return "工况或协议不同（" + key + "）";
  }
  const matched = feederProfile(l).matchedOrders;
  if (matched && (!Number.isSafeInteger(l.seed) || l.seed !== r.seed))
    return "同订单对照要求种子齐全且相同";
  for (const k of ["bus", "start_s", "stop_s"])
    if (l?.event?.[k] !== r?.event?.[k]) return "扰动窗口或位置不同";
  if (stations.some((s) => l?.feeder_copies?.[s] !== r?.feeder_copies?.[s]))
    return "代表馈线份数不同";
  for (let i = 0; i < a.length; i++) {
    const x = a[i],
      y = b[i];
    if (
      !valid(x.t) ||
      !valid(y.t) ||
      (i > 0 && (x.t <= a[i - 1].t || y.t <= b[i - 1].t))
    )
      return "执行时钟无效";
    if (
      !["t", "end", "device", "receive", "sampleTime"].every((k) =>
        same(x[k], y[k]),
      )
    )
      return "时间轴不一致";
    if (matched) {
      // 站间改派可能保持订单总量不变，必须逐站比较归一化后的 kW。
      for (const [j, name] of stations.entries()) {
        const left = x.sites?.[j]?.request,
          right = y.sites?.[j]?.request;
        if (!valid(left) || !valid(right) || left !== right)
          return name + " 执行 " + x.t + " s 的订单缺测或不同";
      }
    }
    if (!alignedSites(x.sites, y.sites))
      return "站点或设备编号、类型、接入母线不一致";
    if (l?.matrix && !same(x.decision?.request, y.decision?.request))
      return "固定输入的系统请求不同";
    if (
      !same(x.gridEvent?.kw, y.gridEvent?.kw) ||
      x.gridEvent?.bus !== y.gridEvent?.bus
    )
      return "扰动记录不同";
  }
  return "";
}

export function weight(frame, meta) {
  if (!meta) return 1;
  const { start_s, stop_s } = meta.event;
  if (meta.matrix)
    return frame.receive >= start_s && frame.receive < stop_s ? meta.hold_s : 0;
  return Math.max(0, Math.min(stop_s, frame.end) - Math.max(start_s, frame.t));
}

export function powerChannels(frames, selected, unitId) {
  const grid = selected === "grid",
    n = Number(selected);
  const channels = [];
  const add = (label, read, unit = "MW") =>
    channels.push({ label, unit, values: frames.map(read) });
  if (grid)
    add("三站实交", (f) =>
      f.sites.every((s) => valid(s.delivered))
        ? mw(f.sites.reduce((sum, s) => sum + s.delivered, 0))
        : null,
    );
  stations.forEach((name, j) => {
    if (!grid && j !== n) return;
    add(name + " 实交", (f) => mw(f.sites[j].delivered));
    add(name + " 分配", (f) => mw(f.sites[j].request));
    add(name + " 储能", (f) => mw(f.sites[j].battery));
    add(name + " 光伏", (f) => mw(f.sites[j].pv));
    if (feederProfile(frames.meta).operatingBounds)
      add(name + " 网损", (f) => f.sites[j].raw.loss_mw);
  });
  if (!grid) {
    const terminal = hasTerminal(frames.meta?.protocol);
    const ids = new Set();
    for (const f of frames)
      for (const u of f.sites[n].devices ?? []) ids.add(u.id);
    for (const id of ids) {
      const devices = frames.map((f) =>
        f.sites[n].devices?.find((d) => d.id === id),
      );
      const prefix = stations[n] + " / " + id;
      const measure = (field, label, unit) =>
        channels.push({
          label: prefix + " " + label,
          target: { station: stations[n], id, metric: label },
          unit,
          values: devices.map((u) => u?.[field] ?? null),
          focus: id === unitId,
        });
      measure(terminal ? "terminal_p_mw" : "p_mw", "P", "MW");
      measure(terminal ? "terminal_q_mvar" : "q_mvar", "Q", "Mvar");
      if (terminal) {
        measure("target_mw", "指令增量", "MW");
        measure("p_mw", "设定有功", "MW");
        measure("q_mvar", "设定无功", "Mvar");
      }
      if (feederProfile(frames.meta).operatingBounds)
        measure("target_mvar", "无功指令", "Mvar");
    }
  }
  return channels;
}

export function pairedRows(a, b, selected, unitId) {
  const error = incompatibility(a, b);
  if (error) throw Error(error);
  return matchChannels(a, b, selected, unitId);
}

function matchChannels(a, b, selected, unitId) {
  const weights = a.map((f) => weight(f, a.meta));
  const reference = new Map(
    powerChannels(a, selected, unitId).map((c) => [c.label, c.values]),
  );
  return powerChannels(b, selected, unitId).map((row) => {
    const left = reference.get(row.label);
    return { ...row, left, ...pairedStats(left, row.values, weights) };
  });
}

// 只按单一物理量排序，保留原始正负号与执行帧。相同峰值优先较早时刻。
export function rankDevices(rows, metric, index = null) {
  const ranked = [];
  for (const row of rows) {
    if (row.target?.metric !== metric) continue;
    const point =
      index == null
        ? row.peak
        : { index, delta: diff(row.left[index], row.values[index]) };
    if (!point || !valid(point.delta) || point.delta === 0) continue;
    ranked.push({ ...row.target, ...point, unit: row.unit });
  }
  return ranked.sort(
    (a, b) =>
      Math.abs(b.delta) - Math.abs(a.delta) ||
      a.index - b.index ||
      a.station.localeCompare(b.station) ||
      a.id.localeCompare(b.id),
  );
}

function deviceNavigator(root, locate, pause) {
  const box = document.createElement("div");
  box.className = "ed-jump";
  box.innerHTML =
    '<div class="ed-tools"><b>全网设备差异</b><select aria-label="设备差异指标"></select><select aria-label="差异时间范围"><option value="peak">窗口内各设备峰值</option><option value="now">当前执行帧</option></select><small>按绝对差列出前三项 · 点击定位设备和决策</small></div><div class="ed-leaders"></div>';
  root.querySelector(".ed-status").after(box);
  const [metric, mode] = box.querySelectorAll("select"),
    list = box.lastElementChild;
  // 按下时先暂停，防止鼠标释放前当前帧名次已变化。
  list.addEventListener("pointerdown", () => {
    if (mode.value === "now") pause();
  });
  list.addEventListener("focusin", () => {
    if (mode.value === "now") pause();
  });
  let left,
    right,
    rows = [],
    lastIndex,
    dirty = true;
  function paint(i) {
    const skip = !dirty && (mode.value === "peak" || i === lastIndex);
    lastIndex = i;
    if (box.hidden || skip) return;
    dirty = false;
    const ranked = rankDevices(
      rows,
      metric.value,
      mode.value === "peak" ? null : i,
    );
    list.replaceChildren();
    if (!ranked.length) {
      list.textContent = "没有可定位的非零差异。缺测项不参与排列。";
      return;
    }
    for (const item of ranked.slice(0, 3)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.station = item.station;
      btn.dataset.device = item.id;
      const name = document.createElement("b"),
        delta = document.createElement("span"),
        clock = document.createElement("small");
      name.textContent = item.station + " / " + item.id;
      delta.textContent = deltaText(item.delta) + " " + item.unit;
      const frame = left.frames[item.index];
      clock.textContent =
        "执行 " +
        frame.t +
        " s" +
        (valid(frame.receive) ? " · 到账 " + frame.receive + " s" : "");
      btn.append(name, delta, clock);
      btn.onclick = () => locate(item.index, item, right);
      list.append(btn);
    }
  }
  metric.onchange = mode.onchange = () => {
    dirty = true;
    paint(lastIndex);
  };
  return {
    paint,
    load(a, b) {
      if (a === left && b === right) return;
      left = a;
      right = b;
      dirty = true;
      rows =
        a && b
          ? stations.flatMap((_, i) =>
              matchChannels(a.frames, b.frames, String(i), null).filter(
                (row) => row.target,
              ),
            )
          : [];
      box.hidden = !rows.length;
      const old = metric.value;
      const names = {
        P: hasTerminal(a?.frames.meta?.protocol) ? "端口有功 P" : "执行有功 P",
        Q: hasTerminal(a?.frames.meta?.protocol) ? "端口无功 Q" : "执行无功 Q",
      };
      metric.replaceChildren(
        ...Array.from(
          new Set(rows.map((r) => r.target.metric)),
          (m) => new Option(names[m] ?? m, m),
        ),
      );
      if (rows.some((r) => r.target.metric === old)) metric.value = old;
    },
  };
}

export function csvCell(v) {
  if (typeof v === "number") return valid(v) ? v : "";
  if (v == null) return "";
  const text = String(v);
  return (
    '"' + (/^[=+@\s-]/.test(text) ? "'" : "") + text.replaceAll('"', '""') + '"'
  );
}
export function pairedCSV(rows, a, b) {
  const frames = a.frames,
    m = frames.meta;
  const csv = [
    "reference,comparison,metric,unit,start_s,stop_s,clock,paired_s,window_s,mean_a,mean_b,mean_b_minus_a,mean_abs_delta,peak_signed_delta,peak_execution_s,peak_receive_s",
  ];
  for (const r of rows) {
    const f = r.peak ? frames[r.peak.index] : null;
    csv.push(
      [
        a.label,
        b.label,
        r.label,
        r.unit,
        m?.event.start_s ?? frames[0].t,
        m?.event.stop_s ?? frames.at(-1).t + 1,
        m?.matrix ? "receive" : "write",
        r.span,
        r.window,
        r.meanA,
        r.meanB,
        r.delta,
        r.mae,
        r.peak?.delta,
        f?.t,
        f?.receive,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return "\uFEFF" + csv.join("\r\n");
}

const fmt = (x) => {
  if (!valid(x)) return "缺测";
  return x !== 0 && Math.abs(x) < 5e-7 ? x.toExponential(2) : x.toFixed(6);
};
const deltaText = (v) => (valid(v) && v > 0 ? "+" : "") + fmt(v);
function save(rows, a, b) {
  downloadPair(pairedCSV(rows, a, b), "PowerZoo-paired.csv");
}

export function downloadPair(text, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8" }),
  );
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function createDiff(
  root,
  seek,
  {
    compare = pairedRows,
    exportPairs = save,
    locate,
    renderPair,
    pause = () => {},
  } = {},
) {
  root.classList.add("experiment-diff");
  root.innerHTML = `<div class="ed-tools"><h2>配对分析</h2>
 <label>基准 <select aria-label="配对基准"></select></label>
 <label>对照 <select aria-label="对照轨迹"></select></label>
 <button type="button">导出配对 CSV</button></div>
 <p class="ed-status"></p><div class="ed-scroll"><table>
 <thead><tr><th>指标</th><th>基准</th><th>对照</th><th>当前差</th><th>基准均值</th><th>对照均值</th><th>窗口平均差</th><th>平均绝对差</th><th>有效秒数</th><th>最大绝对差定位</th></tr></thead>
 <tbody></tbody></table></div>`;
  const [left, right] = root.querySelectorAll("select"),
    summary = root.querySelector(".ed-status"),
    body = root.querySelector("tbody"),
    download = root.querySelector("button");
  const navigator =
    locate && compare === pairedRows
      ? deviceNavigator(root, locate, pause)
      : null;
  let pair = null,
    focused = [];
  let cached = [],
    runs = [],
    scope,
    index,
    device,
    renderers = [];
  function rebuild() {
    pair = null;
    renderers = [];
    body.replaceChildren();
    download.disabled = true;
    download.onclick = null;
    if (runs.length < 2) {
      summary.textContent = "载入第二条轨迹以对照。";
      return;
    }
    const a = runs[+left.value],
      b = runs[+right.value];
    if (a === b) {
      summary.textContent = "请选择不同轨迹。";
      return;
    }
    let rows;
    try {
      rows = compare(a.frames, b.frames, scope, device);
    } catch (e) {
      summary.textContent = "不可配对 · " + e.message;
      return;
    }
    pair = [a, b];
    focused = rows.filter((r) => r.focus);
    const meta = a.frames.meta;
    const interval = meta?.event
      ? meta.event.start_s +
        "–" +
        meta.event.stop_s +
        " s · " +
        (meta.matrix ? "按 PCC 到账时刻统计" : "按功率区间统计")
      : "全时段 · 缺少完整工况标识";
    summary.textContent =
      interval +
      " · 差值为对照减基准，仅计双方有效区间。点击峰值跳转到执行帧。" +
      (meta?.matrix ? "外部输入不表示闭环改善。" : "") +
      "元数据比对不验证实验来源或因果关系。";
    download.disabled = false;
    download.onclick = () => exportPairs(rows, a, b);
    for (const row of rows) {
      const tr = body.insertRow();
      if (row.focus) tr.className = "ed-focus";
      tr.insertCell().textContent = row.label + " · " + row.unit;
      const ca = tr.insertCell(),
        cb = tr.insertCell(),
        delta = tr.insertCell();
      tr.insertCell().textContent = fmt(row.meanA);
      tr.insertCell().textContent = fmt(row.meanB);
      tr.insertCell().textContent = deltaText(row.delta);
      tr.insertCell().textContent = fmt(row.mae);
      tr.insertCell().textContent =
        row.span.toFixed(2) + " / " + row.window.toFixed(2);
      const cell = tr.insertCell();
      if (row.peak && Math.abs(row.peak.delta) > 0) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent =
          deltaText(row.peak.delta) +
          " · " +
          Number(a.frames[row.peak.index].t.toFixed(3)) +
          " s";
        btn.onclick = () =>
          locate && row.target
            ? locate(row.peak.index, row.target, b)
            : seek(row.peak.index);
        cell.append(btn);
      } else cell.textContent = row.peak ? "无差异" : "缺测";
      renderers.push((i) => {
        const x = row.left[i],
          y = row.values[i],
          v = diff(x, y);
        ca.textContent = fmt(x);
        cb.textContent = fmt(y);
        delta.textContent = deltaText(v);
        delta.className =
          !valid(v) || Math.abs(v) < 5e-7 ? "" : v > 0 ? "ed-up" : "ed-down";
      });
    }
    const focus = body.querySelector(".ed-focus");
    root.querySelector(".ed-scroll").scrollTop = focus
      ? focus.offsetTop - body.offsetTop
      : 0;
  }
  function paint() {
    navigator?.load(pair?.[0], pair?.[1]);
    navigator?.paint(index);
    renderPair?.(pair?.[0], pair?.[1], index, scope, device, focused);
    for (const fn of renderers) fn(index);
  }
  [left, right].forEach(
    (el, i) =>
      (el.onchange = () => {
        if (left.value === right.value)
          (i ? left : right).value = String((+el.value + 1) % runs.length);
        rebuild();
        paint();
      }),
  );
  function update(next, idx, selected = "grid", unitId = null) {
    const changed =
      next.length !== cached.length ||
      next.some(
        (r, i) => r.frames !== cached[i].frames || r.label !== cached[i].label,
      );
    const previous = runs;
    runs = next;
    index = idx;
    if (changed) {
      for (const el of [left, right]) {
        const prev = next.indexOf(previous[el.selectedIndex]);
        el.replaceChildren(
          ...runs.map((r, i) => new Option(r.label, String(i))),
        );
        el.selectedIndex =
          prev >= 0 && prev < runs.length
            ? prev
            : el === left
              ? 0
              : Math.min(1, runs.length - 1);
      }
      if (runs.length >= 2 && left.value === right.value)
        right.selectedIndex = (left.selectedIndex + 1) % runs.length;
      cached = next.map(({ frames, label }) => ({ frames, label }));
    }
    if (changed || scope !== selected || device !== unitId) {
      scope = selected;
      device = unitId;
      rebuild();
    }
    paint();
  }
  update.selection = () => pair?.map((run) => run.slot) ?? null;
  update.choose = ([a, b]) => {
    left.selectedIndex = runs.findIndex((r) => r.slot === a);
    right.selectedIndex = runs.findIndex((r) => r.slot === b);
    rebuild();
    paint();
  };
  return update;
}
