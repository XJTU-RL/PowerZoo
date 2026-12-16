import { parseFeederReadings, feederTime } from "./feeder-readings.js";
import { catalogs } from "./feeder-catalog.js";
import { fingerprint } from "./experiment-catalog.js";
import { storageState } from "./holds.js";

const ok = Number.isFinite;
const fixed = (v, n = 3) => (ok(v) ? Number(v.toFixed(n)).toFixed(n) : "缺测");
const negative = (v) => (ok(v) ? -v : null);
const kw = (v) => (ok(v) ? v * 1000 : null);
const sources = {
  simulation: "仿真",
  measurement: "实测",
  synthetic: "合成示意",
};
const bindings = new WeakMap();
export const traceFiles = new WeakMap();
export const feederFile = (frames) => bindings.get(frames)?.file;
export async function bindFeederFile(file, data, current = () => true) {
  if (file.size > 64 * 1024 * 1024) throw Error("量测文件超过 64 MiB");
  const doc = JSON.parse(await file.text());
  const rows = parseFeederReadings(doc, data, catalogs);
  const trace = traceFiles.get(data);
  if (
    doc.trace_sha256 &&
    (!trace || (await fingerprint(trace)) !== doc.trace_sha256.toLowerCase())
  )
    throw Error("轨迹指纹不符");
  if (!current()) return false;
  bindings.set(data, {
    file,
    rows,
    label:
      sources[doc.source] +
      " · " +
      file.name +
      (doc.trace_sha256 ? " · 指纹匹配" : " · 来源未核验"),
  });
  return true;
}
export function flowControls($, refresh) {
  let frames,
    revision = 0;
  const input = $("branchFile"),
    status = $("branchStatus"),
    reset = $("branchReset");
  function show() {
    const b = bindings.get(frames);
    status.textContent = b ? b.label : "未导入支路量测";
    reset.hidden = !b;
  }
  $("branchLoad").onclick = () => input.click();
  reset.onclick = () => {
    revision++;
    bindings.delete(frames);
    show();
    refresh();
  };
  input.onchange = async () => {
    const file = input.files[0],
      ticket = ++revision,
      data = frames;
    input.value = "";
    if (!file || !data) return;
    try {
      if (!(await bindFeederFile(file, data, () => ticket === revision)))
        return;
      show();
      refresh();
    } catch (e) {
      if (ticket === revision) {
        show();
        status.textContent += " · 导入失败，保留原状态 " + e.message;
      }
    }
  };
  for (const id of ["flowLayer", "valueLayer"]) {
    const b = $(id);
    b.onclick = () => {
      b.setAttribute(
        "aria-pressed",
        String(b.getAttribute("aria-pressed") !== "true"),
      );
      refresh();
    };
  }
  return (timeline, frame, network) => {
    if (frames !== timeline) {
      frames = timeline;
      revision++;
      show();
    }
    return {
      rows: bindings.get(frames)?.rows.get(feederTime(frame))?.[network] ?? {},
      flow: $("flowLayer").getAttribute("aria-pressed") === "true",
      values: $("valueLayer").getAttribute("aria-pressed") === "true",
    };
  };
}

// 支路端口正值流入元件。引线由母线指向设备，因此发电和源侧进口须反向。
export function feederFlow(devices, units, actual, stationOnly, side) {
  const loading = { ...actual?.thermal_coverage?.loading_pu };
  const singlePV =
    Object.values(devices).filter((d) => d.kind === "PVSystem").length === 1;
  const rows = new Map(Object.entries(side.rows)),
    extra = new Map();
  let branches = 0;
  for (const [id, d] of Object.entries(devices)) {
    const key = id.toLowerCase(),
      row = rows.get(id);
    if (row) {
      if (ok(row.loading_pu)) loading[key] = row.loading_pu;
      if (d.kind !== "Load" && row.powers.some(([p, q]) => ok(p) || ok(q)))
        branches++;
      extra.set(
        id,
        [
          row.closed ? "合闸" : "断开",
          ...(ok(row.loading_pu)
            ? ["负载率 " + fixed(row.loading_pu * 100, 1) + "%"]
            : []),
          ...row.powers.map(
            ([p, q], i) =>
              "端口 " +
              (i + 1) +
              " · P " +
              fixed(p) +
              " kW · Q " +
              fixed(q) +
              " kvar",
          ),
        ].join(" · "),
      );
    }
    const thermal = actual?.thermal_coverage?.measurements?.[key];
    if (thermal && ok(thermal.max_current_a))
      extra.set(
        id,
        [extra.get(id), "最大电流 " + fixed(thermal.max_current_a, 2) + " A"]
          .filter(Boolean)
          .join(" · "),
      );
    if (d.kind === "Transformer") {
      const ports = d.parents.flatMap((_, j) => {
        const m = actual?.thermal_coverage?.measurements?.[key + ":" + (j + 1)];
        return ok(m?.terminal_kva)
          ? [
              "绕组 " +
                (j + 1) +
                " · " +
                fixed(m.terminal_kva, 2) +
                " kVA · " +
                fixed(m.max_phase_current_a, 2) +
                " A",
            ]
          : [];
      });
      if (ports.length)
        extra.set(id, [extra.get(id), ...ports].filter(Boolean).join(" · "));
    }
    if (d.kind === "Bus") {
      const phases = [1, 2, 3].flatMap((n) => {
        const pair = actual?.phase_pq?.[key.slice(4) + "." + n];
        return pair
          ? [
              "节点 " +
                n +
                " · " +
                fixed(pair[0]) +
                " kW / " +
                fixed(pair[1]) +
                " kvar",
            ]
          : [];
      });
      if (phases.length) extra.set(id, "净吸收 " + phases.join(" · "));
    }
    if (d.kind === "Vsource" && Array.isArray(actual?.pcc)) {
      rows.set(id, { powers: [actual.pcc.map(negative)] });
      extra.set(
        id,
        "PCC 进口为正 · P " +
          fixed(actual.pcc[0]) +
          " kW · Q " +
          fixed(actual.pcc[1]) +
          " kvar",
      );
    }
    if (!["Storage", "PVSystem"].includes(d.kind)) continue;
    const u = units?.get(id);
    const battery = d.kind === "Storage";
    const i = Number(key.match(/(?:batt|lfc)(\d+)$/)?.[1]) - 1;
    const p = u
      ? kw(u.p_mw)
      : stationOnly
        ? null
        : battery
          ? actual?.battery_kw?.[i]
          : singlePV
            ? actual?.pv_kw
            : null;
    const q = kw(u?.q_mvar);
    const soc = u ? u.soc : stationOnly ? null : actual?.soc_after?.[i];
    const state = battery
      ? storageState(p) +
        " " +
        (ok(soc) ? fixed(soc * 100, 1) + "%" : "SOC 缺测")
      : ok(p)
        ? "含基态"
        : "无单机量测";
    const info = [state, ok(q) ? "Q " + fixed(q / 1000, 4) + " Mvar" : ""]
      .filter(Boolean)
      .join(" · ");
    rows.set(id, { powers: [[negative(p), negative(q)]], info, injection: p });
  }
  return { ...side, rows, extra, loading, branches };
}

export function direction(path, p, phase) {
  if (!ok(p) || p === 0) return null;
  const segments = path.slice(1).map(([x, y], i) => {
    const [a, b] = path[i],
      dx = x - a,
      dy = y - b;
    return { a, b, dx, dy, len: Math.hypot(dx, dy) };
  });
  const length = segments.reduce((sum, s) => sum + s.len, 0);
  let remaining = length * (p > 0 ? phase : 1 - phase);
  for (const { a, b, dx, dy, len } of segments) {
    if (len && remaining <= len)
      return [
        a + (dx * remaining) / len,
        b + (dy * remaining) / len,
        Math.atan2(dy, dx) + (p < 0 ? Math.PI : 0),
      ];
    remaining -= len;
  }
  return null;
}

export function drawFlows(c, edges, screen, data) {
  if (!data?.flow) return;
  for (const { id, path, port = 0 } of edges) {
    const row = data.rows.get(id),
      p = row?.powers[port]?.[0];
    if (!row || row.closed === false) continue;
    const arrow = direction(
      path.map(screen),
      p,
      0.27 + 0.46 * ((data.time * 1.2) % 1),
    );
    if (!arrow) continue;
    c.save();
    c.translate(arrow[0], arrow[1]);
    c.rotate(arrow[2]);
    c.beginPath();
    c.moveTo(-6, -5);
    c.lineTo(3, 0);
    c.lineTo(-6, 5);
    c.lineCap = "round";
    c.lineWidth = 6;
    c.strokeStyle = "#163958";
    c.stroke();
    c.lineWidth = 3;
    c.strokeStyle = p > 0 ? "#ffcf53" : "#76ffdf";
    c.stroke();
    c.restore();
  }
}
