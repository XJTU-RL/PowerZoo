import { isDeviceProtocol } from "./feeder-protocol.js";
import { stations } from "./holds.js";

const finite = Number.isFinite;
const number = (v, n = 5) => (finite(v) ? v.toFixed(n) : "缺测");
const magnitude = (v) =>
  finite(v)
    ? (v > 0 && v < 0.000001 ? v.toExponential(3) : v.toFixed(6)) + " pu"
    : "缺测";

export function switchState(row, kind) {
  const name = row?.[kind + "_name"],
    state = row?.[kind + "_state"],
    request = row?.[kind + "_request"],
    ops = row?.[kind + "_ops"];
  if (name === null) return "无可控设备";
  const label = typeof name === "string" && name ? name : "编号缺测";
  const position =
    kind === "tap"
      ? Array.isArray(state) && state.length
        ? state.map((n) => (Number.isInteger(n) ? n : "缺测")).join(" / ") +
          " 档"
        : "档位缺测"
      : state === 1
        ? "投入"
        : state === 0
          ? "切除"
          : "状态缺测";
  const command =
    request === 0
      ? "保持"
      : kind === "cap"
        ? request === 1
          ? "切除"
          : "指令缺测"
        : request === 1
          ? "升一档"
          : request === -1
            ? "降一档"
            : "指令缺测";
  // rejected 是站级标记，仅归到本拍有动作请求的设备。
  const result =
    request === 0
      ? ops === 0
        ? "保持"
        : "执行缺测"
      : !request
        ? "指令缺测"
        : ops === 1
          ? "已执行"
          : row.rejected === true && ops === 0
            ? "已拒绝"
            : "执行缺测";
  return (
    label +
    " · " +
    position +
    " · " +
    (request === 0 && ops === 0 ? result : command + " / " + result)
  );
}

export function mechanicalSnapshot(raw) {
  const min = raw?.vmin,
    max = raw?.vmax;
  const final =
    finite(min) && finite(max) && min <= max
      ? Math.max(0, 0.95 - min, max - 1.05)
      : null;
  return {
    tap: switchState(raw, "tap"),
    cap: switchState(raw, "cap"),
    loss: finite(raw?.loss_mw) ? raw.loss_mw : null,
    first: finite(raw?.raw_violation) ? raw.raw_violation : null,
    final,
    voltage: number(min) + " – " + number(max) + " pu",
    load: finite(raw?.loading) ? number(raw.loading * 100, 2) + " %" : "缺测",
  };
}

const add = (parent, tag, txt = "") => {
  const e = document.createElement(tag);
  e.textContent = txt;
  parent.append(e);
  return e;
};

function sitePanel(parent, name) {
  const box = add(parent, "div");
  const title = add(box, "div");
  add(title, "b", name);
  const loss = add(title, "span");
  const dl = add(box, "dl");
  const fields = [
    "联动调压器",
    "并联电容器",
    "首次提案越限幅值",
    "最终电压范围",
    "最终越限幅值",
    "最高负载率",
  ].map((label) => {
    add(dl, "dt", label);
    return add(dl, "dd");
  });
  return (row, focus) => {
    box.classList.toggle("mechanical-focus", focus);
    loss.textContent =
      "网损 " + (row.loss === null ? "缺测" : number(row.loss, 6) + " MW");
    const values = [
      row.tap,
      row.cap,
      magnitude(row.first),
      row.voltage,
      magnitude(row.final),
      row.load,
    ];
    fields.forEach((e, i) => {
      e.textContent = values[i];
    });
    fields[2].classList.toggle("mechanical-alert", row.first > 0);
    fields[4].classList.toggle("mechanical-alert", row.final > 0);
  };
}

export function createMechanical(root) {
  root.hidden = true;
  root.classList.add("mechanical-panel");
  const head = add(root, "div");
  add(head, "h2", "机械动作与电压核验");
  const summary = add(head, "b");
  const cards = add(root, "div");
  cards.className = "mechanical-cards";
  const panels = stations.map((name) => sitePanel(cards, name));
  add(
    root,
    "p",
    "调压器档位按设备编号顺序排列。首次提案仅记录偏离 0.95–1.05 pu 区间的最大幅值，不判定越限方向。最终电压来自执行后的潮流。",
  );
  let previous, slot, selection;
  return (frames, index, selected) => {
    if (previous === frames && slot === index && selected === selection) return;
    previous = frames;
    slot = index;
    selection = selected;
    root.hidden = !isDeviceProtocol(frames?.meta?.protocol);
    if (root.hidden) return;
    const sites = frames[index]?.sites;
    const snapshots = stations.map((_, i) =>
      mechanicalSnapshot(sites?.[i]?.raw),
    );
    panels.forEach((render, i) => render(snapshots[i], String(i) === selected));
    const complete = snapshots.every((s) => s.loss !== null);
    summary.textContent =
      "本拍三站网损 " +
      (complete
        ? number(
            snapshots.reduce((sum, s) => sum + s.loss, 0),
            6,
          ) + " MW"
        : "缺测");
  };
}
