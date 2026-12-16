import { createPlaybackClock } from "./playback-clock.js";
// 只读双轨回放。时间轴只能选择已结算的区间，永远不发送手动控制。
const $ = (id) => document.getElementById(id);
const x = (i, n) => 2 + (220 * i) / Math.max(1, n - 1);
function chart({ candidate, hold }) {
  const max = Math.max(1, ...candidate.concat(hold).map((f) => f.violations));
  for (const [id, frames] of [
    ["policyCurve", candidate],
    ["holdCurve", hold],
  ]) {
    $(id).setAttribute(
      "points",
      frames.map((f, i) => x(i, frames.length) + "," + (45 - (42 * f.violations) / max)).join(" "),
    );
  }
}

export function playback(data, display, select, exit) {
  const { candidate, hold, meta, model } = data,
    n = candidate.length;
  const byKind = (kind) =>
    Object.keys(model.devices).filter(
      (id) => model.devices[id].kind === kind && model.devices[id].enabled !== false,
    );
  const batteries = byKind("Storage"),
    caps = byKind("Capacitor"),
    regs = byKind("RegControl");
  const ids = byKind("Bus");
  const label = (m) => (m.mode.includes("sb3_") ? m.mode.split(":")[1] : m.algo).toUpperCase();
  const algo = label(meta);
  const labels = { candidate: algo, hold: "保持" };
  if (data.alternate) {
    labels.alternate = label(data.alternate_meta);
    if (labels.alternate === algo) {
      labels.candidate += " A";
      labels.alternate += " B";
    }
  }
  const options = () => Object.entries(labels).map(([id, name]) => new Option(name, id));
  $("arm").replaceChildren(...options());
  $("rival").replaceChildren(...options());
  $("rival").value = "hold";
  $("rivalLabel").hidden = !data.alternate;
  $("replayName").textContent = model.network + " · " + algo.toUpperCase() + " · 只读";
  $("scenario").textContent =
    meta.scenario_id + " · " + (meta.data_source === "synthetic" ? "合成场景" : meta.data_source);
  $("source").textContent = data.demo
    ? "CPU 短训 240 步 · 仅演示链路"
    : "检查点 " + meta.checkpoint_label + " · " + meta.split;
  $("source").title = "参数 SHA-256 " + meta.parameter_digest + " / 场景 " + meta.scenario_sha256;

  let i = 0;
  // 单网压缩回放沿用每个结算区间 1.6 秒的展示节奏。
  const times = candidate.map((_, j) => j * 1.6);
  const clock = createPlaybackClock({
    move: (j) => render(j, j !== 0),
    onPlaying: (playing) => ($("play").textContent = playing ? "暂停" : "播放"),
  });
  const pause = clock.pause;
  $("seek").max = n;
  $("arm").value = "candidate";
  const actions = $("actions");
  actions.replaceChildren();
  const buttons = [...caps, ...batteries, ...regs].map((id) => {
    const b = document.createElement("button");
    b.onclick = () => select(id, true);
    b.title = id;
    actions.append(b);
    return [id, b];
  });
  const metrics = (f) => {
    const volts = ids.flatMap((id) => Object.values(f.readings[id].voltage)).filter(Number.isFinite);
    const energy = batteries.reduce(
      (sum, id) => sum + f.readings[id].soc * model.devices[id].max_kwh,
      0,
    );
    return [
      f.violations,
      f.losses[0].toFixed(2),
      volts.length ? Math.min(...volts).toFixed(4) : "缺测",
      volts.length ? Math.max(...volts).toFixed(4) : "缺测",
      batteries.length ? energy.toFixed(1) : "—",
    ];
  };
  function render(next, animate = false) {
    i = next;
    if (i === n - 1) pause();
    $("seek").value = i + 1;
    $("position").textContent = i + 1 + " / " + n;
    $("back").disabled = i === 0;
    $("next").disabled = i === n - 1;
    $("cursor").setAttribute("x1", x(i, n));
    $("cursor").setAttribute("x2", x(i, n));
    const who = $("arm").value;
    if ($("rival").value === who) $("rival").value = who === "candidate" ? "hold" : "candidate";
    const otherId = $("rival").value;
    const active = data[who],
      other = data[otherId];
    const selected = who === "alternate" ? data.alternate_meta : meta;
    $("replayName").textContent = model.network + " · " + labels[who] + " · 只读";
    $("source").title =
      "参数 SHA-256 " +
      (who === "hold" ? "固定策略" : selected.parameter_digest) +
      " / 场景 " +
      selected.scenario_sha256;
    if (!data.demo)
      $("source").textContent =
        who === "hold" ? "固定策略" : selected.checkpoint_label + " · " + selected.split;
    $("restoreArm").hidden = true;
    $("score").classList.remove("original");
    chart({ candidate: active, hold: other });
    const left = metrics(active[i]),
      right = metrics(other[i]);
    const values = document.querySelectorAll(".scores b");
    values[0].textContent = labels[who];
    values[1].textContent = labels[otherId];
    left.forEach((v, j) => {
      values[2 + j * 2].textContent = v;
      values[3 + j * 2].textContent = right[j];
    });

    for (const [id, b] of buttons) {
      const r = active[i].readings[id];
      const p = -r.powers?.[0][0];
      const state =
        r.state != null
          ? r.state
            ? "投"
            : "切"
          : r.tap != null
            ? r.tap.toFixed(5)
            : Math.abs(p) < 0.01
              ? "待机"
              : (p > 0 ? "放" : "充") + Math.abs(p).toFixed(1) + " kW";
      b.textContent = id.split(".")[1] + " " + state;
    }
    display(active[i], other[i], animate);
  }
  function play() {
    clock.play(times, i, parseFloat($("playSpeed").value));
  }
  $("back").onclick = () => {
    pause();
    render(i - 1);
  };
  $("next").onclick = () => {
    pause();
    render(i + 1, true);
  };
  $("play").onclick = () => (clock.playing ? pause() : play());
  $("playSpeed").onchange = () => {
    if (clock.playing) play();
  };
  $("arm").onchange = $("rival").onchange = $("restoreArm").onclick = () => render(i);
  $("score").classList.remove("original");
  $("seek").oninput = (e) => {
    pause();
    render(Number(e.target.value) - 1);
  };
  $("leave").onclick = () => {
    pause();
    exit();
  };
  render(0);
  return pause;
}
