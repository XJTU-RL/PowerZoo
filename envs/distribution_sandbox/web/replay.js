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
  const algo = meta.mode.includes("sb3_") ? meta.mode.split(":")[1] : meta.algo;
  $("replayName").textContent = model.network + " · " + algo.toUpperCase() + " · 只读";
  $("scenario").textContent =
    meta.scenario_id + " · " + (meta.data_source === "synthetic" ? "合成场景" : meta.data_source);
  $("source").textContent = data.demo
    ? "CPU 短训 240 步 · 仅演示链路"
    : "检查点 " + meta.checkpoint_label + " · " + meta.split;
  $("source").title = "参数 SHA-256 " + meta.parameter_digest + " / 场景 " + meta.scenario_sha256;
  chart(data);
  let i = 0,
    timer = null;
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
  function pause() {
    clearInterval(timer);
    timer = null;
    $("play").textContent = "播放";
  }
  function render(next, animate = false) {
    i = next;
    if (i === n - 1) pause();
    $("seek").value = i + 1;
    $("position").textContent = i + 1 + " / " + n;
    $("back").disabled = i === 0;
    $("next").disabled = i === n - 1;
    $("cursor").setAttribute("x1", x(i, n));
    $("cursor").setAttribute("x2", x(i, n));
    const left = metrics(candidate[i]),
      right = metrics(hold[i]);
    const values = document.querySelectorAll(".scores b");
    left.forEach((v, j) => {
      values[2 + j * 2].textContent = v;
      values[3 + j * 2].textContent = right[j];
    });
    const modelActive = $("arm").value === "candidate";
    const [active, other] = modelActive ? [candidate, hold] : [hold, candidate];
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
    pause();
    if (i === n - 1) render(0);
    $("play").textContent = "暂停";
    timer = setInterval(() => render(i + 1, true), 1600 / parseFloat($("playSpeed").value));
  }
  $("back").onclick = () => {
    pause();
    render(i - 1);
  };
  $("next").onclick = () => {
    pause();
    render(i + 1, true);
  };
  $("play").onclick = () => (timer ? pause() : play());
  $("playSpeed").onchange = () => {
    if (timer) play();
  };
  $("arm").onchange = () => render(i);
  $("seek").oninput = (e) => {
    pause();
    render(Number(e.target.value) - 1);
  };
  $("leave").onclick = () => {
    pause();
    exit();
  };
  render(0);
}
