// 动画只显示已经完成的试验，不推进时钟。亮度和线宽取自支路电流变化。
import { phases } from "./analysis.js";

const colors = { better: "#007c70", worse: "#ce491d", neutral: "#5259ae" };
const fields = {
  tap: "档位",
  kw: "储能请求",
  kvar: "SVG 无功",
  curve: "本时段曲线倍率",
  scale: "负荷倍率",
  state: "电容",
  Length: "线路长度",
  XHL: "绕组电抗",
  Pmpp: "光伏峰值",
  wind: "风电设定",
};
const groups = {
  controls: "调压 ±1 档、电容投切、储能和 SVG 双向调节约 25% 正向上限、风光设定下调 20%。",
  loads: "逐台降低当前负荷倍率约 10%，普通负荷按 0.01 取整，可变负荷仅改本时段。",
  branches:
    "非开关线路长度或普通变压器 XHL 减少 10%。长度同时改变串联阻抗和并联电容。仅作参数试验。",
};
const fixed = (v, n = 5) => (Math.abs(v) < 0.5 * 10 ** -n ? (0).toFixed(n) : v.toFixed(n));
const signed = (v, n = 5) => (v >= 0.5 * 10 ** -n ? "+" : "") + fixed(v, n);
const outcome = (r) => (r.relief > 1e-7 ? "better" : r.relief < -1e-7 ? "worse" : "neutral");
const format = (v) => Number(v.toPrecision(6));
function action(r) {
  if (r.field === "state") return r.after ? "电容投入" : "电容切除";
  return (
    fields[r.field] +
    " " +
    format(r.before) +
    " → " +
    format(r.after) +
    (r.field === "tap" ? "" : " " + r.unit)
  );
}

// 高亮绝对变化显著的实际导线，不用最短路径代替求解响应。
function impact(scene, bus, r) {
  const max = Math.abs(r.response[0]?.delta_a || 0);
  const threshold = Math.max(0.01, max * 0.05);
  const edges = [];
  for (const item of r.response) {
    if (Math.abs(item.delta_a) < threshold) break;
    const wire = scene.wires.find(
      (w) => w.id === item.id && (w.port == null || w.port === item.port),
    );
    if (wire) edges.push({ path: wire.path, weight: Math.sqrt(Math.abs(item.delta_a) / max) });
  }
  const color = colors[outcome(r)];
  const lead = scene.leads.find((l) => l.id === r.device);
  const from = scene.pos[r.device];
  const target = scene.pos[bus];
  const draw = (ctx, clock, scale) => {
    ctx.save();
    ctx.lineJoin = ctx.lineCap = "round";
    const pulse = 0.5 + 0.5 * Math.cos(clock * 4);
    const line = (path, w) => {
      ctx.beginPath();
      for (const p of path) ctx.lineTo(...p);
      ctx.lineWidth = (3 + 5 * w) / scale;
      ctx.strokeStyle = "#fff9dc";
      ctx.globalAlpha = 0.85;
      ctx.stroke();
      ctx.lineWidth = (1.4 + 5 * w) / scale;
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.68 + 0.32 * pulse;
      ctx.stroke();
    };
    for (const edge of edges) line(edge.path, edge.weight);
    if (lead) line(lead.path, 0.7);
    const ring = ([x, y], offset, label, ink) => {
      ctx.save();
      ctx.translate(x, y + offset);
      ctx.scale(1 / scale, 1 / scale);
      ctx.beginPath();
      ctx.arc(0, 0, 14 + pulse * 4, 0, Math.PI * 2);
      ctx.strokeStyle = "white";
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.font = "bold 12px 'Microsoft YaHei',sans-serif";
      ctx.textAlign = "center";
      const w = ctx.measureText(label).width + 16;
      ctx.beginPath();
      ctx.roundRect(-w / 2, -44, w, 22, 7);
      ctx.fillStyle = ink;
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.fillText(label, 0, -29);
      ctx.restore();
    };
    ring(from, r.field === "tap" ? 0 : -18, r.device, "#273955");
    ring(target, -42, bus.slice(4) + "  ΔV " + signed(r.delta_v), color);
    ctx.restore();
  };
  return { draw, threshold, edges };
}

export function panel(el, scene, { bus, phase, readings, token, version, sha, api, esc }) {
  el.innerHTML =
    '<section class="diagnostic"><div class="flex"><select id="testPhase" aria-label="目标相别"></select><select id="testGroup" aria-label="诊断组"><option value="controls">运行与电源</option><option value="loads">负荷</option><option value="branches">网络参数</option></select><button id="scan" class="primary">逐台试算</button></div><p class="note" id="method"></p><div id="report" aria-live="polite"></div></section>';
  const root = el.firstChild;
  const get = (id) => root.querySelector("#" + id);
  const group = get("testGroup"),
    selector = get("testPhase"),
    report = get("report");
  for (const [n, state] of Object.entries(readings[bus].status)) {
    if (["正常", "低压", "高压"].includes(state)) selector.add(new Option(phases[n] + " 相", n));
  }
  if (Array.from(selector.options).some((o) => o.value === String(phase))) selector.value = phase;
  let timer;
  const clear = () => {
    clearInterval(timer);
    scene.impact = null;
    scene.draw();
  };
  const run = async () => {
    clear();
    const selected = Number(selector.value);
    group.disabled = selector.disabled = get("scan").disabled = true;
    get("method").textContent = groups[group.value];
    report.textContent = "正在隔离副本中复现第 " + version + " 帧并逐台求解…";
    try {
      const data = await api({
        op: "diagnose",
        token,
        version,
        bus,
        phase: selected,
        group: group.value,
      });
      if (!root.isConnected) return;
      const result = data.report;
      if (
        data.token !== token ||
        result.model_sha !== sha ||
        result.version !== version ||
        result.bus !== bus ||
        result.phase !== selected
      )
        throw Error("诊断结果与当前工况不符");
      render(result);
    } catch (e) {
      report.textContent = e.message;
    } finally {
      group.disabled = selector.disabled = get("scan").disabled = false;
    }
  };

  function render(result) {
    const { results, failed, v, limits } = result;
    const best = results.reduce((a, b) => (b.relief > (a?.relief ?? 1e-7) ? b : a), null);
    const finding = !result.violation
      ? ""
      : best
        ? "本组缓解最多 · " +
          best.device +
          " " +
          action(best) +
          (best.relief >= result.violation
            ? "，目标相回到范围内"
            : "，仍越限 " + fixed(result.violation - best.relief) + " pu")
        : "本组成功试验中无显著缓解项";
    report.innerHTML = `<div class="diagBase">第 ${version} 帧 · 基线 ${fixed(v)} pu · 范围 ${limits.join("–")}</div>
      <div class="diagFinding">${esc(finding)}</div>
      <div id="trialResult"></div>
      <div class="flex"><strong>按 |ΔV| 排序 · ${results.length} 项</strong><button id="cycleTrials">轮播</button><button id="saveTrials">导出</button></div>
      <div class="trialList"></div>
      <p class="note">单项变化量不能相加或视为因果占比。画面保留基线，脉冲表示电流响应，不表示传播方向或速度。</p>`;
    for (const r of failed) {
      const p = document.createElement("p");
      p.className = "alert";
      p.textContent = r.device + " · " + action(r) + " · 试算失败 · " + r.error;
      report.append(p);
    }
    const buttons = [],
      cycle = get("cycleTrials");
    let current = 0;
    const max = Math.max(...results.map((r) => Math.abs(r.delta_v)), 1e-7);
    function show(i) {
      current = i;
      const r = results[i];
      const overlay = impact(scene, bus, r);
      scene.impact = overlay.draw;
      scene.draw();
      const tone = outcome(r);
      const label = { better: "缓解", worse: "加剧", neutral: "越限幅度不变" }[tone];
      const power = r.power;
      const p = power
        ? `${["curve", "scale"].includes(r.field) ? "吸收" : "注入"}实测 ${fixed(power.before, 2)} → ${fixed(power.after, 2)} ${power.unit}`
        : "";
      const applied = r.trace?.limit_reason
        ? `<div>实际应用 ${format(r.trace.applied.kw ?? r.trace.applied.kvar)} ${r.unit} · ${esc(r.trace.limit_reason)}</div>`
        : "";
      const changes = r.response
        .slice(0, 6)
        .map(
          (b) =>
            `<div>${esc(b.id)} · 端 ${b.port + 1} / ${phases[b.phase] || b.phase}　${signed(b.delta_a, 3)} A</div>`,
        )
        .join("");
      const box = get("trialResult");
      box.className = "trialResult " + tone;
      box.innerHTML = `<strong>${esc(r.device)} · ${esc(action(r))}</strong>
        <div class="trialVoltage">${fixed(v)} → ${fixed(r.v)} pu</div>
        <b>${label} ${tone === "neutral" ? "" : fixed(Math.abs(r.relief)) + " pu"}　ΔV ${signed(r.delta_v)}</b>
        <div>${p}</div>${applied}
        <div>进口 ${signed(r.grid_delta_kw, 2)} kW　网损 ${signed(r.loss_delta_kw, 3)} kW</div>
        <details><summary>全网消除 ${r.resolved.length} 相 · 新增 ${r.added.length} 相越限</summary>
        解除 ${esc(r.resolved.join("、") || "无")}<br>新增 ${esc(r.added.join("、") || "无")}</details>
        <details><summary>高亮 ${overlay.edges.length} 段 · |ΔI| ≥ ${overlay.threshold.toPrecision(3)} A</summary>
        各支路相导体电流幅值变化最大的端口，列出前六项。多绕组逐端列出。${changes}</details>`;
      buttons.forEach((button, j) => button.setAttribute("aria-pressed", String(i === j)));
    }
    const list = root.querySelector(".trialList");
    results.forEach((r, i) => {
      const button = document.createElement("button");
      button.className = "trialItem " + outcome(r);
      button.innerHTML = `<strong>${esc(r.device)}</strong><b>${signed(r.delta_v)}</b>
        <small>${esc(action(r))}</small><meter min="0" max="${max}" value="${Math.abs(r.delta_v)}"></meter>`;
      button.onclick = () => {
        stop();
        show(i);
      };
      buttons.push(button);
      list.append(button);
    });
    const stop = () => {
      clearInterval(timer);
      timer = null;
      cycle.textContent = "轮播";
    };
    cycle.disabled = results.length < 2;
    cycle.onclick = () => {
      if (timer) return stop();
      cycle.textContent = "停止";
      timer = setInterval(() => {
        if (!root.isConnected) return stop();
        if (scene.paused) return;
        show((current + 1) % buttons.length);
        list.scrollTop = buttons[current].offsetTop - list.offsetTop;
      }, 2400);
    };
    get("saveTrials").onclick = () => {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(result)], { type: "application/json" }),
      );
      link.download = bus + "-" + version + "-" + result.group + ".json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    };
    if (results.length) show(0);
    else get("trialResult").textContent = "没有可用试验，请检查设备能力或切换分组。";
  }
  group.onchange = selector.onchange = get("scan").onclick = run;
  run();
}
