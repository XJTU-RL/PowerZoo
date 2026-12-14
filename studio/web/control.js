// 只消费求解帧。时间轴按已发布帧排列，预览与物理区间分开计数。
export const labels = {
  rule: "规则调压",
  native: "原生自动",
  manual: "手动接管",
  happo: "HAPPO",
  ppo: "PPO",
};
const $ = (id) => document.getElementById(id);
export function syncControl(model, frame) {
  $("edition").value = model.edition;
  $("edition").disabled = model.network !== "13Bus";
  $("controller").replaceChildren(
    ...Object.entries(labels).map(([mode, name]) => {
      const blocked =
        Object.keys(frame.physics || {}).length > 0 && ["ppo", "happo"].includes(mode);
      const disabled = !model.modes.includes(mode) || blocked;
      const item = new Option(name + (blocked ? " · 耦合中" : disabled ? " · 未绑定" : ""), mode);
      item.disabled = disabled;
      return item;
    }),
  );
  $("controller").value = frame.mode;
  $("controller").disabled = false;
  $("step").textContent = model.step === 3600 ? "单步 1 h" : "单步 " + model.step / 60 + " min";
  $("lab").hidden = !model.capabilities?.includes("study");
  for (const id of ["case", "addLine", "sky", "loads"])
    $(id).hidden = model.capabilities?.length === 0;
}

function timeline(points) {
  const values = points.map((p) => p.min_pu);
  const valid = values.filter(Number.isFinite);
  const low = Math.min(...valid, 0.95),
    high = Math.max(...valid, 1.05);
  const y = (v) => 45 - (40 * (v - low)) / (high - low);
  const path = values
    .map((v, i) =>
      Number.isFinite(v)
        ? (Number.isFinite(values[i - 1]) ? "L" : "M") +
          (4 + (i * 280) / Math.max(1, points.length - 1)) +
          " " +
          y(v)
        : "",
    )
    .join(" ");
  return `<h3>最近 ${points.length} 帧 · 最低相电压</h3>
    <svg viewBox="0 0 288 50" aria-label="按帧排列的最低电压">
      <path d="M4 ${y(0.95)} H284" stroke="#cc8c53" stroke-dasharray="4 4"/>
      <path d="${path}" fill="none" stroke="#008678" stroke-width="2.5"/>
    </svg>
    <input id="snapshot" aria-label="查看历史帧" type="range" min="0" max="${points.length - 1}" value="${points.length - 1}">
    <div id="pointInfo"></div>
    <small>拖动只查阅历史。橙线为 0.95 pu。连跑按物理步长求解，视觉暂停不影响时钟。</small>`;
}

export function cockpit(content, model, f, { run, esc, row, num }) {
  const d = f.decision,
    m = f.indicators;
  let html = `<div class="modeCard"><strong>${labels[f.mode]} · ${esc(model.network)}</strong>
    <div>${model.edition === "reference" ? "IEEE13 输入对照 · 四项负荷修正，无研究储能" : "PowerZoo 研究版"} · 第 ${f.version} 帧</div></div>`;
  if (f.mode === "native")
    html +=
      '<p class="note">OpenDSS 静态控制迭代至动作完成。没有投切控制器的电容保持原状态，外控储能待机。切手动保留当前档位，复位回到初始档。</p>';
  if (f.mode === "rule")
    html +=
      '<p class="note">监测相电压，调压目标 1.035 ± 0.008 pu，每次一档。电容死区 1 ± 0.025 pu。最短间隔 120 秒。</p>';
  if (f.mode === "manual")
    html += '<p class="note">原生自动控制已关闭。可直接点选调压器、电容和储能下达指令。</p>';
  if (!model.modes.includes("happo") || !model.modes.includes("ppo"))
    html += "<small>策略需原始研究版、无扩展电源、60 分钟步长和匹配权重。</small>";
  const comparison = (title, field, n = 3) =>
    row(title, (d ? num(d.before[field], n) + " → " : "") + num(m[field], n));
  html +=
    "<h3>" +
    (d ? "同刻保持 → 控制后" : "当前潮流") +
    "</h3>" +
    comparison("最低电压 pu", "min_pu", 5) +
    comparison("最高电压 pu", "max_pu", 5) +
    comparison("越限相点", "violations", 0) +
    comparison("网损 kW", "loss_kw", 2);
  if (d) {
    const ai = !!d.weights;
    html +=
      "<h3>" +
      (ai ? (d.centralized ? "集中式控制器" : "智能体与设备") : "自动装置") +
      " · 点击定位</h3>";
    for (const [i, [key, value]] of Object.entries(d.commands).entries()) {
      const trace = f.trace[key];
      const field = Object.keys(trace.applied)[0];
      const physical = (v) =>
        field === "state"
          ? v === 1
            ? "投入"
            : v === 0
              ? "切除"
              : "缺测"
          : field === "kw"
            ? num(v, 2) + " kW"
            : num(v, 5) + " pu";
      const text = (ai && !d.centralized ? "A" + (i + 1) + " · " : "") + key;
      const unit = field === "kw" ? " kW" : field === "tap" ? " 档" : "";
      html += `<button class="item command" data-id="${esc(key)}"><span>${esc(text)}</span><b>${d.previous[key]} → ${value}${unit}</b></button>`;
      if (ai)
        html +=
          "<small>输出 " +
          num(d.outputs[i], 4) +
          " · " +
          (field === "tap" ? "变比 " : "") +
          "应用 " +
          physical(trace.applied[field]) +
          " · 实测 " +
          physical(trace.measured[field]) +
          " " +
          esc(trace.limit_reason || "") +
          "</small>";
    }
    if (ai) {
      const score = d.score;
      html +=
        "<h3>同刻 VVC 试算 · " +
        num(score.total, 4) +
        "</h3>" +
        row(
          "电压 / 损耗 / 动作",
          [score.vol_reward, score.powerloss_reward, score.ctrl_reward]
            .map((x) => num(x, 4))
            .join(" / "),
        ) +
        `<small>单次预览，未结算区间奖励。合成数据训练，当前输入可能超出训练范围。</small>
        <details><summary>全局观测 · ${d.observation.length} 维</summary>
        <p>母线顺序 · ${esc(d.buses.join(" · "))}</p>
        <p>分相电压、电容、档位、SOC 与功率、辐照、板温、分组倍率和时段进度。无天气时采用 0 kW/m² 与 25 °C。</p>
        <code>${d.observation.map((x) => num(x, 4)).join("  ")}</code>
        <p>策略 SHA-256</p><code>${esc(d.weights)}</code></details>`;
    }
  }
  if (f.settled?.reward) {
    const z = f.settled.reward;
    html +=
      "<h3>已结算区间 · " +
      labels[f.settled.mode] +
      "</h3>" +
      row("总奖励", num(z.total, 5)) +
      row(
        "电压 / 损耗 / 动作",
        [z.vol_reward, z.powerloss_reward, z.ctrl_reward].map((v) => num(v, 5)).join(" / "),
      );
  }
  const grades = {};
  for (const item of Object.values(model.devices))
    if (item.kind === "Line") grades[item.rating_grade] = (grades[item.rating_grade] || 0) + 1;
  html +=
    "<h3>物理校验</h3>" +
    row("铭牌 / 请求 kW", num(f.nominal_kw) + " / " + num(f.demand_kw)) +
    row("实际吸收 / 进口 kW", num(f.load) + " / " + num(f.grid[0])) +
    row("有功平衡残差 kW", num(f.balance_kw, 6)) +
    row("缺测相点", m.missing) +
    row(
      "线路定额来源",
      Object.entries(grades)
        .map(([g, n]) => g + " × " + n)
        .join(" · "),
    ) +
    '<p class="note">负荷随电压响应，需求与实供之差不能直接计作节能。A 为工程核验声明，B 为标准引用，C 为本地实验参数，D 为求解器默认。未核实的定额只用于参考。</p>' +
    timeline(f.timeline) +
    "<h3>参数工作区</h3>";
  if (model.provenance?.length)
    html += `<details><summary>修改来源与原值 · ${model.provenance.length} 项</summary>${model.provenance.map((p) => row(p.id, p.grade + " · " + p.document + " · " + p.reviewer) + "<code>" + esc(JSON.stringify(p.old) + " → " + JSON.stringify(p.new)) + "</code>").join("")}</details>`;
  if (model.parameter_file)
    html += `<p>${esc(model.parameter_file)} · ${model.plan.changes.length} 项修改</p>
      <p class="note">建模通过后自动保存。重读或恢复会重置时间和历史。恢复仅清空当前版本与电源组合的参数覆盖。</p>
      <div class="flex"><button id="reload">重读文件</button><button id="defaults">恢复系统默认</button></div>`;
  else html += "<small>仅会话生效。启动时设置 --workspace 可启用文件同步。</small>";
  html += `<details><summary>输入与模型指纹</summary>当前工况<code>${f.case_hash}</code>模型<code>${model.sha}</code></details>`;
  content.innerHTML = html;
  for (const op of ["reload", "defaults"]) if ($(op)) $(op).onclick = () => run(op);
  $("snapshot").oninput = () => {
    const p = f.timeline[$("snapshot").valueAsNumber];
    $("pointInfo").innerHTML =
      row(
        num(p.seconds / 3600, 2) + " h · " + labels[p.mode],
        num(p.min_pu, 4) + " pu · 越限 " + p.violations,
      ) +
      row("进口 / 网损 kW", num(p.grid_kw) + " / " + num(p.loss_kw)) +
      Object.entries(p.soc)
        .map(([k, v]) => row(k + " · SOC", num(100 * v, 1) + "%"))
        .join("");
  };
  $("snapshot").oninput();
}
