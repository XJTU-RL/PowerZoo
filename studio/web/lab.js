// 研究台只提交白名单意图。曲线来自对应时刻的后端历史。
import { labels } from "./control.js";
const $ = (id) => document.getElementById(id);
let tab = "time",
  branchLine = "",
  method = "compare";
const channels = {
  r_ohm_m: "等效电阻 Ω/m",
  temperature_c: "导体温度 °C",
  dynamic_a: "稳态热限 A",
  thermal_tau_s: "热时间常数 s",
  sag_m: "弧垂 m",
  hotspot_c: "绕组热点 °C",
  equivalent_age_h: "等效老化 h",
  throughput_kwh: "吞吐 kWh",
  cycles: "等效循环",
  soh: "SOH",
  wear_cost: "折损成本 · 假设单位",
  indoor_c: "室温 °C",
  hvac_pu: "空调附加 pu",
  shadow_pct: "云影 %",
  sun: "局地辐照 W/m²",
  panel: "估算板温 °C",
  ambient: "气温 °C",
  humidity: "湿度 %",
  speed: "轮毂风速 m/s",
  resistance_ratio: "电阻倍率",
};
export function physicalDetail(f, key, { row, num }) {
  const local = f.field[key],
    s = { ...local, ...f.physical?.[key] };
  return `<details open class="physical"><summary>环境与设备 · C 级估算</summary>${row(local.site, local.quality)}
 ${local.located ? row("局部坐标 m", num(local.x_m) + " / " + num(local.y_m)) : "无坐标，使用站点原点"}
 ${Object.entries(channels)
   .filter(([k]) => k in s)
   .map(([k, name]) => row(name, num(s[k], k === "soh" || k === "r_ohm_m" ? 8 : 3)))
   .join("")}
 ${s.assumed_r ? "电阻使用研究假设，长度单位未核定" : ""}
 ${s.zipv ? row("工业 ZIPV", s.zipv.map((v) => num(v, 2)).join(" · ")) : ""}
 ${s.connected != null ? row("电动车", s.connected ? "已连接" : "离站") : ""}</details>`;
}

function chart(points, values, title, num, color) {
  const valid = values.filter(Number.isFinite);
  if (!valid.length) return "";
  const low = Math.min(...valid),
    hi = Math.max(...valid),
    t0 = points[0].seconds,
    dt = points.at(-1).seconds - t0;
  const path = values
    .map((v, i) =>
      Number.isFinite(v)
        ? (Number.isFinite(values[i - 1]) ? "L" : "M") +
          (5 + (274 * (points[i].seconds - t0)) / (dt || 1)) +
          " " +
          (hi === low ? 21 : 38 - (34 * (v - low)) / (hi - low))
        : "",
    )
    .join(" ");
  return `<div class="spark"><small>${title}</small><strong>${num(values.at(-1), 3)}</strong>
 <svg viewBox="0 0 284 42" aria-label="${title}"><path d="M5 39H280 M5 21H280" stroke="#dce9eb" stroke-dasharray="3 4"/>
 <path d="${path}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round"/></svg>
 <small>${num(low, 3)} 至 ${num(hi, 3)} · ${num(t0 / 3600)}–${num((t0 + dt) / 3600)} h</small></div>`;
}
const option = (values, esc) =>
  values.map((k) => `<option value="${esc(k)}">${esc(k)}</option>`).join("");
function time(el, m, f, { run, esc, row, num, rate, setRate, read, stopRun, error }, ids) {
  const p = f.timeline,
    mins = m.step / 60;
  el.innerHTML = `<div class="modeCard">${m.branch ? "独立分支" : "当前实验"} · ${labels[f.mode]} · ${mins} min
 ${row("累计电压越限", num(f.violation_s / 60, 1) + " min")}</div>
 ${
   m.branch
     ? '<button id="resume">返回主实验</button>'
     : `<label class="row">物理间隔<select id="interval">${[1, 5, 15, 60].map((n) => `<option value="${n}" ${n === mins ? "selected" : ""}>${n} 分钟</option>`).join("")}</select></label><button id="newInterval">按此步长重开</button>
 <small>从零时刻开始。小时策略重开后转为手动，原生或规则控制保留。</small>`
 }
 <label class="row">连跑频率<select id="rate">${[1, 5, 20].map((n) => `<option value="${n}" ${n === rate ? "selected" : ""}>×${n}</option>`).join("")}</select></label>
 ${chart(
   p,
   p.map((v) => v.min_pu),
   "最低电压 pu",
   num,
   "#07897b",
 )}
 <select id="branchLine" aria-label="支路曲线">${option(ids("Line"), esc)}</select>
 <div id="plots"></div>
 ${Object.keys(p.at(-1).soc)
   .map((k) =>
     chart(
       p,
       p.map((v) => v.soc[k] * 100),
       esc(k) + " · SOC %",
       num,
       "#9272bf",
     ),
   )
   .join("")}
 <h3>历史与设备动作</h3>
 <input type="range" id="historyIndex" aria-label="历史时刻" min="0" max="${p.length - 1}" value="${p.length - 1}">
 <div id="past"></div>
 <button id="fullHistory">读取全帧</button>${m.branch ? "" : '<button id="fork">从此帧分支</button>'}
 <div id="pastReport"></div>
 <h3>区间事件</h3>
 <small>相对分钟，左闭右开。单负荷优先，天气事件须先启用天气。</small>
 ${f.events.map((v, i) => `<button data-drop="${i}">${esc(v.key)} · ${v.start / 60}–${v.end / 60} 分 · ${v.value} ×</button>`).join("")}
 <label class="row">目标<select id="evKey">${option(["Load.*", ...ids("Load").filter((k) => m.controls[k]), "sun", "speed", "ambient", "cloud", "direction", "rain"], esc)}</select></label>
 ${[
   ["evValue", "倍率或气象值", 0.85],
   ["evStart", "开始 min", f.seconds / 60],
   ["evEnd", "结束 min", f.seconds / 60 + mins],
 ]
   .map(
     ([k, title, v]) =>
       `<label class="row">${title}<input type="number" id="${k}" value="${v}" step="any"></label>`,
   )
   .join("")}
 <button id="schedule">添加事件</button>`;
  $("rate").onchange = (e) => setRate(+e.target.value);
  if ($("resume")) $("resume").onclick = () => run("resume");
  if ($("newInterval"))
    $("newInterval").onclick = () =>
      run("open", {
        network: m.network,
        wind: m.preset === "wind",
        weather: m.preset === "hybrid",
        edition: m.edition,
        carry: !!f.weather,
        mode: ["native", "rule"].includes(f.mode) ? f.mode : "manual",
        step_s: +$("interval").value * 60,
      });
  const cursor = $("historyIndex"),
    select = $("branchLine");
  let data = [];
  function hover() {
    const i = cursor.valueAsNumber,
      r = p[i],
      entry = data[i];
    $("past").innerHTML =
      row(
        num(r.seconds / 3600) + " h · " + labels[r.mode],
        num(r.min_pu, 4) + " pu · " + r.violations + " 越限",
      ) +
      row("当前支路 kW", num(entry?.p_kw)) +
      (entry
        ? `<details><summary>设备指令与区间奖励</summary><pre>${esc(JSON.stringify({ actions: entry.actions, settled: entry.settled }, null, 2))}</pre></details>`
        : "");
    $("pastReport").replaceChildren();
  }
  if (ids("Line").includes(branchLine)) select.value = branchLine;
  async function load() {
    const line = (branchLine = select.value);
    if (!line) return;
    try {
      const result = await read({ op: "study", kind: "timeline", line });
      if (!select.isConnected || line !== select.value) return;
      data = result.report.points;
      $("plots").innerHTML = chart(
        p,
        data.map((d) => d.p_kw),
        "端口 1 · kW",
        num,
        "#cf7433",
      );
      hover();
    } catch (e) {
      if (select.isConnected) error(e.message);
    }
  }
  select.onchange = load;
  cursor.oninput = hover;
  hover();
  load();
  if ($("fork")) $("fork").onclick = () => run("fork", { index: cursor.valueAsNumber });
  $("fullHistory").onclick = async () => {
    stopRun();
    const i = cursor.valueAsNumber;
    try {
      const { frame } = await read({ op: "history", index: i });
      if (cursor.isConnected && i === cursor.valueAsNumber)
        $("pastReport").innerHTML =
          `<details open><summary>历史量测 · 只读</summary><pre>${esc(JSON.stringify({ settled: frame.settled, events: frame.active_events, readings: frame.readings }, null, 2))}</pre></details>`;
    } catch (e) {
      error(e.message);
    }
  };
  $("schedule").onclick = () =>
    run("events", {
      events: [
        ...f.events,
        {
          key: $("evKey").value,
          value: $("evValue").valueAsNumber,
          start: $("evStart").valueAsNumber * 60,
          end: $("evEnd").valueAsNumber * 60,
        },
      ],
    });
  for (const b of el.querySelectorAll("[data-drop]"))
    b.onclick = () => run("events", { events: f.events.filter((_, i) => i !== +b.dataset.drop) });
}
const physicalNames = {
  latitude: "纬度 °",
  longitude: "经度 °",
  utc_offset: "UTC 偏移 h",
  day: "年积日",
  humidity: "湿度 %",
  m_per_unit: "每坐标单位 m",
  cloud_x: "云起点东 m",
  cloud_y: "云起点北 m",
  radius_m: "云半径 m",
  opacity: "云影 %",
  advection: "平流系数",
  shade: "遮挡 %",
  hub_m: "轮毂高度 m",
  wind_ref_m: "测风高度 m",
  wake: "尾流折减 %",
  bearing: "上游方位 °",
  soil_km_w: "土壤热阻 K·m/W",
  burial_m: "埋深 m",
  cable_j_mk: "热容 J/(m·K)",
  span_m: "档距 m",
  tension_kn: "水平张力 kN",
  limit_c: "导体温限 °C",
  hvac_target: "空调设温 °C",
  motor_pct: "电机份额 %",
  arrival: "到站 h",
  departure: "离站 h",
  v2g_kw: "车网功率 kW",
};
function physics(el, m, f, api, ids) {
  const { row, esc, run, num, error } = api,
    settings = f.physics;
  const solar = f.field?.["PVSystem.solar"],
    local = solar || Object.values(f.field || {})[0];
  el.innerHTML = `<div class="modeCard">${local ? "环境场已参与潮流" : "独立环境场 · 未启用"}${local ? row("云心 E / N · m", num(local.cloud_x_m, 0) + " / " + num(local.cloud_y_m, 0)) : ""}
 ${solar ? row("光伏辐照", num(solar.sun, 1) + " W/m²") : ""}</div>
 <p class="note">研究假设 C · 开启后改变线路、负荷和风光出力。热状态、寿命和电量仅随物理步进累计。选择设备查看局部量测。</p>
 <button id="enablePhysics" class="primary">应用耦合</button><button id="disablePhysics">关闭并清空热状态</button>
 <label class="row">站点<input id="site" value="${esc(settings.site || "示范站")}"></label>
 ${Object.entries(m.physics_limits)
   .map(
     ([k, [initial, low, high]]) =>
       `<label class="row">${physicalNames[k]}<input id="p-${k}" type="number" step="any" min="${low}" max="${high}" value="${settings[k] ?? initial}"></label>`,
   )
   .join("")}
 <label class="row">地下电缆<select id="cable"><option value="">无</option>${option(
   ids("Line").filter((k) => !m.devices[k].switch),
   esc,
 )}</select></label>
 <label class="row">EV 聚合储能<select id="ev"><option value="">无</option>${option(ids("Storage"), esc)}</select></label>
 <small>储能正值放电，负值充电。指定后仅在到离站区间生效。风光示例可显示局地出力。</small>
 <h3>站点数据</h3><small>导入带湿度序列的站点 JSON，仅限零时刻。派生或填补记录保留质量标记。</small><input type="file" id="station" accept=".json">`;
  for (const key of ["cable", "ev"]) $(key).value = settings[key] || "";
  $("enablePhysics").onclick = () =>
    run("physics", {
      settings: {
        ...Object.fromEntries(
          Object.keys(m.physics_limits).map((k) => [k, $("p-" + k).valueAsNumber]),
        ),
        ...(settings.humidity_series && $("p-humidity").valueAsNumber === settings.humidity
          ? { humidity_series: settings.humidity_series }
          : {}),
        site: $("site").value,
        cable: $("cable").value,
        ev: $("ev").value,
      },
    });
  $("disablePhysics").onclick = () => run("physics", { settings: null });
  $("station").onchange = async (e) => {
    try {
      const file = e.target.files[0];
      if (!file || file.size > 65536) throw Error("站点文件须小于 64 KiB");
      const { settings, series } = JSON.parse(await file.text());
      run("station", { settings, series });
    } catch (err) {
      error(err.message);
    }
  };
}
function studies(el, m, f, { read, esc, row, num, error, stopRun }, ids) {
  const methods = {
    compare: "同刻策略对照",
    ablate: "撤去一项动作",
    joint: "联合干预",
    sensitivity: "P / Q 灵敏度",
    outage: "支路 N−1",
    risk: "情景风险",
    opf: "离散局部最优潮流",
  };
  const controls = Object.keys(m.controls).filter(
    (k) => k.startsWith("RegControl.") || k.startsWith("Capacitor."),
  );
  const gen = (name, title, values) =>
    `<label class="row">${title}<select id="${name}">${option(values, esc)}</select></label>`;
  el.innerHTML = `<div class="modeCard">隔离复算 · 第 ${f.version} 帧<small>不推进当前时钟。对照组保持动作前档位和投切，储能待机。未核定线路不作可行承诺。</small></div>
 <select id="method">${Object.entries(methods)
   .map(([value, text]) => `<option value="${value}">${text}</option>`)
   .join("")}</select>
 <div id="spec"></div><button class="primary" id="compute">开始复算</button><div id="report"></div>`;
  const selector = $("method"),
    report = $("report");
  selector.value = method;
  function setup() {
    report.replaceChildren();
    method = selector.value;
    $("spec").innerHTML = {
      compare: "<small>各控制器使用相同输入，自独立会话求解。仅列出已绑定的模式。</small>",
      ablate: gen("omit", "保持不动", ["全部", ...Object.keys(f.decision?.commands || {})]),
      joint: `<small>设备与目标指令，使用档位索引、负荷倍率或 kW。</small><textarea id="joint">${esc(JSON.stringify(Object.fromEntries(controls.slice(0, 2).map((k) => [k, Math.max(0, f.values[k] - 1)])), null, 2))}</textarea>`,
      sensitivity:
        gen("bus", "目标母线", ids("Bus")) +
        gen("phase", "相别", []) +
        gen(
          "sourceLoad",
          "扰动负荷",
          ids("Load").filter((k) => m.controls[k]),
        ) +
        gen("studyLine", "支路", ids("Line")) +
        "<small>中心差分 ±1 kW 或 kvar。电流按端子导体顺序，电压单位 pu。</small>",
      outage: gen("studyLine", "退出支路", ids("Line")),
      risk: '<small>12 组种子样本，负荷 ±15%，合成天气增加扰动。失败不计入概率分母。</small><label class="row">种子<input id="seed" type="number" value="34"></label>',
      opf: `<small>最多四台，每台 ±1 档。先按断供与越限排序，再比较网损和动作等价代价。</small><label class="row">每档代价 kW<input type="number" id="price" step=".1" value=".3"></label>${controls.map((k, i) => `<label class="row">${esc(k)}<input type="checkbox" value="${esc(k)}" ${i < 3 ? "checked" : ""}></label>`).join("")}`,
    }[method];
    if ($("bus")) {
      const fill = () =>
        ($("phase").innerHTML = option(Object.keys(f.readings[$("bus").value].voltage), esc));
      $("bus").onchange = fill;
      fill();
    }
  }
  setup();
  selector.onchange = setup;
  $("compute").onclick = async (e) => {
    const btn = e.currentTarget;
    btn.disabled = selector.disabled = true;
    stopRun();
    report.textContent = "隔离求解中…";
    try {
      const args = { op: "study", kind: method };
      if (method === "ablate" && $("omit").selectedIndex) args.key = $("omit").value;
      if (method === "joint") args.changes = JSON.parse($("joint").value);
      if ($("studyLine")) args.line = $("studyLine").value;
      if (method === "sensitivity")
        Object.assign(args, {
          load: $("sourceLoad").value,
          bus: $("bus").value,
          phase: +$("phase").value,
        });
      if (method === "opf")
        Object.assign(args, {
          keys: [...$("spec").querySelectorAll("input:checked")].map((i) => i.value),
          price: $("price").valueAsNumber,
        });
      if (method === "risk") args.seed = $("seed").valueAsNumber;
      const { report: d } = await read(args);
      const summary = (name, r) =>
        `<div class="result"><strong>${esc(name)}</strong>${row("电压 pu", num(r.min_pu, 4) + " – " + num(r.max_pu, 4))}${row("越限 / 断电相点", r.violations + " / " + r.disconnected)}${row("网损 kW", num(r.loss_kw, 3))}${row("超参考 / 未核定线路", Object.keys(r.exceeded).length + " / " + r.unverified.length)}</div>`;
      let html = summary("当前帧", d.baseline);
      if (d.arms)
        for (const [mode, a] of Object.entries(d.arms)) html += summary(labels[mode], a.result);
      if (d.best)
        html +=
          row("收敛组合", d.solved) +
          summary(
            d.best.result.feasible ? "候选通过所查约束" : "候选仍有约束未核定或超限",
            d.best.result,
          ) +
          Object.entries(d.best.commands)
            .map(([k, v]) => row(k, v))
            .join("");
      if (d.held)
        html +=
          summary("撤去动作", d.held) +
          row("实际动作减少越限", d.reduced_violations) +
          row("降低网损 kW", num(d.saved_loss_kw));
      if (d.result) html += summary("试验后", d.result);
      if (d.derivative)
        for (const [k, v] of Object.entries(d.derivative))
          html +=
            row("ΔV / " + k, num(v.voltage_pu, 8)) +
            row("ΔI / " + k, v.currents_a.map((n) => num(n, 4)).join(" · "));
      if (d.samples)
        html +=
          row("有效样本", d.valid) +
          row("电压越限频率", d.fraction === null ? "无有效样本" : num(d.fraction * 100, 1) + "%");
      report.innerHTML =
        html +
        `<details><summary>完整结果与未解决约束</summary><pre>${esc(JSON.stringify(d, null, 2))}</pre></details>`;
    } catch (e) {
      report.textContent = e.message;
      error(e.message);
    } finally {
      btn.disabled = selector.disabled = false;
    }
  };
}
export function laboratory(el, m, f, api) {
  const ids = (kind) =>
    Object.keys(m.devices).filter(
      (k) => m.devices[k].kind === kind && m.devices[k].enabled !== false,
    );
  const pages = {
    time: ["时间轴", time],
    study: ["对照诊断", studies],
    physics: ["环境物理", physics],
  };
  function draw() {
    el.innerHTML = `<div class="labTabs">${Object.entries(pages)
      .map(
        ([k, [name]]) =>
          `<button class="${tab === k ? "primary" : ""}" data-page="${k}">${name}</button>`,
      )
      .join("")}</div><section id="experiment"></section>`;
    for (const b of el.querySelectorAll("[data-page]"))
      b.onclick = () => {
        tab = b.dataset.page;
        draw();
      };
    pages[tab][1]($("experiment"), m, f, api, ids);
  }
  draw();
}
