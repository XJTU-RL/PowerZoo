// 双端线路地图编辑：校验并提交至后端 /api op=model（复用 PR #97 模板）。
import { phases } from "./scene.js";

const NAME_RE = /^[a-z][a-z0-9_]{0,30}$/;
const esc = (v) =>
  String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

function busPhases(device) {
  return [...new Set((device?.nodes || []).filter((n) => n === 1 || n === 2 || n === 3))].sort(
    (a, b) => a - b,
  );
}

export function commonPhases(devices, bus1, bus2) {
  if (!bus1 || !bus2 || !devices[bus1] || !devices[bus2]) return [];
  const a = busPhases(devices[bus1]);
  const b = new Set(busPhases(devices[bus2]));
  return a.filter((n) => b.has(n));
}

export function phaseOptions(common) {
  const options = [];
  if (common.length === 3) options.push({ value: "123", label: "ABC 三相", phases: [1, 2, 3] });
  for (const n of common) {
    options.push({ value: String(n), label: phases[n] + " 相", phases: [n] });
  }
  return options;
}

export function validateLineDraft(model, draft) {
  const errors = [];
  const devices = model.devices || {};
  const d1 = devices[draft.bus1];
  const d2 = devices[draft.bus2];

  if (!draft.bus1 || d1?.kind !== "Bus") errors.push("请选择有效的起端母线。");
  if (!draft.bus2 || d2?.kind !== "Bus") errors.push("请选择有效的终端母线。");
  if (draft.bus1 && draft.bus2 && draft.bus1 === draft.bus2) {
    errors.push(`起端与终端不能是同一母线（${draft.bus1}）。`);
  }

  let common = [];
  if (d1?.kind === "Bus" && d2?.kind === "Bus" && draft.bus1 !== draft.bus2) {
    const kv1 = d1.base_kv;
    const kv2 = d2.base_kv;
    if (!Number.isFinite(kv1) || kv1 <= 0 || !Number.isFinite(kv2) || kv2 <= 0) {
      errors.push("线路端点缺少有效相地电压基准。");
    } else if (Math.abs(kv1 - kv2) > 1e-9 * Math.max(Math.abs(kv1), Math.abs(kv2))) {
      errors.push(`两端标称相地电压不匹配：${kv1.toFixed(4)} kV 与 ${kv2.toFixed(4)} kV。`);
    }

    common = commonPhases(devices, draft.bus1, draft.bus2);
    const fmt = (d) =>
      busPhases(d)
        .map((n) => phases[n])
        .join("") || "无";
    if (!common.length) {
      errors.push(
        `两端无共同可用相别：起端 ${draft.bus1}（${fmt(d1)}相）与终端 ${draft.bus2}（${fmt(d2)}相）不兼容。`,
      );
    } else {
      const allowed = new Set(phaseOptions(common).map((o) => o.value));
      if (!allowed.has(draft.phases)) {
        errors.push(`所选相别与两端共有相（${common.map((n) => phases[n]).join("")}）不兼容。`);
      }
    }
  }

  const name = (draft.name || "").trim();
  if (!NAME_RE.test(name)) {
    errors.push("线路名称须以小写字母开头，仅含小写字母、数字和下划线（1–31 位）。");
  } else if (devices["Line." + name]) {
    errors.push(`线路 Line.${name} 已存在，请更换名称。`);
  }

  if (draft.unit !== "km") {
    errors.push("当前后端双端线路教学模板仅支持单位 km。");
  }

  const length = Number(draft.length);
  if (draft.length === "" || !Number.isFinite(length) || length < 1e-7 || length > 1e7) {
    errors.push("线路长度需在 1e-7 至 1e7 km 之间。");
  }

  let normAmps = null;
  if (String(draft.normAmps ?? "").trim() !== "") {
    normAmps = Number(draft.normAmps);
    if (!Number.isFinite(normAmps) || normAmps < 0.1 || normAmps > 1e6) {
      errors.push("参考载流值 NormAmps 需在 0.1 至 1e6 A 之间。");
    }
  }

  const selectedPhases = [...(draft.phases || "")].map(Number);
  return {
    ok: errors.length === 0,
    errors,
    common,
    name,
    length,
    normAmps,
    phases: selectedPhases,
    phasesLabel: selectedPhases.map((n) => phases[n]).join("") || "未选择",
  };
}

export function buildLineChange(check) {
  const values = { Length: check.length };
  if (check.normAmps !== null) values.NormAmps = check.normAmps;
  return {
    kind: "Line",
    name: check.name,
    bus: check.bus1,
    bus2: check.bus2,
    phases: check.phases,
    values,
  };
}

export function renderLineEditor(el, model, draft, callbacks) {
  const buses = Object.entries(model.devices)
    .filter(([, d]) => d.kind === "Bus")
    .sort(([a], [b]) => a.localeCompare(b));

  const common = commonPhases(model.devices, draft.bus1, draft.bus2);
  const options = phaseOptions(common);
  if (options.length && !options.some((o) => o.value === draft.phases)) {
    draft.phases = options[0].value;
  } else if (!options.length) {
    draft.phases = "";
  }

  const busLabel = ([id, d]) =>
    `${id.slice(4)} · ${busPhases(d).map((n) => phases[n]).join("") || "无"}相 · ${Number.isFinite(d.base_kv) ? d.base_kv.toFixed(3) : "?"} kV`;

  el.innerHTML =
    '<p class="note">选择两端母线、共同可用相别与长度（km），在副本中重新建模并验证潮流。不自动生成孤岛或修改原始算例。</p>' +
    '<div id="linePickHint" class="note"></div>' +
    '<div class="flex"><button id="pickBus1" type="button"></button><button id="pickBus2" type="button"></button></div>' +
    '<label class="row">起端母线<select id="lineBus1" aria-label="起端母线"></select></label>' +
    '<label class="row">终端母线<select id="lineBus2" aria-label="终端母线"></select></label>' +
    '<label class="row">共同可用相别<select id="linePhases" aria-label="共同可用相别"></select></label>' +
    '<label class="row">线路名称<input id="lineName" placeholder="例如 studio_tie" maxlength="31"></label>' +
    '<div class="flex"><label id="lineLengthRow" class="row">长度<input id="lineLength" type="number" step="any" min="1e-7" max="1e7"></label>' +
    '<label class="row">单位<select id="lineUnit" aria-label="长度单位"><option value="km">km</option></select></label></div>' +
    '<label class="row">参考载流值 A（可选）<input id="lineNormAmps" type="number" step="any" min="0.1" max="1e6" placeholder="留空按后端默认"></label>' +
    '<section id="lineSummary" class="instrument"></section>' +
    '<div id="lineError" class="alert" role="alert" hidden></div>' +
    '<div class="flex"><button id="submitLine" class="primary" type="button">确认接入并求解</button><button id="cancelLine" type="button">取消</button></div>';

  const bus1El = el.querySelector("#lineBus1");
  const bus2El = el.querySelector("#lineBus2");
  const phaseEl = el.querySelector("#linePhases");
  const nameEl = el.querySelector("#lineName");
  const lenEl = el.querySelector("#lineLength");
  const unitEl = el.querySelector("#lineUnit");
  const ampsEl = el.querySelector("#lineNormAmps");
  const pick1Btn = el.querySelector("#pickBus1");
  const pick2Btn = el.querySelector("#pickBus2");
  const hintEl = el.querySelector("#linePickHint");
  const summaryEl = el.querySelector("#lineSummary");
  const errorEl = el.querySelector("#lineError");

  for (const selectEl of [bus1El, bus2El]) {
    selectEl.add(new Option("请选择母线", ""));
    for (const entry of buses) selectEl.add(new Option(busLabel(entry), entry[0]));
  }
  bus1El.value = draft.bus1 || "";
  bus2El.value = draft.bus2 || "";

  if (options.length) {
    for (const opt of options) phaseEl.add(new Option(opt.label, opt.value));
    phaseEl.value = draft.phases;
    phaseEl.disabled = false;
  } else {
    phaseEl.add(
      new Option(draft.bus1 && draft.bus2 ? "无共同可用相别" : "请先选择两端母线", ""),
    );
    phaseEl.disabled = true;
  }

  nameEl.value = draft.name ?? "";
  lenEl.value = draft.length ?? "0.25";
  unitEl.value = draft.unit || "km";
  ampsEl.value = draft.normAmps ?? "";

  const refreshVisuals = () => {
    const check = validateLineDraft(model, draft);
    const pickText =
      draft.picking === "bus1"
        ? "选点模式：请在左侧地图点击起端母线"
        : draft.picking === "bus2"
          ? "选点模式：请在左侧地图点击终端母线"
          : draft.pickNote || "可点击上方按钮从地图选点，或直接从下拉列表选择母线。";
    hintEl.textContent = pickText;
    pick1Btn.className = draft.picking === "bus1" ? "primary" : "";
    pick2Btn.className = draft.picking === "bus2" ? "primary" : "";
    pick1Btn.textContent =
      draft.picking === "bus1" ? "正在地图选起端…" : "地图选起端";
    pick2Btn.textContent =
      draft.picking === "bus2" ? "正在地图选终端…" : "地图选终端";

    const lenText = Number.isFinite(check.length) && draft.length !== "" ? `${check.length} ${draft.unit}` : "无效";
    const ampText =
      String(draft.normAmps ?? "").trim() === ""
        ? "未指定（按 OpenDSS 返回为准）"
        : Number.isFinite(check.normAmps)
          ? `${check.normAmps} A`
          : "无效";
    summaryEl.innerHTML =
      "<strong>确认前参数摘要</strong>" +
      `<div class="row"><span>起端母线</span><span>${esc(draft.bus1 || "未选择")}</span></div>` +
      `<div class="row"><span>终端母线</span><span>${esc(draft.bus2 || "未选择")}</span></div>` +
      `<div class="row"><span>接入相别</span><span>${esc(check.phasesLabel)}</span></div>` +
      `<div class="row"><span>长度与单位</span><span>${esc(lenText)}</span></div>` +
      `<div class="row"><span>参考载流值</span><span>${esc(ampText)}</span></div>` +
      '<small>后端教学模板默认每公里正序/对角参数：R=0.4 Ω/km · X=0.3 Ω/km · C=0 nF/km，不模拟互阻。</small>';

    const shownErrors = [...check.errors];
    if (draft.serverError) shownErrors.unshift(draft.serverError);
    if (shownErrors.length && (draft.attempted || draft.serverError || (draft.bus1 && draft.bus2))) {
      errorEl.hidden = false;
      errorEl.innerHTML = shownErrors.map((msg) => `<div>• ${esc(msg)}</div>`).join("");
    } else {
      errorEl.hidden = true;
      errorEl.textContent = "";
    }
    callbacks.onDraftChange({
      bus1: draft.bus1,
      bus2: draft.bus2,
      valid: check.ok,
    });
  };

  pick1Btn.onclick = () => {
    draft.picking = draft.picking === "bus1" ? null : "bus1";
    draft.pickNote = "";
    refreshVisuals();
  };
  pick2Btn.onclick = () => {
    draft.picking = draft.picking === "bus2" ? null : "bus2";
    draft.pickNote = "";
    refreshVisuals();
  };

  bus1El.onchange = () => {
    draft.bus1 = bus1El.value;
    draft.serverError = "";
    draft.pickNote = "";
    renderLineEditor(el, model, draft, callbacks);
  };
  bus2El.onchange = () => {
    draft.bus2 = bus2El.value;
    draft.serverError = "";
    draft.pickNote = "";
    renderLineEditor(el, model, draft, callbacks);
  };
  phaseEl.onchange = () => {
    draft.phases = phaseEl.value;
    draft.serverError = "";
    refreshVisuals();
  };
  nameEl.oninput = () => {
    draft.name = nameEl.value.trim();
    draft.serverError = "";
    refreshVisuals();
  };
  lenEl.oninput = () => {
    draft.length = lenEl.value;
    draft.serverError = "";
    refreshVisuals();
  };
  ampsEl.oninput = () => {
    draft.normAmps = ampsEl.value;
    draft.serverError = "";
    refreshVisuals();
  };

  el.querySelector("#cancelLine").onclick = callbacks.onCancel;
  el.querySelector("#submitLine").onclick = () => {
    draft.attempted = true;
    draft.serverError = "";
    const check = validateLineDraft(model, draft);
    refreshVisuals();
    if (!check.ok) return;
    callbacks.onSubmit(buildLineChange({ ...check, bus1: draft.bus1, bus2: draft.bus2 }));
  };

  refreshVisuals();
}
