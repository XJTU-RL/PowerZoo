// 固有参数操作创建新模型，运行指令留在原来的手动控制面板。
import { windingEditor, curveEditor, CURVE_SPECS, loadCurveEditor } from "./equipment.js";
const $ = (id) => document.getElementById(id);
export function editor(el, model, key, apply, presets = [], onOpenLineEditor = null) {
  const d = model.devices[key],
    current = model.parameters[key];
  const patch = (change) => {
    if (!model.provenance)
      return apply({ ...model.plan, changes: [...model.plan.changes, change] });
    const evidence = {
      grade: $("ratingGrade").value,
      document: $("documentRef").value.trim() || "本地实验参数",
      reviewer: $("reviewedBy").value.trim() || "未核验",
    };
    return apply({ ...model.plan, changes: [...model.plan.changes, { ...change, evidence }] });
  };
  const section = document.createElement("details");
  section.id = "design";
  section.innerHTML =
    '<summary>设备建模 · 固有属性</summary><p class="note">在副本中重编译。成功后从零时刻开始，清空运行历史。原始文件保持不变。</p>';
  if (model.parameter_file)
    section.querySelector("p").textContent += " 成功后自动写入 " + model.parameter_file + "。";
  el.append(section);
  if (current) {
    const fieldSpec = model.device_fields?.[d.device_type] || model.fields[d.kind];
    const inputs = [];
    for (const [field, [label, unit, min, max]] of Object.entries(fieldSpec)) {
      if (!Number.isFinite(current[field])) continue;
      const line = document.createElement("label");
      line.className = "row";
      const input = document.createElement("input");
      input.type = "number";
      input.required = true;
      input.step = ["Model", "NumSteps"].includes(field) ? 1 : "any";
      input.min = min;
      input.max = max;
      input.value = current[field];
      input.dataset.field = field;
      line.append(label + " · " + (field === "Length" ? current.units : unit), input);
      input.title = field + " · " + min + " – " + max;
      inputs.push(input);
      section.append(line);
    }
    const windings = windingEditor(section, model.winding_fields, current);
    const curves = (CURVE_SPECS[d.kind] ?? []).map((spec) =>
      curveEditor(section, current[spec.key], spec, current),
    );
    const loadCurve = d.kind === "Load" ? loadCurveEditor(section, current.load_curve) : () => true;
    const matrices = new Map();
    for (const [name, unit] of Object.entries(model.matrices)) {
      if (!current[name]) continue;
      const group = document.createElement("details");
      const title = document.createElement("summary");
      title.textContent =
        name + " · " + unit + "/" + (current.units === "none" ? "模型长度单位" : current.units);
      group.append(title, "按端口 1 导体顺序编辑对称矩阵下三角。修改将展开本线路的 LineCode。");
      const cells = [];
      for (let i = 0; i < d.phases; i++)
        for (let j = 0; j <= i; j++) {
          const item = document.createElement("label");
          item.className = "row";
          const input = document.createElement("input");
          input.type = "number";
          input.step = "any";
          input.required = true;
          input.dataset.cell = name + cells.length;
          input.value = current[name][cells.length];
          item.append("ABC"[d.nodes[i] - 1] + " · " + "ABC"[d.nodes[j] - 1], input);
          cells.push(input);
          group.append(item);
        }
      matrices.set(name, cells);
      section.append(group);
    }
    if (d.kind === "RegControl") section.append("自动调节参数仅在原生自动模式下参与求解。");
    section.append("其余原生属性仅供查阅。");
    const save = document.createElement("button");
    save.id = "editModel";
    save.className = "primary";
    save.textContent = "重新建模并求解";
    save.onclick = () => {
      const values = {};
      if (!windings(values) || curves.some((read) => !read(values)) || !loadCurve(values)) return;
      for (const input of inputs) {
        if (!input.reportValidity()) return;
        const name = input.dataset.field;
        if (input.valueAsNumber !== current[name]) values[name] = input.valueAsNumber;
      }
      for (const [name, cells] of matrices) {
        if (cells.some((c) => !c.reportValidity())) return;
        const triangle = cells.map((c) => c.valueAsNumber);
        if (triangle.some((v, i) => v !== current[name][i])) values[name] = triangle;
      }
      if (Object.keys(values).length) patch({ id: key, values });
    };
    section.append(save);
  }
  if (d.kind === "Bus") {
    section.open = true;
    section.insertAdjacentHTML(
      "beforeend",
      '<p>在本母线新增设备</p><div class="flex"><select id="addKind" aria-label="设备模板"></select><select id="addPhase" aria-label="接入相"></select></div><input id="addName" placeholder="英文名称，例如 park1" maxlength="31"><button class="primary" id="addDevice">接入并求解</button>',
    );
    for (const kind of Object.keys(model.templates))
      $("addKind").add(
        new Option(
          {
            Load: "负荷",
            Capacitor: "电容",
            Storage: "储能",
            Transformer: "配电变压器",
            SVG: "SVG 静止无功发生器",
            VariableLoad: "可变负荷（24 h 曲线）",
          }[kind] || kind,
          kind,
        ),
      );
    if (onOpenLineEditor) $("addKind").add(new Option("双端线路", "Line"));
    const count = document.createElement("select");
    count.id = "windings";
    count.setAttribute("aria-label", "绕组数");
    count.add(new Option("双绕组 · Δ / Y", "2"));
    count.add(new Option("三绕组 · Δ / Y / Y", "3"));
    $("addName").before(count);
    const preset = document.createElement("select");
    preset.id = "preset";
    preset.setAttribute("aria-label", "设备资产");
    $("addName").before(preset);
    const hints = document.createElement("p");
    hints.className = "note";
    $("addName").before(hints);
    $("addKind").onchange = () => {
      preset.replaceChildren(new Option("标准模板", ""));
      presets.forEach((p, i) => {
        if (p.kind === $("addKind").value) preset.add(new Option(p.name, i));
      });
      preset.hidden = preset.length === 1;
      preset.onchange();
    };
    preset.onchange = () => {
      const kind = $("addKind").value;
      const line = kind === "Line";
      const transformer = kind === "Transformer";
      count.hidden = !transformer;
      $("addPhase").hidden = line;
      $("addName").hidden = line;
      $("addPhase").disabled = transformer || line;
      $("addDevice").textContent = line ? "打开双端线路编辑" : "接入并求解";
      if (line) {
        hints.textContent =
          "需在沙盘选择起端与终端母线、共同可用相别和长度（km）。点击下方按钮进入双端线路编辑。";
        return;
      }
      if (transformer) {
        $("addPhase").value = "123";
        hints.textContent =
          "需 ABC 三相。新增 500 kVA 变压器，自动生成 0.48 kV 母线 名称_lv，三绕组另建 名称_aux。点击新母线可接入负荷或储能。";
        return;
      }
      if (kind === "VariableLoad") {
        hints.textContent =
          "基准 60 kW / 20 kvar（Model=1），挂接 24 点逐小时倍率曲线（1 h 间隔，固定功率因数 Q 同倍率缩放）。接入后可在设备详情调整基准与曲线。";
        return;
      }
      const fields = presets[preset.value]?.values;
      const fieldSpec = model.device_fields?.[kind.toLowerCase()] || model.fields[kind] || {};
      hints.textContent =
        Object.entries({ ...model.templates[kind], ...fields })
          .filter(([k]) => fieldSpec[k])
          .map(([k, v]) => {
            const [label, unit] = fieldSpec[k];
            return label + " " + v + " " + unit;
          })
          .join(" · ") + "。接入后可在设备详情中调整。";
    };
    const ns = d.nodes.filter((n) => [1, 2, 3].includes(n)).sort();
    if (ns.length === 3) $("addPhase").add(new Option("ABC 三相", "123"));
    for (const n of ns) $("addPhase").add(new Option("ABC"[n - 1] + " 相", n));
    $("addKind").onchange();
    $("addDevice").onclick = () => {
      if ($("addKind").value === "Line" && onOpenLineEditor) {
        onOpenLineEditor(key);
        return;
      }
      const device = {
        kind: $("addKind").value,
        name: $("addName").value.trim(),
        bus: key,
        phases: [...$("addPhase").value].map(Number),
      };
      if (device.kind === "Transformer") device.windings = Number(count.value);
      const asset = presets[preset.value];
      if (!asset) return patch(device);
      patch({ ...device, values: asset.values });
    };
  }
  if (model.provenance)
    section.insertAdjacentHTML(
      "beforeend",
      `<fieldset class="physical"><legend>本次修改来源 · 默认为研究假设</legend>
  <label class="row">用户声明<select id="ratingGrade"><option value="C">C · 研究假设</option><option value="B">B · 标准引用</option><option value="A">A · 工程核验</option></select></label>
  <label class="row">参考文档<input id="documentRef" maxlength="200"></label>
  <label class="row">核验人<input id="reviewedBy" maxlength="200"></label><small>A 与 B 须填两项，平台不代为认证。</small></fieldset>`,
    );
  section.insertAdjacentHTML(
    "beforeend",
    "<hr><strong>模型方案 · " +
      model.plan.changes.length +
      ' 项修改</strong><div><button id="revertModel">撤回建模</button><button id="baseModel">恢复原模型</button></div><button id="saveModel">保存 JSON</button><button id="loadModel">加载方案</button><input type="file" id="planFile" accept=".json" hidden><small id="planError"></small>',
  );
  $("baseModel").disabled = $("revertModel").disabled = !model.plan.changes.length;
  $("revertModel").onclick = () =>
    apply({ ...model.plan, changes: model.plan.changes.slice(0, -1) });
  $("baseModel").onclick = () => apply({ ...model.plan, changes: [] });
  $("saveModel").onclick = () => {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(model.plan, null, 2)], { type: "application/json" }),
    );
    link.download = model.network + "-model.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  $("loadModel").onclick = () => $("planFile").click();
  $("planFile").onchange = async (e) => {
    try {
      const file = e.target.files[0];
      if (file.size > 65536) throw Error("文件过大");
      await apply(JSON.parse(await file.text()));
    } catch (err) {
      section.querySelector("#planError").textContent = err.message;
    }
  };
}
