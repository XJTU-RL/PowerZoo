import { feederProfile } from "./feeder-protocol.js";
import { inputName, swapLabel } from "./matrix59.js";
// 目录只做索引。完整性、计量口径及频率匹配由加载器在实际使用前校验。
const limit = 64 * 1024 * 1024;
const headerBytes = 64 * 1024;
const pathOf = (file) => file.webkitRelativePath || file.name;
const traceName = /\.jsonl?(\.gz)?$/i;
const frequencyName = /^step\d+(?:[._]\d+)?\.csv$/;
const order = new Intl.Collator("zh-CN", { numeric: true });
const missing = "—";
const value = (v) =>
  typeof v === "string" || Number.isFinite(v) ? v : undefined;

export async function fingerprint(file) {
  if (file.size > limit) throw Error("文件超过 64 MiB");
  if (!globalThis.crypto?.subtle)
    throw Error("请通过 localhost 或 HTTPS 使用文件指纹");
  const digest = await crypto.subtle.digest(
    "SHA-256",
    await file.arrayBuffer(),
  );
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
}

// 仅关联同一次选择、同一相对目录的清单。清单中的指标属于文件声明。
export async function manifests(files) {
  const directories = new Map();
  for (const file of files) {
    if (
      !["design.json", "results.json", "test.json", "panel.json"].includes(
        file.name,
      ) ||
      file.size > 4 * 1024 * 1024
    )
      continue;
    const path = pathOf(file).slice(0, -file.name.length);
    const map = directories.get(path) ?? new Map();
    directories.set(path, map);
    if (map.has(file.name)) {
      map.set(file.name, null);
      continue;
    }
    try {
      map.set(file.name, JSON.parse(await file.text()));
    } catch {
      map.set(file.name, null);
    }
  }
  return (file) => {
    const map = directories.get(pathOf(file).slice(0, -file.name.length));
    const test = map?.get(
      /^(swap|pq)-/.test(file.name) ? "panel.json" : "test.json",
    );
    const entry =
      map?.get("results.json")?.[file.name.replace(/\.jsonl?(\.gz)?$/i, "")] ??
      (Array.isArray(test) ? test.find((e) => e?.file === file.name) : null);
    if (!/^[0-9a-f]{64}$/i.test(entry?.sha256)) return null;
    const design = map.get("design.json");
    return { entry, design };
  };
}
export async function verifyFile(file, expected) {
  const digest = await fingerprint(file);
  if (expected && digest !== expected.toLowerCase())
    throw Error(file.name + " 的 SHA-256 与目录清单不符");
  return digest;
}

async function prefix(file) {
  if (file.size > limit) throw Error("文件超过 64 MiB");
  let stream = file.stream();
  if (/\.gz$/i.test(file.name))
    stream = stream.pipeThrough(new DecompressionStream("gzip"));
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let text = "",
    remaining = headerBytes;
  try {
    while (remaining > 0) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value.subarray(0, remaining), { stream: true });
      remaining -= value.length;
      if (
        /\.jsonl/i.test(file.name)
          ? text.includes("\n")
          : /[,{]\s*"rows"\s*:\s*\[/.test(text)
      )
        break;
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
  return text.trimStart();
}

// 只解析有完整边界的元数据。拒绝将正文里的策略名误认为顶层信息。
export async function inspectTrace(file) {
  const text = await prefix(file);
  const lines = /\.jsonl(\.gz)?$/i.test(file.name);
  if (lines) {
    const row = JSON.parse(text.split("\n", 1)[0]);
    if (row?.phase !== "manifest") return null;
    if (row.schema === "powerzoo.lfc.display.v1") {
      if (
        !["coi", "bus8"].includes(row.frequency_source) ||
        typeof row.arm !== "string"
      )
        return null;
      return {
        format: "Display v1",
        source: row.frequency_source === "bus8" ? "原生 Bus8" : "三机等值 COI",
        algorithm: row.arm,
        scenario: value(row.case),
        step: value(row.step_mw),
        reserve: value(row.contract_mw),
        version: value(row.study_commit),
        seed: value(row.seed),
      };
    }
    if (row.schema == null && row.identity) {
      const id = row.identity;
      return {
        format: "逐秒 JSONL",
        source: "原生回放",
        algorithm: value(id.arm),
        scenario: value(id.case?.index),
        seed: value(id.seed),
        version: value(id.source_git),
      };
    }
    return null;
  }
  // R5.9 的协议标记在大数组之后，目录仅索引头部，完整读取时再核验。
  const sitePos = text.search(/,\s*"sites"\s*:\s*\[\s*\[/);
  if (sitePos > 0 && !text.slice(0, sitePos).includes('"rows"')) {
    const head = JSON.parse(text.slice(0, sitePos) + "}");
    if (feederProfile(head).frozenSwap) {
      const algorithm = swapLabel(head);
      if (
        !algorithm ||
        head.source !== "external-bus8" ||
        !Array.isArray(head.action) ||
        !head.metrics
      )
        return null;
      return {
        format: feederProfile(head).label,
        externalFingerprint: true,
        source: "外部 Bus8 · 非闭环",
        algorithm,
        seed: head.seed,
        scenario: head.case,
        step: head.step,
        frequency: inputName(head.step),
      };
    }
    const scenario = /^p(\d+)-c(\d+)$/.exec(head.scenario);
    const label = /^(both|pair|physics|random)-(\d+)$/.exec(head.label);
    if (
      !scenario ||
      !label ||
      !Array.isArray(head.action) ||
      typeof head.plan !== "string"
    )
      return null;
    return {
      format: "R5.9",
      source: "外部 Bus8 · " + head.plan,
      algorithm: label[1],
      seed: label[2],
      scenario: +scenario[2],
      step: +scenario[1],
      frequency: "step" + scenario[1] + ".csv",
      version: head.study_commit,
    };
  }
  const pos = text.search(/,\s*"rows"\s*:\s*\[/);
  if (pos < 0) return null;
  const header = JSON.parse(text.slice(0, pos) + "}");
  if (
    !Number.isFinite(header.step_mw) ||
    !Number.isInteger(header.case) ||
    typeof header.policy !== "string"
  )
    return null;
  const external = header.source === "external-bus8";
  if (
    (header.protocol != null && (!external || header.protocol !== "r57")) ||
    (header.source != null && !external)
  )
    return null;
  const match = /^(.+)-(\d+)$/.exec(header.policy);
  return {
    format: header.protocol === "r57" ? "R5.7" : external ? "R5.6" : "R5.5",
    source: "外部 Bus8 · 非闭环",
    algorithm: match?.[1] ?? header.policy,
    scenario: header.case,
    seed: value(header.controller?.seed) ?? match?.[2],
    step: header.step_mw,
    reserve: value(header.reserve_mw),
    version: value(header.study_commit),
    frequency: "step" + header.step_mw + ".csv",
  };
}

export function filterRecords(records, query, format, algorithm, sort) {
  const words = query.toLowerCase().trim().split(/\s+/);
  const matches = records.filter(
    (row) =>
      (!format || row.format === format) &&
      (!algorithm || row.algorithm === algorithm) &&
      words.every((w) =>
        [
          pathOf(row.file),
          row.format,
          row.algorithm,
          row.seed,
          row.scenario,
          row.step,
          row.reserve,
          row.source,
          row.version,
          row.digest,
        ].some((v) => v != null && String(v).toLowerCase().includes(w)),
      ),
  );
  return matches.sort(
    (a, b) =>
      order.compare(a[sort] ?? "", b[sort] ?? "") ||
      order.compare(pathOf(a.file), pathOf(b.file)),
  );
}

function element(parent, tag, cls = "", text) {
  const node = document.createElement(tag);
  node.className = cls;
  if (text != null) node.textContent = text;
  parent.append(node);
  return node;
}
function options(select, rows, key, title) {
  const previous = select.value;
  const values = [...new Set(rows.map((r) => r[key]).filter(Boolean))].sort(
    order.compare,
  );
  select.replaceChildren(
    new Option(title, ""),
    ...values.map((v) => new Option(v, v)),
  );
  if (values.includes(previous)) select.value = previous;
}

// 其他工作台可注入自己的 inspect(file) 和扩展名过滤函数，保留目录与槽位控件。
export function createCatalog(
  root,
  onLoad,
  { inspect = inspectTrace, accept = (file) => traceName.test(file.name) } = {},
) {
  root.classList.add("exp-catalog");
  root.innerHTML = `
    <div class="ec-tools">
      <button class="ec-add" type="button">选择实验目录</button>
      <input type="file" webkitdirectory multiple hidden aria-label="实验目录"/>
      <button type="button">添加文件</button>
      <input type="file" multiple hidden aria-label="实验文件"/>
      <button type="button">清空目录</button>
      <small>仅在本机读取 · 可一并选择 step*.csv · 分配时完整校验</small>
    </div>
    <div class="ec-tools">
      <input type="search" placeholder="搜索文件、算法、种子或版本" aria-label="搜索实验"/>
      <select aria-label="轨迹格式"></select><select aria-label="实验算法"></select>
      <select aria-label="实验排序"><option value="name">按文件名</option><option value="algorithm">按算法</option><option value="step">按扰动</option><option value="scenario">按工况</option><option value="seed">按种子</option></select>
    </div>`;
  const [folder, files, clear] = root.querySelectorAll("button");
  const [directory, multiple, search] = root.querySelectorAll("input");
  if (!("webkitdirectory" in directory)) folder.hidden = true;
  const [format, algorithm, sort] = root.querySelectorAll("select");
  const note = element(root, "p", "ec-note");
  const status = element(root, "div", "ec-status");
  status.setAttribute("role", "status");
  const list = element(root, "div", "ec-list");
  const footer = element(root, "div", "ec-tools");
  const prev = element(footer, "button", "", "上一页"),
    pageLabel = element(footer, "small"),
    next = element(footer, "button", "", "下一页");
  const rows = [],
    inputs = [],
    attachments = [];
  let page = 0,
    generation = 0,
    scanning = false,
    loading = false,
    skipped = 0;
  const size = 8;
  function locks() {
    folder.disabled = files.disabled = scanning || loading;
    clear.disabled = loading;
    list
      .querySelectorAll(".ec-slot")
      .forEach((b) => (b.disabled = loading || scanning));
  }
  function render() {
    const results = filterRecords(
      rows,
      search.value,
      format.value,
      algorithm.value,
      sort.value,
    );
    const pages = Math.ceil(results.length / size);
    page = Math.max(0, Math.min(page, pages - 1));
    list.replaceChildren();
    note.textContent = `匹配 ${results.length} / ${rows.length} 条轨迹 · ${inputs.length} 份频率文件 · ${attachments.length} 份 JSON 可供配置匹配 · ${skipped} 项未列为轨迹或频率`;
    footer.hidden = pages <= 1;
    prev.disabled = page === 0;
    next.disabled = page + 1 >= pages;
    pageLabel.textContent = `${page + 1} / ${pages}`;
    for (const row of results.slice(page * size, (page + 1) * size)) {
      const item = element(list, "div", "ec-row");
      const main = element(item, "div", "ec-main");
      element(main, "b", "", row.algorithm ?? missing);
      element(main, "small", "", pathOf(row.file));
      const info = element(item, "div", "ec-info");
      element(
        info,
        "div",
        "",
        [
          row.format,
          row.source,
          "版本 " +
            (row.version != null ? String(row.version).slice(0, 10) : missing),
        ].join(" · "),
      );
      element(
        info,
        "small",
        "",
        [
          "工况 " + (row.scenario ?? missing),
          "种子 " + (row.seed ?? missing),
          row.step != null ? row.step + " MW 扰动" : null,
          row.reserve != null ? "备用 " + row.reserve + " MW" : null,
        ]
          .filter(Boolean)
          .join(" · "),
      );
      const entry = row.manifest?.entry;
      const design = row.manifest?.design;
      if (entry) {
        const stats = entry.metrics ?? entry;
        const metrics = [
          ["mean_mw", "均值"],
          ["shortfall_mw", "欠交"],
          ["surplus_mw", "超交"],
          ["loss_mw", "网损"],
          ["peak_mw", "峰值"],
        ]
          .filter(([k]) => Number.isFinite(stats[k]))
          .map(([k, n]) => n + " " + stats[k].toFixed(4) + " MW");
        if (metrics.length)
          element(info, "small", "ec-stats", "清单 · " + metrics.join(" · "));
      }
      const controls = element(item, "div", "ec-controls");
      const matching = inputs.filter((file) => file.name === row.frequency);
      let freq;
      if (matching.length) {
        freq = element(controls, "select");
        freq.setAttribute(
          "aria-label",
          "为 " + row.file.name + " 选择无支援输入",
        );
        freq.add(new Option("不附加频率", ""));
        matching.forEach((file, i) =>
          freq.add(new Option(pathOf(file), String(i))),
        );
        if (matching.length === 1) freq.value = "0";
      }
      const hash = element(controls, "button", "", "SHA-256");
      const details = element(item, "code", "ec-hash");
      details.hidden = true;
      hash.onclick = async () => {
        if (!details.hidden) {
          details.hidden = true;
          return;
        }
        hash.disabled = true;
        try {
          row.digest ??= await verifyFile(row.file, entry?.sha256);
          details.textContent =
            "原文件 SHA-256 · " +
            row.digest +
            (entry ? " · 与清单一致" : "") +
            (row.version ? " · 研究版本 " + row.version : "") +
            [
              ["平台版本", design?.platform],
              ["上层模型", design?.models?.upper],
              ["下层模型", design?.models?.lower],
              ["检查点", entry?.checkpoint],
              ["策略指纹", entry?.policy?.length === 64 ? entry.policy : null],
            ]
              .filter(([, v]) => typeof v === "string")
              .map(([n, v]) => " · " + n + " " + v)
              .join("");
        } catch (e) {
          details.textContent = e.message;
        }
        details.hidden = false;
        hash.disabled = false;
      };
      for (const [slot, label] of [..."ABCD"].entries()) {
        const button = element(controls, "button", "ec-slot", label);
        button.title = "载入 " + label + " · " + row.file.name;
        button.onclick = async () => {
          if (loading || scanning) return;
          loading = true;
          locks();
          status.textContent = "正在载入 " + row.file.name;
          const csv = freq?.value ? matching[Number(freq.value)] : null;
          try {
            if (entry) row.digest ??= await verifyFile(row.file, entry.sha256);
            const expected = design?.references?.[row.step]?.sha256;
            if (csv && typeof expected === "string")
              await verifyFile(csv, expected);
            await onLoad(row.file, slot, csv);
            status.textContent =
              "已载入 " +
              label +
              " · " +
              row.file.name +
              (csv ? " · " + pathOf(csv) : "") +
              (entry ? " · 轨迹与清单一致" : "") +
              (row.externalFingerprint && csv
                ? typeof expected === "string"
                  ? " · 频率指纹与清单一致"
                  : " · 已核对时钟与订单，频率指纹未核验"
                : "");
          } catch (e) {
            status.textContent = "载入失败 · " + e.message;
          } finally {
            loading = false;
            locks();
          }
        };
      }
    }
    locks();
  }
  function resetFilters() {
    options(format, rows, "format", "全部格式");
    options(algorithm, rows, "algorithm", "全部算法");
    page = 0;
    render();
  }
  async function add(selection) {
    if (loading || scanning) return;
    const token = ++generation;
    scanning = true;
    locks();
    let count = 0;
    try {
      const lookup = await manifests(selection);
      for (const file of selection) {
        if (token !== generation) return;
        if (
          (/\.json$/i.test(file.name) || file.type === "application/json") &&
          file.size <= limit
        )
          attachments.push(file);
        if (frequencyName.test(file.name) && file.size <= 1024 * 1024)
          inputs.push(file);
        else if (accept(file)) {
          try {
            const meta = await inspect(file);
            if (token !== generation) return;
            if (meta) {
              const manifest = lookup(file);
              rows.push({
                ...meta,
                file,
                manifest,
                version: meta.version ?? value(manifest?.design?.study),
              });
            } else skipped++;
          } catch {
            if (token !== generation) return;
            skipped++;
          }
        } else skipped++;
        if (++count % 10 === 0) {
          status.textContent = `正在索引 ${count} / ${selection.length}`;
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
      }
      if (token === generation)
        status.textContent = rows.length
          ? "选择 A 作为基准，B、C、D 用于对比。更换 A 将清除对照。多份同名频率需手动选择。"
          : "未发现兼容轨迹，可继续添加文件。";
    } finally {
      if (token === generation) {
        scanning = false;
        resetFilters();
      }
    }
  }
  folder.onclick = () => directory.click();
  files.onclick = () => multiple.click();
  for (const input of [directory, multiple])
    input.onchange = () => {
      const selection = Array.from(input.files);
      input.value = "";
      add(selection);
    };
  clear.onclick = () => {
    generation++;
    scanning = false;
    rows.length = inputs.length = attachments.length = skipped = 0;
    search.value = status.textContent = "";
    resetFilters();
  };
  search.oninput =
    format.onchange =
    algorithm.onchange =
    sort.onchange =
      () => {
        page = 0;
        render();
      };
  prev.onclick = () => {
    page--;
    render();
  };
  next.onclick = () => {
    page++;
    render();
  };
  resetFilters();
  return () => {
    if (scanning || loading) throw Error("请等待实验文件载入完成");
    const token = generation;
    return {
      rows: rows.slice(),
      inputs: inputs.slice(),
      attachments: attachments.slice(),
      current: () => token === generation,
    };
  };
}
