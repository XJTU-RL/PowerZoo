// 配置仅引用用户重新选择的本地文件，不请求路径、不缓存实验原件。
import { fingerprint } from "./experiment-catalog.js";

const schema = "powerzoo.studio.layout.v1";
function check(valid) {
  if (!valid) throw Error("对比配置格式或屏号无效");
}
function fileLabel(ref) {
  check(
    typeof ref?.name === "string" &&
      ref.name.length > 0 &&
      !/[\\/]/.test(ref.name) &&
      Number.isSafeInteger(ref.size) &&
      ref.size > 0 &&
      /^[a-f0-9]{64}$/.test(ref.sha256),
  );
}
function validate(doc) {
  check(
    doc?.schema === schema &&
      Array.isArray(doc.runs) &&
      doc.runs.length >= 1 &&
      doc.runs.length <= 4,
  );
  const slots = new Set();
  for (const run of doc.runs) {
    check(
      Number.isInteger(run?.slot) &&
        run.slot >= 0 &&
        run.slot <= 3 &&
        !slots.has(run.slot),
    );
    slots.add(run.slot);
    fileLabel(run.trace);
    if (run.frequency !== null) fileLabel(run.frequency);
  }
  check(
    slots.has(0) &&
      slots.has(doc.decision) &&
      Number.isSafeInteger(doc.sample) &&
      doc.sample >= 0,
  );
  check(
    doc.runs.length === 1
      ? doc.pair === null
      : Array.isArray(doc.pair) &&
          doc.pair.length === 2 &&
          doc.pair[0] !== doc.pair[1] &&
          doc.pair.every((s) => slots.has(s)),
  );
}
function digests() {
  const cache = new Map();
  return (file) => {
    if (!cache.has(file)) cache.set(file, fingerprint(file));
    return cache.get(file);
  };
}
export async function packLayout(runs, { sample, pair, decision, view }) {
  const digest = digests();
  async function describe(file) {
    if (!file) throw Error("请先载入本地实验轨迹");
    return { name: file.name, size: file.size, sha256: await digest(file) };
  }
  const doc = { schema, sample, pair, decision, view, runs: [] };
  for (const { slot, trace, frequency } of runs) {
    doc.runs.push({
      slot,
      trace: await describe(trace),
      frequency: frequency ? await describe(frequency) : null,
    });
  }
  validate(doc);
  return doc;
}

export async function resolveLayout(doc, { rows, inputs }) {
  validate(doc);
  const digest = digests();
  async function find(ref, files, slot) {
    const name = String.fromCharCode(65 + slot) + " 屏 · " + ref.name;
    let found = false;
    for (const file of files) {
      if (file.name !== ref.name) continue;
      found = true;
      if (file.size === ref.size && (await digest(file)) === ref.sha256)
        return file;
    }
    throw Error(name + (found ? " 与配置指纹不符" : " 尚未添加到实验目录"));
  }
  const runs = [];
  for (const run of doc.runs) {
    const { slot, trace, frequency } = run;
    const file = await find(
      trace,
      rows.map((r) => r.file),
      slot,
    );
    const row = rows.find((r) => r.file === file);
    const csv = frequency ? await find(frequency, inputs, slot) : null;
    const manifest = row.manifest;
    const expected = manifest?.design?.references?.[row.step]?.sha256;
    if (
      (manifest?.entry &&
        manifest.entry.sha256.toLowerCase() !== trace.sha256) ||
      (csv &&
        typeof expected === "string" &&
        frequency.sha256 !== expected.toLowerCase())
    )
      throw Error(file.name + " 与实验目录清单不符");
    runs.push({ slot, file, csv });
  }
  return runs.sort((a, b) => a.slot - b.slot);
}

export function layoutControls(root, save, restore) {
  root.innerHTML = `<div class="ec-tools"><button type="button">保存对比配置</button><button type="button">恢复对比配置</button>
  <input type="file" accept=".json" aria-label="对比配置" hidden>
  <small>先添加原轨迹和频率文件，再恢复配置。只记录文件名、大小、指纹及对比位置。独立量测、天气与决策附件需重新导入。</small></div>
  <div role="status" class="layout-status"></div>`;
  const [write, read] = root.querySelectorAll("button"),
    input = root.querySelector("input"),
    status = root.lastElementChild;
  async function run(task) {
    write.disabled = read.disabled = true;
    status.textContent = "正在核对文件…";
    try {
      status.textContent = await task();
    } catch (e) {
      status.textContent = "操作失败 · " + e.message;
    } finally {
      write.disabled = read.disabled = false;
    }
  }
  write.onclick = () =>
    run(async () => {
      const doc = await save();
      const link = document.createElement("a");
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }),
      );
      link.download = "PowerZoo-layout.json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      return "已导出 " + doc.runs.length + " 屏配置，未包含轨迹原文。";
    });
  read.onclick = () => input.click();
  input.onchange = () => {
    const file = input.files[0];
    input.value = "";
    if (file)
      run(async () => {
        if (file.size > 64 * 1024) throw Error("配置超过 64 KiB");
        const doc = JSON.parse(await file.text());
        await restore(doc);
        return "已恢复 " + doc.runs.length + " 屏，原件与配置指纹一致。";
      });
  };
}
