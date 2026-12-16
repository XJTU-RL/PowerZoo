import { test } from "node:test";
import assert from "node:assert/strict";
import { packLayout, resolveLayout } from "../studio/web/experiment-layout.js";
import { hasFeederDevice } from "../studio/web/feeder-panel.js";
const file = (text, name = "same.json.gz") => new File([text], name);
async function fixture() {
  const a = file("secret A"),
    d = file("secret D"),
    frequency = file("secret input", "step33.csv");
  const doc = await packLayout(
    [
      { slot: 0, trace: a, frequency },
      { slot: 3, trace: d, frequency },
    ],
    {
      decision: 3,
      pair: [3, 0],
      sample: 1000,
      view: { network: "IEEE13", device: "Unit.pv0" },
    },
  );
  return { doc, rows: [{ file: d }, { file: a }], inputs: [frequency] };
}
test("配置保留非连续屏、反向配对和共享输入，同名原件按完整指纹匹配", async () => {
  const f = await fixture();
  assert.ok(!JSON.stringify(f.doc).includes("secret"));
  f.doc.runs.reverse();
  const runs = await resolveLayout(f.doc, f);
  assert.deepEqual(
    runs.map((r) => r.slot),
    [0, 3],
  );
  assert.equal(runs[0].file, f.rows[1].file);
  assert.equal(runs[0].csv, runs[1].csv);
});
test("缺失、同名篡改、实验清单冲突均拒绝恢复", async () => {
  const f = await fixture();
  await assert.rejects(resolveLayout(f.doc, { ...f, inputs: [] }), /尚未添加/);
  await assert.rejects(
    resolveLayout(f.doc, { ...f, rows: f.rows.slice(0, 1) }),
    /指纹不符/,
  );
  f.rows[0].manifest = { entry: { sha256: "a".repeat(64) } };
  await assert.rejects(resolveLayout(f.doc, f), /清单/);
});
test("拒绝越界槽位、重复屏、非法路径、无效游标和指纹", async () => {
  const f = await fixture();
  for (const mutate of [
    (d) => (d.sample = -1),
    (d) => (d.pair = [0, 0]),
    (d) => (d.decision = 1),
    (d) => (d.runs[1].slot = 0),
    (d) => (d.runs[0].slot = 4),
    (d) => (d.runs[0].trace.name = "../case"),
    (d) => (d.runs[1].frequency.sha256 = "bad"),
  ]) {
    const d = structuredClone(f.doc);
    mutate(d);
    await assert.rejects(resolveLayout(d, f), /无效/);
  }
});
test("恢复时按实际配网目录校验母线、支路和动态聚合设备", () => {
  const site = { devices: [{ id: "pv0", kind: "pv", bus: "844" }] };
  assert.equal(hasFeederDevice("IEEE34", site, "Unit.pv0"), true);
  assert.equal(hasFeederDevice("IEEE34", site, "Unit.pv1"), false);
  assert.equal(hasFeederDevice("IEEE34", site, "Bus.844"), true);
  assert.equal(hasFeederDevice("IEEE34", site, "Line.l1"), true);
  assert.equal(hasFeederDevice("IEEE13", site, "Bus.844"), false);
});
