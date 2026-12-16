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

import { bindDecisionFile, decisionFile } from "../studio/web/decision-view.js";
import {
  bindFeederFile,
  feederFile,
  traceFiles,
} from "../studio/web/feeder-flow.js";
import { fingerprint } from "../studio/web/experiment-catalog.js";

test("配置按屏绑定同名决策和支路 JSON，省略内容，旧版本拒绝未声明附件", async () => {
  const a = file("decision secret A", "agent.json"),
    b = file("decision secret B", "agent.json"),
    branch = file("flow secret", "flow.json");
  const doc = await packLayout(
    [
      { slot: 0, trace: file("a"), decisions: a, feeder: branch },
      { slot: 2, trace: file("b"), decisions: b },
    ],
    { sample: 0, decision: 0, pair: [0, 2] },
  );
  assert.equal(doc.schema, "powerzoo.studio.layout.v2");
  assert.ok(!JSON.stringify(doc).includes("secret"));
  const catalog = {
    rows: [{ file: file("a") }, { file: file("b") }],
    inputs: [],
    attachments: [branch, b, a],
  };
  const runs = await resolveLayout(doc, catalog);
  assert.equal(runs[0].decisions, a);
  assert.equal(runs[1].decisions, b);
  assert.equal(runs[0].feeder, branch);
  assert.equal(runs[1].feeder, undefined);
  await assert.rejects(
    resolveLayout(doc, { ...catalog, attachments: [b, branch] }),
    /A 屏.*指纹不符/,
  );
  await assert.rejects(
    resolveLayout(doc, { ...catalog, attachments: [a, b] }),
    /flow.json.*尚未添加/,
  );
  await assert.rejects(
    resolveLayout({ ...doc, schema: "powerzoo.studio.layout.v1" }, catalog),
    /无效/,
  );
});

test("恢复附件复用手动导入的轨迹校验，过期或错绑时不覆盖", async () => {
  const frames = [{ t: 1 }],
    trace = file("simulation"),
    digest = await fingerprint(trace);
  traceFiles.set(frames, trace);
  const read = async () => digest;
  const decisions = (sha) =>
    file(
      JSON.stringify({
        schema: "powerzoo.decisions.v1",
        run_id: "test",
        trace_sha256: sha,
        records: [{ agent_id: "a", t_s: 1, reward: 0 }],
      }),
      "dec.json",
    );
  const feeder = (sha) =>
    file(
      JSON.stringify({
        schema: "powerzoo.feeder.readings.v1",
        source: "synthetic",
        trace_sha256: sha,
        rows: [
          {
            station: "IEEE34",
            t_s: 1,
            readings: {
              "Line.l1": {
                closed: true,
                powers: [
                  [0, null],
                  [null, null],
                ],
              },
            },
          },
        ],
      }),
      "flow.json",
    );
  const a = decisions(digest),
    b = feeder(digest);
  await bindDecisionFile(a, frames, read);
  await bindFeederFile(b, frames);
  await assert.rejects(
    bindDecisionFile(decisions("a".repeat(64)), frames, read),
    /不一致/,
  );
  await assert.rejects(
    bindFeederFile(feeder("a".repeat(64)), frames),
    /指纹不符/,
  );
  await bindDecisionFile(decisions(digest), frames, read, () => false);
  await bindFeederFile(feeder(digest), frames, () => false);
  assert.equal(decisionFile(frames), a);
  assert.equal(feederFile(frames), b);
  assert.equal(decisionFile([{ t: 1 }]), undefined);
  assert.equal(feederFile([{ t: 1 }]), undefined);
});

import {
  readWeatherFile,
  weatherElapsed,
  validatePreview,
} from "../studio/web/zone-panel.js";
import { weatherAt } from "../studio/web/zone-weather.js";
import { readGridFile } from "../studio/web/grid-map.js";
import { gridAt } from "../studio/web/grid-data.js";

test("v3 只在 A 屏附加主网和气象，其他屏仍按各自决策文件恢复", async () => {
  const grid = file("grid", "g.json"),
    weather = file("weather", "w.json"),
    decisions = file("decisions", "d.json");
  const a = file("A"),
    b = file("B"),
    state = { decision: 1, sample: 0, pair: [0, 1] };
  const runs = [
    { slot: 0, trace: a, grid, weather },
    { slot: 1, trace: b, decisions },
  ];
  const doc = await packLayout(runs, state);
  assert.equal(doc.schema, "powerzoo.studio.layout.v3");
  assert.equal(Object.hasOwn(doc.runs[1], "weather"), false);
  const inputs = {
    rows: [{ file: a }, { file: b }],
    inputs: [],
    attachments: [weather, grid, decisions],
  };
  const restored = await resolveLayout(doc, inputs);
  assert.equal(restored[0].grid, grid);
  assert.equal(restored[0].weather, weather);
  assert.equal(restored[1].decisions, decisions);
  await assert.rejects(
    resolveLayout(doc, { ...inputs, attachments: [weather, decisions] }),
    /g.json/,
  );
  doc.runs[1].grid = doc.runs[0].grid;
  await assert.rejects(resolveLayout(doc, inputs), /无效/);
  runs[1].weather = weather;
  await assert.rejects(packLayout(runs, state), /仅支持 A/);
});
test("内置天气只读固定样本，指纹不符时拒绝恢复", async () => {
  const a = file("A"),
    weather = file("climate", "zone-weather.json");
  const doc = await packLayout(
    [{ slot: 0, trace: a, weather, example: true }],
    { decision: 0, sample: 0, pair: null },
  );
  const catalog = { rows: [{ file: a }], inputs: [], attachments: [weather] };
  const restored = await resolveLayout(doc, catalog, async () => weather);
  assert.equal(restored[0].weather, weather);
  await assert.rejects(
    resolveLayout(doc, catalog, async () => file("changed", weather.name)),
    /指纹/,
  );
  doc.runs[0].weather.name = "other.json";
  await assert.rejects(
    resolveLayout(doc, catalog, async () => weather),
    /无效/,
  );
});
test("29.9 秒起点保留天气末帧，主网按原时刻读取，独立预览不覆盖同步时钟", async () => {
  const meteo = {
    schema: "powerzoo.zone-weather.v1",
    source: "observed",
    start: "2026-12-15T00:00:00Z",
    stations: {
      IEEE13: {
        pv_capacity_kw: 1,
        wind_capacity_kw: 0,
        samples: [{ t_s: 0 }, { t_s: 0.1, pv_kw: 0 }],
      },
    },
  };
  const f = file(JSON.stringify(meteo), "zone.json"),
    w = await readWeatherFile(f);
  assert.equal(weatherAt(w.data, "IEEE13", weatherElapsed(30, 29.9)).pv_kw, 0);
  assert.equal(weatherAt(w.data, "IEEE13", weatherElapsed(30.02, 29.9)), null);
  validatePreview(w, null);
  validatePreview(w, 0);
  validatePreview(w, 0.1);
  for (const t of [-1, "0", 0.2])
    assert.throws(() => validatePreview(w, t), /越界/);
  await assert.rejects(readWeatherFile(f, true), /合成/);
  const grid = await readGridFile(
    file(
      JSON.stringify({
        schema: "powerzoo.ieee9.v1",
        source: "synthetic",
        samples: [{ t_s: 30, flows: { "4-6": 3 } }],
      }),
      "grid.json",
    ),
  );
  assert.equal(gridAt(grid.data, 30).flows["4-6"], 3);
  assert.equal(gridAt(grid.data, 0.1), null);
});
