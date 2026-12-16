import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { validateVisualization } from "../studio/web/visualization-contract.js";

const root = fileURLToPath(new URL("../", import.meta.url));
const example = JSON.parse(
  readFileSync(
    new URL("../studio/examples/visualization.json", import.meta.url),
    "utf8",
  ),
);
test("同名设备按网络区分，校验保留零、缺测、扩展字段和不可选时的非零出力", () => {
  const doc = structuredClone(example);
  const state = doc.runs[0].frames[2].networks;
  state.West.extra = { comment: "只读" };
  const snapshot = structuredClone(doc);
  assert.equal(validateVisualization(doc), doc);
  assert.deepEqual(doc, snapshot);
  assert.equal(state.West.readings["Storage.s"].active, false);
  assert.deepEqual(state.West.readings["Storage.s"].powers, [[-4, 0]]);
  assert.deepEqual(state.East.readings["Storage.s"].powers, [[4, 0]]);
  assert.equal(state.West.agents["West/storage"].credit, null);
});
test("跨语言校验器在相同变异样本上给出一致的通过和拒绝结果", () => {
  const cases = [],
    expected = [];
  function add(ok, change) {
    const doc = structuredClone(example),
      frame = doc.runs[1].frames[1],
      west = frame.networks.West;
    change(doc, frame, west, west.readings["Storage.s"]);
    cases.push(doc);
    expected.push(ok);
    if (ok) assert.equal(validateVisualization(doc), doc);
    else assert.throws(() => validateVisualization(doc), /可视化协议/);
  }
  add(true, () => {});
  add(true, (_, f) => {
    f.issued_s = null;
    f.received_s = 3;
    f.networks.West = { readings: {} };
  });
  add(true, (_, f, w, r) => {
    w.agents = { a: { action: 0, observation: [null, 1] } };
    r.powers = [[null, 0]];
    r.agent_id = null;
    w.weather = null;
  });
  for (const mutate of [
    (d) => (d.schema = "unknown"),
    (d) => (d.networks = {}),
    (d) => (d.runs[1].id = "A"),
    (d) => (d.runs[1].source = "unknown"),
    (d) => d.runs[1].frames.pop(),
    (d) => (d.runs[0].frames[0].t_s = null),
    (d) =>
      (d.networks.West.devices["Storage.S"] =
        d.networks.West.devices["Storage.s"]),
    (d) => (d.networks.West.devices["Line.main"].parents = ["Bus.1", "Bus.1"]),
    (d) => (d.networks.West.devices["Storage.s"].parents = ["Bus.3"]),
    (d) => (d.networks.West.devices["PVSystem.pv"].kind = "Load"),
    (_, f) => (f.t_s = 1.2),
    (_, f) => (f.issued_s = 1.1),
    (_, f) => (f.received_s = 0.5),
    (_, f) => delete f.networks.East,
    (_, f, w) => (w.agents = { a: { action: {} } }),
    (_, f, w) => (w.agents = { a: { credit: false } }),
    (_, f, w) => (w.weather.cloud_pct = 101),
    (_, f, w) => (w.readings["Storage.other"] = {}),
    (_, f, w, r) =>
      (r.powers = [
        [0, 0],
        [0, 0],
      ]),
    (_, f, w, r) => (r.powers = [[0, true]]),
    (_, f, w, r) => (r.voltage_pu = { AB: -1 }),
    (_, f, w, r) => (r.active = 0),
    (_, f, w, r) => (r.soc = 2),
    (_, f, w, r) => (r.available_kw = -1),
    (_, f, w, r) => (r.state = 1),
    (d) => (d.networks.West.devices["Storage.s"].max_kwh = -2),
  ])
    add(false, mutate);
  const py =
    process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
  const result = execFileSync(
    py,
    [
      "-S",
      "-B",
      "-c",
      `
import json,sys
from powerzoo.contracts.visualization import validate_visualization
def valid(doc):
    try:
        return validate_visualization(doc) is doc
    except ValueError:
        return False
print(json.dumps([valid(d) for d in json.load(sys.stdin.buffer)]))
`,
    ],
    { cwd: root, input: JSON.stringify(cases), encoding: "utf8" },
  );
  assert.deepEqual(JSON.parse(result), expected);
});
