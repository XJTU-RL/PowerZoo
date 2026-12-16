import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  adaptVisualization,
  adaptRecording,
  adaptMeteredRuns,
  projectMap,
  comparison,
  unitSeries,
  owner,
} from "../studio/web/visualization-data.js";
const sample = () =>
  JSON.parse(
    readFileSync(
      new URL("../studio/examples/visualization.json", import.meta.url),
    ),
  );
test("接线目录按网隔离，流入功率与光储注入方向相反，目标和端口不互补", () => {
  const data = adaptVisualization(sample());
  const id = "Storage.s";
  for (const [name, v] of [
    ["West", 10],
    ["East", -10],
  ]) {
    const site = data.catalogs.get(name);
    const model = projectMap(site, data.runs[0].frames[1], name, {
      heat: true,
      flow: true,
      weather: true,
      agents: true,
    });
    assert.equal(model.rows.get(id).powers[0][0], -v);
    assert.equal(model.controller(id), name + "/storage");
    assert.ok(model.voltages.size && model.weather.cloud_pct);
    const u = unitSeries(data.runs[0], name, id, site[id]);
    assert.equal(u.samples[1].p_mw, v / 1000);
    assert.equal(u.samples[1].energy_mwh, 0.01);
    const rows = comparison(data, name, id, 0, 1).rows;
    assert.equal(rows.find((r) => r.key === "p").left[1], v);
    assert.equal(rows.find((r) => r.key === "credit").left[2], null);
  }
  assert.equal(owner({ agent_id: null }), "规则控制");
  assert.equal(owner({}), "控制者缺测");
});
test("缺测保留断点，不能把支路另一端功率当作本端量测", () => {
  const doc = sample(),
    r = doc.runs[1].frames[1].networks.West.readings;
  r["Line.main"].powers[0][0] = null;
  delete r["Storage.s"].powers;
  const data = adaptVisualization(doc);
  const rows = comparison(data, "West", "Line.main", 0, 1).rows;
  assert.equal(rows.find((r) => r.key === "p").values[1], null);
  assert.ok(Number.isFinite(rows.find((r) => r.key === "p2").values[1]));
  assert.equal(
    comparison(data, "West", "Storage.s", 0, 1).rows[0].values[1],
    null,
  );
});
test("单网录制排除断开相，原有请求和执行与端口独立", () => {
  const arm = [
    {
      seconds: 3600,
      readings: {
        "Bus.1": { voltage: { 1: 0, 2: 1 }, status: { 1: "断开", 2: "正常" } },
        "Storage.x": { powers: [[-7, 0]] },
      },
      trace: { "Storage.x": { requested: { kw: 9 }, applied: { kw: 8 } } },
    },
  ];
  const r = adaptRecording({
    candidate: arm,
    hold: arm,
    meta: { algo: "sample" },
    model: {
      network: "test",
      devices: {
        "Bus.1": { kind: "Bus" },
        "Storage.x": { kind: "Storage", parents: ["Bus.1"] },
      },
    },
  });
  const readings = r.runs[0].frames[0].networks.test.readings;
  assert.deepEqual(readings["Bus.1"].voltage_pu, { 2: 1 });
  assert.equal(readings["Storage.x"].target_kw, 9);
  assert.equal(readings["Storage.x"].set_kw, 8);
  assert.equal(readings["Storage.x"].powers[0][0], -7);
});
test("调频映射保留设备执行与站级到账，端口缺失不借设定，控制者按原件匹配", () => {
  const sites = ["844", "680", "701"].map((bus) => ({
    request: 5,
    delivered: 4,
    devices: [
      {
        id: "s",
        kind: "battery",
        bus,
        agent_id: "u",
        active: false,
        p_mw: 1,
        terminal_p_mw: null,
        terminal_q_mvar: 0,
      },
    ],
  }));
  const frames = [{ t: 49.9, device: 49.9, receive: 50, issued: 49.8, sites }];
  frames.meta = { protocol: "r57" };
  const run = adaptMeteredRuns([{ frames, label: "a" }], {
    agentAt: () => ({ reward: 0 }),
  }).runs[0];
  const state = run.frames[0].networks.IEEE13;
  assert.deepEqual(
    state.readings["Unit.s"].powers[0].map((v) => (v === 0 ? 0 : v)),
    [null, 0],
  );
  assert.equal(state.readings["Unit.s"].set_kw, 1000);
  assert.equal(state.agents.u.reward, 0);
  assert.equal(state.delivered, 4);
  assert.equal(run.frames[0].received_s, 50);
});
