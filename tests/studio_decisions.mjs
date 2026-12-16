import { test } from "node:test";
import assert from "node:assert/strict";
import {
  parseDecisions,
  decisionSnapshot,
} from "../studio/web/decision-view.js";

function fixture() {
  const unit = {
    id: "pv1",
    agent_id: "IEEE34/pv1",
    active: false,
    latent: null,
    target_mw: 0,
    p_mw: 1.5,
    q_mvar: 0,
    terminal_p_mw: 1.49,
    terminal_q_mvar: 0,
    ramp_limited: false,
  };
  const site = {
    devices: [unit],
    offer: 400,
    request: 600,
    delivered: 300,
    raw: { clipped_by_network: false, q_used: false },
  };
  const frames = [
    { t: 0, decision: { z: [0.1, 0.2] } },
    {
      t: 0.1,
      issued: 0,
      device: 0.1,
      receive: 0.2,
      systemRequest: 1000,
      sites: [site],
      decision: { z: [-3, 4] },
    },
  ];
  frames.meta = {
    matrix: true,
    protocol: "r57",
    controller: { upper: "cross", lower: "happo" },
    hold_s: 0.1,
    arm: "cross-1",
    source: "external-bus8",
  };
  return frames;
}

test("执行追踪使用原派单，设备端口、执行设定与站级交付分别计量", () => {
  const { cards } = decisionSnapshot(fixture(), 1, "0", "pv1");
  assert.deepEqual(
    cards.map((c) => c[1]),
    ["0 s", "0.1 s", "0.2 s"],
  );
  const [upper, lower, meter] = cards.map((c) => Object.fromEntries(c[2]));
  assert.equal(upper["分配潜变量 z"], "[0.1,0.2]");
  assert.match(lower["控制者"], /本拍无可选/);
  assert.equal(lower["增量指令"], "0.00000 MW");
  assert.equal(lower["执行设定 P"], "1.50000 MW");
  assert.equal(lower["设备端口 P"], "1.49000 MW");
  assert.equal(meter["本站 PCC 实交"], "0.3000 MW");
  assert.equal(meter["网络裁剪"], "否");
});
test("外部记录不插值，缺测和零保持独立", () => {
  const records = [
    {
      agent_id: "a",
      t_s: 0,
      reward: 0,
      return: null,
      mask: [false, true],
      probabilities: [0, 1],
      observation: { load: null },
      action: 1,
      advantage: 0,
    },
    { agent_id: "b", t_s: 0 },
  ];
  const map = parseDecisions(
    { schema: "powerzoo.decisions.v1", run_id: "x", records },
    fixture(),
  ).agents;
  assert.equal(map.size, 2);
  assert.equal(map.get("a").get(0).reward, 0);
  assert.equal(map.get("a").get(0).return, null);
  assert.equal(map.get("a").get(1), undefined);
});
test("拒绝重复记录、无效时间、掩码和概率维度错位", () => {
  const row = { agent_id: "a", t_s: 0 };
  const parse = (records) =>
    parseDecisions(
      { schema: "powerzoo.decisions.v1", run_id: "x", records },
      fixture(),
    );
  assert.throws(() => parse([row, row]));
  for (const patch of [
    { t_s: 0.05 },
    { probabilities: [0.5, 0.1] },
    { mask: [2] },
    { mask: [0], probabilities: [0, 1] },
    { value: "1" },
    { agent_id: "" },
  ]) {
    assert.throws(() => parse([{ ...row, ...patch }]));
  }
});

test("旧版保留站级写入时间，不将缺失的设备时刻写成零", () => {
  const data = [
    {
      t: 20.1,
      sampleTime: 20,
      sites: [{ request: 5, battery: null, pv: 0, delivered: 1.25 }],
    },
  ];
  const snap = decisionSnapshot(data, 0, "0", null);
  assert.equal(snap.cards[1][1], "未记录");
  assert.equal(snap.cards[1][2][0][1], "缺测");
  assert.equal(snap.cards[1][2][1][1], "0.00000 kW");
  assert.equal(snap.cards[2][1], "20.1 s");
});

test("同一时钟与控制者也要核对所选轨迹，旧记录明确未绑定", () => {
  const raw = {
    schema: "powerzoo.decisions.v1",
    run_id: "run",
    records: [{ agent_id: "x", t_s: 0, reward: 0 }],
  };
  assert.equal(parseDecisions(raw, fixture()).bound, false);
  raw.trace_sha256 = "A".repeat(64);
  assert.equal(parseDecisions(raw, fixture(), "a".repeat(64)).bound, true);
  assert.throws(() => parseDecisions(raw, fixture(), "b".repeat(64)), /不一致/);
  assert.throws(() => parseDecisions(raw, fixture()), /本地轨迹/);
  for (const v of [null, "", "a".repeat(63), "z".repeat(64), 42]) {
    assert.throws(
      () =>
        parseDecisions({ ...raw, trace_sha256: v }, fixture(), "a".repeat(64)),
      /指纹格式/,
    );
  }
});
