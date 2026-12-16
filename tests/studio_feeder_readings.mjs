import assert from "node:assert/strict";
import { test } from "node:test";
import { catalogs } from "../studio/web/feeder-catalog.js";
import {
  feederTime,
  parseFeederReadings,
} from "../studio/web/feeder-readings.js";

const frames = [
  { t: 0, device: null },
  { t: 0.1, device: 0 },
  { t: 0.4, device: 0.1 + 0.2 },
];
function sample() {
  return {
    schema: "powerzoo.feeder.readings.v1",
    source: "simulation",
    trace_sha256: "a".repeat(64),
    rows: [
      {
        t_s: 0.3,
        station: "IEEE34",
        readings: {
          "Line.l1": {
            closed: true,
            powers: [
              [-3, null],
              [4, 0],
            ],
            loading_pu: 1.1,
          },
          "Transformer.subxf": {
            closed: true,
            powers: [
              [null, 3],
              [2, null],
            ],
          },
          "Load.s860": { closed: false, powers: [[0, null]] },
        },
      },
    ],
  };
}

test("按执行拍绑定端口，不插值、不摊分，保留反送、零值、缺测及断开状态", () => {
  const doc = sample();
  const result = parseFeederReadings(doc, frames, catalogs);
  assert.equal(feederTime(frames[0]), null);
  assert.equal(result.size, 1);
  assert.deepEqual(
    result.get(feederTime(frames[2])).IEEE34,
    doc.rows[0].readings,
  );
  assert.equal(result.get(0), undefined);
  for (const source of ["synthetic", "measurement"]) {
    doc.source = source;
    delete doc.trace_sha256;
    assert.ok(parseFeederReadings(doc, [{ t: 0.3 }], catalogs).has(0.3));
  }
});

test("拒绝错站、错拍、重复、空记录、错误来源和无效指纹", () => {
  for (const edit of [
    (d) => (d.schema = "other"),
    (d) => (d.source = "other"),
    (d) => (d.trace_sha256 = "abc"),
    (d) => (d.rows = []),
    (d) => d.rows.push(d.rows[0]),
    (d) => (d.rows[0].t_s = 0.4),
    (d) => (d.rows[0].station = "toString"),
    (d) => (d.rows[0].readings = {}),
    (d) => (d.rows[0].readings["Bus.800"] = {}),
  ]) {
    const doc = sample();
    edit(doc);
    assert.throws(() => parseFeederReadings(doc, frames, catalogs));
  }
});

test("严格验证方向端口数、功率类型、负载率、通断状态", () => {
  for (const patch of [
    { closed: 0 },
    { loading_pu: -1 },
    { powers: [[1, 2]] },
    {
      powers: [
        [null, 0],
        ["0", 0],
      ],
    },
    {
      powers: [
        [0, Infinity],
        [0, 0],
      ],
    },
    { powers: [[1, 2], [0]] },
  ]) {
    const doc = sample();
    Object.assign(doc.rows[0].readings["Line.l1"], patch);
    assert.throws(() => parseFeederReadings(doc, frames, catalogs));
  }
});

import { direction, feederFlow, drawFlows } from "../studio/web/feeder-flow.js";
test("端口正值沿母线到元件，储能充放电和 PCC 进口采用对应方向", () => {
  const devices = {
    "Unit.a": { kind: "Storage" },
    "Vsource.a": { kind: "Vsource" },
  };
  const units = new Map([["Unit.a", { p_mw: 1.25, q_mvar: -0.002, soc: 0 }]]);
  const data = feederFlow(devices, units, { pcc: [2000, 0] }, true, {
    rows: {},
  });
  assert.deepEqual(data.rows.get("Unit.a").powers, [[-1250, 2]]);
  assert.equal(data.rows.get("Vsource.a").powers[0][0], -2000);
  assert.match(data.rows.get("Unit.a").info, /放电 0.0%/);
  assert.equal(data.branches, 0);
  const path = [
    [0, 0],
    [2, 0],
    [2, 6],
  ];
  assert.deepEqual(direction(path, 1, 0.125), [1, 0, 0]);
  assert.deepEqual(direction(path, -1, 0.125), [2, 5, Math.PI * 1.5]);
  for (const v of [0, null, NaN]) assert.equal(direction(path, v, 0.3), null);
});
test("支路断开、端口缺测、功率为零均不绘制箭头", () => {
  const edges = [
    {
      id: "Line.a",
      path: [
        [0, 0],
        [1, 0],
      ],
    },
  ];
  for (const [closed, p] of [
    [false, 1],
    [true, null],
    [true, 0],
  ]) {
    const rows = new Map([["Line.a", { closed, powers: [[p, 3]] }]]);
    drawFlows({}, edges, (v) => v, { rows, time: 0, flow: true });
  }
});
test("不分摊站级光伏或储能，电流、节点净吸收与潮流分列", () => {
  const devices = {
    "PV.a": { kind: "PVSystem" },
    "PV.b": { kind: "PVSystem" },
    "Bus.1": { kind: "Bus" },
    "Line.a": { kind: "Line" },
  };
  const data = feederFlow(
    devices,
    null,
    {
      pv_kw: 12,
      phase_pq: { 1.1: [0, -2] },
      thermal_coverage: { measurements: { "line.a": { max_current_a: 6 } } },
    },
    false,
    { rows: {} },
  );
  assert.equal(data.rows.get("PV.a").powers[0][0], null);
  assert.equal(data.rows.has("Line.a"), false);
  assert.match(data.extra.get("Line.a"), /6.00 A/);
  assert.match(data.extra.get("Bus.1"), /0.000 kW \/ -2.000 kvar/);
});
