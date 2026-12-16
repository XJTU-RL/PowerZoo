import { test } from "node:test";
import assert from "node:assert/strict";
import { summarize, summaryCSV } from "../studio/web/run-summary.js";
import {
  adaptVisualization,
  comparison,
} from "../studio/web/visualization-data.js";
import { readFileSync } from "node:fs";

test("四屏共用逐指标有效帧交集，零值保留，缺测的大峰值不参与，反向比较改变符号", () => {
  const columns = [
    [1, 3, 6, 0],
    [5, 4, 999, -4],
    [0, null, null, 0],
    [7, 1, 5, 1],
  ];
  const rows = summarize(columns, 0);
  assert.deepEqual(
    rows.map((r) => r.valid),
    [4, 4, 2, 4],
  );
  assert.ok(rows.every((r) => r.common === 2));
  assert.equal(rows[1].mean, 0.5);
  assert.equal(rows[1].delta, 0);
  assert.equal(rows[1].mae, 4);
  assert.deepEqual(rows[1].peak, { index: 0, delta: 4 });
  assert.deepEqual(summarize(columns, 1)[0].peak, { index: 0, delta: -4 });
  assert.equal(rows[2].mean, 0);
});
test("没有共同有效帧不填零，长度和基准异常拒绝", () => {
  const [r] = summarize(
    [
      [0, null],
      [null, 5],
    ],
    0,
  );
  assert.equal(r.common, 0);
  for (const k of ["delta", "mean", "mae", "peak"]) assert.equal(r[k], null);
  assert.throws(() => summarize([[0], [1, 2]], 0));
  assert.throws(() => summarize([[0], [1]], 2));
});
test("同设备所有运行指标保留端口符号，比较轨迹缺失字段时仍导出其余运行的有效帧数", () => {
  const doc = JSON.parse(
    readFileSync(
      new URL("../studio/examples/visualization.json", import.meta.url),
    ),
  );
  const third = structuredClone(doc.runs[1]);
  third.id = "=C";
  third.frames[0].networks.West.readings["Storage.s"].voltage_pu = { A: 1 };
  third.frames[1].networks.West.readings["Storage.s"].powers = null;
  doc.runs.push(third);
  const data = adaptVisualization(doc),
    network = "West",
    device = "Storage.s";
  const result = comparison(data, network, device, 0, 1);
  const power = result.rows.find((r) => r.key === "p");
  assert.equal(power.peak.index, 1);
  assert.equal(summarize(power.columns, 0)[1].peak.index, 2);
  const csv = summaryCSV({
    ...result,
    runs: data.runs,
    network,
    device,
    reference: 0,
  });
  assert.ok(csv.includes('"\'=C"'));
  const lines = csv.split("\r\n");
  assert.equal(lines.length, 1 + result.rows.length * 3);
  assert.match(
    lines.find((l) => l.includes('"voltage.A"') && l.includes('"\'=C"')),
    /,3,1,0,,,,,$/,
  );
  assert.match(
    lines.find((l) => l.includes('"p"') && l.includes('"B"')),
    /,3,3,2,.*?,2$/,
  );
});
