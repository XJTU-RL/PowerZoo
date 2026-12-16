import { test } from "node:test";
import assert from "node:assert/strict";
import {
  rankDevices,
  pairedStats,
  incompatibility,
  pairedRows,
  pairedCSV,
} from "../studio/web/experiment-diff.js";

function frames() {
  const rows = Array.from({ length: 4 }, (_, i) => ({
    t: i,
    end: i + 1,
    receive: i + 1,
    sites: [0, 1, 2].map((j) => ({
      request: 2000,
      delivered: i * 1000,
      devices: [
        { id: "pv0", bus: "834", kind: "pv", terminal_p_mw: j + i, p_mw: 999 },
        {
          id: "battery0",
          bus: "834",
          kind: "battery",
          terminal_p_mw: 0,
          p_mw: 999,
        },
      ],
    })),
  }));
  rows.meta = {
    case: 1,
    matrix: true,
    protocol: "r57",
    event: { start_s: 1, stop_s: 4 },
    hold_s: 1,
    step_mw: 24,
  };
  rows.trace = [
    [0, null],
    [1, null],
  ];
  return rows;
}
test("成对有效掩码包含零，窗口外的峰值排除，平局选最早", () => {
  const stats = pairedStats(
    [0, null, 4, 8, 100],
    [3, 100, 1, undefined, -100],
    [1, 1, 2, 1, 0],
  );
  assert.deepEqual(stats.peak, { index: 0, delta: 3 });
  assert.equal(stats.span, 3);
  assert.equal(stats.window, 5);
  assert.equal(stats.mae, 3);
  assert.equal(stats.delta, -1);
  assert.equal(pairedStats([0], [null], [1]).meanA, null);
  assert.throws(() => pairedStats([1], [1], [-1]));
});
test("同工况校验检查时钟、设备、扰动和上层需求，允许无外部测频与不同设备顺序", () => {
  const a = frames(),
    b = frames();
  b.trace[0][1] = 50;
  b[0].sites[1].devices.reverse();
  assert.equal(incompatibility(a, b), "");
  for (const change of [
    (r) => (r[1].receive += 0.1),
    (r) => (r[1].t = r[0].t),
    (r) => r.meta.case++,
    (r) => r.meta.step_mw++,
    (r) => (r[2].decision = { request: 2 }),
    (r) => (r.trace[0][0] += 0.01),
    (r) => (r[0].sites[0].devices[0].bus = "835"),
    (r) => (r[0].sites[0].devices[0] = r[0].sites[0].devices[1]),
  ]) {
    const c = frames();
    change(c);
    assert.ok(incompatibility(a, c));
    assert.ok(incompatibility(c, a));
  }
});
test("按站和编号配对端口读回，不用执行设定补值；到账时刻左闭右开", () => {
  const a = frames(),
    b = frames();
  b[0].sites[0].devices.reverse();
  b[0].sites[0].devices[1].terminal_p_mw = 1;
  b[1].sites[0].devices[0].terminal_p_mw = null;
  b[3].sites[0].devices[0].terminal_p_mw = 100;
  const rows = pairedRows(a, b, "0", "pv0"),
    p = rows.find((x) => x.focus && x.unit === "MW" && x.label.endsWith(" P"));
  assert.equal(p.span, 2);
  assert.equal(p.delta, 0.5);
  assert.equal(p.peak.index, 0);
  const csv = pairedCSV(rows, { label: "=1+1", frames: a }, { label: "B" });
  assert.match(csv, /"'=1\+1"/);
  assert.match(csv, /IEEE34 \/ pv0 P/);
  assert.match(csv, /"receive",2,3,/);
});
test("区间交叠加权，结果为对照减基准，三站合计统一为 MW", () => {
  const a = frames(),
    b = frames();
  for (const r of [a, b]) {
    r.meta.matrix = false;
    r.meta.event.start_s = 0.5;
    r.meta.event.stop_s = 2;
  }
  b[0].sites[0].delivered += 3000;
  const total = pairedRows(a, b, "grid")[0];
  assert.equal(total.delta, 1);
  assert.equal(total.span, 1.5);
  assert.equal(total.peak.delta, 3);
});

test("两侧提供了外部频率时拒绝不同输入", () => {
  const a = frames(),
    b = frames();
  a.trace[0][1] = 49.92;
  b.trace[0][1] = 49.94;
  assert.match(incompatibility(a, b), /频率/);
});

test("不同有效时长保留负向峰值及其原始下标", () => {
  const result = pairedStats([0, null, 0], [1, 7, -2], [3, 1, 1]);
  assert.equal(result.span, 4);
  assert.equal(result.delta, 0.25);
  assert.equal(result.mae, 1.25);
  assert.deepEqual(result.peak, { index: 2, delta: -2 });
  assert.throws(() => pairedStats([0], [1], [-1]), /时长/);
});

test("设备差异按物理量分开排序，跨站同名设备可回到正确执行段", () => {
  const a = frames(),
    b = frames();
  b[0].sites[0].devices[0].terminal_p_mw = 0;
  b[1].sites[1].devices[0].terminal_p_mw = -4;
  a[1].sites[0].devices[0].terminal_q_mvar = 0;
  b[1].sites[0].devices[0].terminal_q_mvar = 21;
  b[2].sites[2].devices[0].terminal_p_mw = null;
  b[3].sites[2].devices[0].terminal_p_mw = 100;
  const rows = ["0", "1", "2"].flatMap((i) => pairedRows(a, b, i, null));
  const top = rankDevices(rows, "P");
  assert.deepEqual(
    top.map((r) => [r.station, r.id, r.index, r.delta]),
    [["IEEE13", "pv0", 1, -6]],
  );
  assert.equal(rankDevices(rows, "Q")[0].delta, 21);
  assert.equal(rankDevices(rows, "P", 3)[0].station, "IEEE37");
  assert.equal(rankDevices(rows, "P", 2).length, 0);
  assert.equal(rankDevices(rows, "指令增量").length, 0);
});
test("缺测不参与排序，有效零值仍参与，峰值相等时较早时刻优先", () => {
  const a = frames(),
    b = frames();
  b[2].sites[0].devices[1].terminal_p_mw = -2;
  b[0].sites[0].devices[0].terminal_p_mw = 2;
  const rows = pairedRows(a, b, "0", null);
  assert.deepEqual(
    rankDevices(rows, "P").map((r) => r.id),
    ["pv0", "battery0"],
  );
  assert.equal(rankDevices(rows, "P", 2)[0].delta, -2);
});
