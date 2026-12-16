import assert from "node:assert/strict";
import { test } from "node:test";
import {
  activePower,
  direction,
  drawFlows,
  nearest,
  pickBranch,
  voltageHalo,
} from "../studio/web/map-layers.js";
import { analyses } from "../studio/web/analysis.js";

test("热图取偏离额定值最大的有效带电相，缺测不画光晕", () => {
  const data = {
    voltage: { 1: 0, 2: 0.98, 3: 1.03 },
    status: { 1: "失电", 2: "正常", 3: "正常" },
  };
  assert.equal(analyses.voltage.value(data), 1.03);
  for (const v of [null, NaN, undefined]) voltageHalo({}, 1, 2, v, 1);
  const stops = [];
  const c = {
    save() {},
    restore() {},
    translate() {},
    scale(x, y) {
      assert.equal(x, 2);
      assert.equal(y, 2);
    },
    createRadialGradient() {
      return { addColorStop: (t, color) => stops.push(color) };
    },
    fillRect() {},
    beginPath() {},
    arc() {},
    fill() {},
    stroke() {},
  };
  voltageHalo(c, 1, 2, 1, 0.5, true);
  voltageHalo(c, 10, 20, 1, 0.5);
  assert.deepEqual(stops.slice(0, 2), stops.slice(2));
  assert.equal(stops[0], "rgba(12,170,101,0.88)");
});
test("支路按折线路径总长度定位，命中最近一条，零长度线段不导致除零", () => {
  const path = [
    [0, 0],
    [0, 0],
    [3, 0],
    [3, 1],
  ];
  assert.equal(nearest([0, 2], path[0], path[1]), 2);
  assert.equal(
    pickBranch(
      [2.8, 0.8],
      [
        {
          id: "other",
          path: [
            [0, 0],
            [4, 0],
          ],
        },
        { id: "test", path },
      ],
      2,
    ),
    "test",
  );
  assert.equal(pickBranch([6, 8], [{ id: "x", path }], 1), undefined);
  assert.deepEqual(direction(path, 1, 0.5), [2, 0, 0]);
  assert.deepEqual(direction(path, -1, 0.125), [3, 0.5, Math.PI * 1.5]);
  assert.equal(
    direction(
      [
        [0, 0],
        [0, 0],
      ],
      1,
      0.3,
    ),
    null,
  );
});
test("同一端口正值为流入，断开与缺测不绘制，零值保留", () => {
  const row = {
    powers: [
      [0, 2],
      [-3, null],
    ],
  };
  assert.equal(activePower(row), 0);
  assert.equal(activePower(row, 1), -3);
  assert.equal(activePower(row, 2), null);
  assert.equal(activePower({ ...row, enabled: false }, 1), null);
  assert.equal(activePower({ ...row, closed: false }, 1), null);
  const angles = [];
  const c = {
    save() {},
    restore() {},
    translate() {},
    rotate(a) {
      angles.push(a);
    },
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {},
  };
  const edges = [0, 1, 2].map((port) => ({
    id: "T",
    port,
    path: [
      [1, 0],
      [2, 0],
    ],
  }));
  drawFlows(c, edges, (p) => p, {
    rows: new Map([["T", row]]),
    flow: true,
    time: 0,
  });
  assert.deepEqual(angles, [Math.PI]);
});
