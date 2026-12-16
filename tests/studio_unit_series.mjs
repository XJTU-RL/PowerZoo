import { preferenceLabel } from "../studio/web/unit-series.js";
import { deviceTeam } from "../studio/web/matrix-input.js";
import { unitSample } from "../studio/web/feeder-panel.js";
import { test } from "node:test";
import assert from "node:assert/strict";
import { unitKey, measuredRamp } from "../studio/web/unit-series.js";
import { markerSlots } from "../studio/web/feeder-view.js";

test("跨站同名资源和含分隔符的编号不混淆", () => {
  assert.notEqual(unitKey("a", "x"), unitKey("b", "x"));
  assert.notEqual(unitKey("a/b", "x"), unitKey("a", "b/x"));
});
test("设备差分保留零，不跨缺测或重复时标", () => {
  const values = [
    { t: 0, p_mw: 2 },
    { t: 1, p_mw: 0 },
    { t: 2, p_mw: 0 },
    { t: 3, p_mw: null },
    { t: 4, p_mw: 1 },
    null,
    { t: 6, p_mw: 2 },
    { t: 6, p_mw: 4 },
  ];
  assert.deepEqual(
    values.map((_, i) => measuredRamp(values, i)),
    [null, -2, 0, null, null, null, null, null],
  );
});
test("同一接入点的多个标记不互相覆盖", () => {
  for (const [w, h] of [
    [370, 470],
    [900, 545],
  ]) {
    const anchors = Array.from({ length: 9 }, (_, id) => ({
      id,
      x: w / 2,
      y: h / 2,
    }));
    const slots = markerSlots(anchors, w, h, 80);
    for (const [i, a] of slots.entries()) {
      assert.equal(a.id, i);
      assert.deepEqual(a.point, [w / 2, h / 2]);
      for (const b of slots.slice(0, i))
        assert.ok(
          Math.abs(a.x - b.x) >= a.width || Math.abs(a.y - b.y) >= a.height,
        );
    }
  }
});

test("端口缺测不回填设定，保留增量、控制者和读回零值", () => {
  const row = {
    agent_id: "IEEE37/pv0",
    target_mw: 0.1,
    p_mw: 6.6,
    q_mvar: 0.04,
    terminal_p_mw: null,
    terminal_q_mvar: 0,
  };
  const sample = unitSample(row, 31.1, "r57");
  assert.equal(sample.p_mw, null);
  assert.equal(sample.q_mvar, 0);
  assert.equal(sample.set_p_mw, 6.6);
  assert.equal(sample.set_q_mvar, 0.04);
  assert.equal(sample.controller, row.agent_id);
  assert.equal(sample.target_mw, 0.1);
  assert.equal(unitSample(row, 0, "r56").p_mw, 6.6);
});

test("无偏好选择仍保留光伏端口出力，规则与缺测分别标注", () => {
  const pv = unitSample(
    {
      agent_id: "IEEE34/pv0",
      active: false,
      terminal_p_mw: 1.1942155586898253,
    },
    49.9,
    "r57",
  );
  assert.match(preferenceLabel(pv), /本拍无可选有功分配偏好/);
  assert.equal(pv.p_mw, 1.1942155586898253);
  assert.equal(preferenceLabel({ agent_id: null }), "规则执行");
  assert.equal(preferenceLabel({}), "控制者缺测");
  assert.match(preferenceLabel({ agent_id: "IEEE34/pv0" }), /状态缺测/);
  assert.equal(deviceTeam({ devices: [pv] }), "偏好可选 0/1");
  assert.equal(deviceTeam({ devices: [{ agent_id: null }] }), "规则执行");
});
