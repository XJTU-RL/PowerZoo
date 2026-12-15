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
