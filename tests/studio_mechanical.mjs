import { test } from "node:test";
import assert from "node:assert/strict";
import { switchState, mechanicalSnapshot } from "../studio/web/mechanical.js";

test("电容器无设备、保持、拒绝、执行与缺测分别显示", () => {
  const row = {
    cap_name: "cap",
    cap_state: 1,
    cap_ops: 0,
    cap_request: 0,
    rejected: true,
  };
  assert.equal(switchState({ ...row, cap_name: null }, "cap"), "无可控设备");
  assert.equal(switchState(row, "cap"), "cap · 投入 · 保持");
  assert.match(
    switchState({ ...row, cap_request: 1 }, "cap"),
    /切除 \/ 已拒绝/,
  );
  assert.match(
    switchState(
      { ...row, cap_request: 1, cap_state: 0, cap_ops: 1, rejected: false },
      "cap",
    ),
    /已执行/,
  );
  assert.match(switchState({}, "cap"), /缺测/);
});
test("联动档位保留顺序，操作方向与执行结果分开", () => {
  const row = {
    tap_name: "a,c",
    tap_state: [0, -1],
    tap_request: -1,
    tap_ops: 1,
    rejected: false,
  };
  assert.equal(switchState(row, "tap"), "a,c · 0 / -1 档 · 降一档 / 已执行");
});
test("首次提案和最终越限独立，零网损与缺测不同", () => {
  const state = mechanicalSnapshot({
    raw_violation: 0.00004,
    loss_mw: 0,
    vmin: 0.95,
    vmax: 1.05,
  });
  assert.equal(state.loss, 0);
  assert.equal(state.first, 0.00004);
  assert.equal(state.final, 0);
  const missing = mechanicalSnapshot({});
  assert.equal(missing.loss, null);
  assert.equal(missing.first, null);
  assert.equal(missing.final, null);
  assert.ok(
    Math.abs(mechanicalSnapshot({ vmin: 0.93, vmax: 1.059 }).final - 0.02) <
      1e-9,
  );
});
