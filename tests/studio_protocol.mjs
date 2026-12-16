import { test } from "node:test";
import assert from "node:assert/strict";
import {
  feederProfile,
  frequencyLabel,
  protocolLabel,
  preferenceAt,
  hasTerminal,
  isDeviceProtocol,
} from "../studio/web/feeder-protocol.js";

test("历史矩阵只在缺少版本时按来源识别，未知版本不套用旧设备字段", () => {
  const fixed = feederProfile({ matrix: true });
  assert.equal(fixed.label, "R5.5");
  assert.equal(fixed.terminal, false);
  const transfer = feederProfile({ source: "external-bus8", matrix: true });
  assert.equal(transfer.transfer, true);
  assert.equal(transfer.agentPreference, false);
  assert.equal(transfer.terminal, false);
  const unknown = feederProfile({
    protocol: "future",
    source: "external-bus8",
    matrix: true,
  });
  assert.equal(unknown.transfer, false);
  assert.equal(unknown.terminal, false);
  assert.equal(unknown.mechanical, false);
  assert.equal(Object.isFrozen(unknown), true);
  assert.equal(feederProfile().external, false);
  assert.equal(frequencyLabel({}), "测频来源未提供");
});
test("控制者偏好、端口读回与机械设备互相独立", () => {
  const profile = feederProfile({ protocol: "r57", source: "external-bus8" });
  assert.equal(profile.agentPreference, true);
  assert.equal(profile.transfer, false);
  assert.equal(profile.mechanical, false);
  assert.equal(profile.terminal, true);
  assert.equal(isDeviceProtocol("r57"), false);
  assert.equal(preferenceAt("r57", 31), "缺测");
  for (const protocol of ["r59", "r510"]) {
    const p = feederProfile(protocol);
    assert.equal(hasTerminal(protocol), true);
    assert.equal(isDeviceProtocol(protocol), true);
    assert.equal(p.agentPreference, false);
    assert.equal(p.operatingBounds, true);
    assert.equal(p.mechanical, true);
    assert.equal(preferenceAt(protocol, 30.5), "选择前");
    assert.equal(preferenceAt(protocol, 30.6), "沿用 30.6 s 选择");
    assert.equal(preferenceAt(protocol, null), "缺测");
  }
});
test("外部固定输入、原生和等值测频分开标注，执行窗口从元数据派生", () => {
  assert.match(frequencyLabel({ frequency_source: "coi" }), /COI/);
  assert.equal(frequencyLabel({ frequency_source: "bus8" }), "原生 Bus8");
  assert.match(frequencyLabel({ matrix: true }), /非闭环/);
  const meta = {
    protocol: "r510",
    source: "external-bus8",
    matrix: true,
    start_s: 29.9,
    duration_s: 59.9,
    hold_s: 0.1,
    event: { start_s: 30, stop_s: 60 },
    step_mw: 33,
    case: 4,
    policyLabel: "10",
  };
  assert.match(frequencyLabel(meta), /无支援.*非闭环/);
  assert.match(
    protocolLabel(meta),
    /冻结互换 · 10.*29\.9–59\.8 s，到账窗口 \[30, 60\)/,
  );
  assert.match(
    protocolLabel({
      ...meta,
      protocol: "r59",
      arm: "both",
      plan: "base",
      start_s: 1.2,
      duration_s: 3.9,
    }),
    /R5\.9 · both · base.*1\.2–3\.8 s/,
  );
});
