import { decisionSnapshot } from "../studio/web/decision-view.js";
import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { createHash } from "node:crypto";
import { parse59, readInput59 } from "../studio/web/matrix59.js";

function fixture() {
  const csv = Array.from(
    { length: 5001 },
    (_, i) => i / 50 + "," + (i === 1498 ? 49.9 : 50),
  ).join("\n");
  const demand = createHash("sha256").update(csv).digest("hex");
  const action = Array.from({ length: 22 }, () => [0, 0]);
  action[5] = [-1, 0];
  action[21] = [1, 0];
  const sites = ["IEEE13", "IEEE37", "IEEE34"].map((site, j) =>
    Array.from({ length: 300 }, (_, k) => {
      const order = k === 2 || k === 3 ? [2, 1.5, 0.5][j] : 0;
      return {
        site,
        index: 299 + k,
        order_mw: order,
        pcc_order_mw: order,
        delivered_mw: order,
        delivered_mvar: 0,
        offer_mw: j + 1,
        loading: 0.6,
        soc: 0.5,
        p_mw: 70 - order,
        q_mvar: 1,
        loss_mw: 1,
        tap_request: j === 0 && k === 157 ? -1 : 0,
        cap_request: j === 2 && k === 207 ? 1 : 0,
        tap_name: ["reg1,reg2,reg3", "creg1a,creg1c", "creg1a,creg1b,creg1c"][
          j
        ],
        cap_name: ["cap2", null, "c844"][j],
        tap_state: j === 1 ? [0, 0] : [0, 0, 0],
        cap_state: j === 1 ? null : 1,
        tap_ops: 0,
        cap_ops: 0,
        rejected: false,
        devices: Array.from({ length: j ? 6 : 4 }, (_, h) => {
          const pv = h >= (j ? 4 : 2);
          return {
            id: "unit" + h,
            bus: "bus" + h,
            kind: pv ? "pv" : "battery",
            soc: pv ? null : 0.5,
            meter_source: "opendss_solve",
            p_mw: pv ? 1 : 0,
            q_mvar: 0,
            target_mw: 0,
            target_mvar: 0.1,
            terminal_p_mw: pv ? 1.000001 : 0,
            terminal_q_mvar: 0,
            base_mw: pv ? 1 : 0,
            rated_mw: 2,
            ramp_mw_s: 2,
            available_mw: 2,
            ramp_limited: false,
            cap_mw: 1,
            next_upper_mw: 0.5,
            next_lower_mw: 0,
            voltage_pu:
              j === 1 ? { AB: 1, BC: 1, CA: 1 } : { A: 1, B: 1, C: 1 },
          };
        }),
      };
    }),
  );
  return {
    csv,
    data: {
      protocol: "r59",
      source: "external-bus8",
      label: "both-17011",
      scenario: "p32-c4",
      plan: "base",
      policy: "a".repeat(64),
      demand,
      returns: [0, 0, 0],
      action,
      sites,
    },
  };
}

test("三站按名称重排，动作与执行时钟分离，不以设定替代读回", () => {
  const { data } = fixture(),
    f = parse59(data);
  assert.equal(f.length, 300);
  assert.deepEqual(f.trace[0], [29.9, null]);
  assert.deepEqual(f.trace.at(-1), [59.9, null]);
  assert.equal(f.trace.length, 1501);
  assert.equal(f[0].receive, 30);
  assert.equal(f.at(-1).t, 59.8);
  assert.equal(f.at(-1).receive, 59.9);
  assert.deepEqual(
    f.slice(0, 5).map((r) => r.issued),
    [null, null, 30, 30, 30.2],
  );
  assert.deepEqual(
    f[2].sites.map((s) => s.request),
    [500, 2000, 1500],
  );
  assert.equal(f[2].sites[2].raw.site, "IEEE37");
  assert.ok(Math.abs(f[2].sites[1].pvDelta - 0.002) < 1e-8);
  assert.equal(f[2].systemRequest, null);
  assert.equal(f[157].sites[1].raw.tap_request, -1);
  assert.equal(f[207].sites[0].raw.cap_request, 1);
});

test("拒绝错站、错误机械时刻及缺失端口量测", () => {
  for (const alter of [
    (r) => (r.site = "IEEE37"),
    (r) => (r.index = 300),
    (r) => (r.tap_name = 1),
    (r) => (r.cap_name = "cap1"),
    (r) => (r.raw_violation = "1"),
    (r) => (r.tap_request = -1),
    (r) => delete r.devices[0].terminal_p_mw,
    (r) => delete r.devices[0].voltage_pu.B,
  ]) {
    const { data } = fixture();
    alter(data.sites[0][0]);
    assert.throws(() => parse59(data), /R5.9/);
  }
});

test("无支援输入以原始字节核验，保留窗口端点并校验延迟", async () => {
  const { data, csv } = fixture(),
    f = parse59(data);
  const file = new File([csv], "step32.csv");
  const trace = await readInput59(file, f);
  assert.equal(trace.length, 1501);
  assert.deepEqual(trace[3], [29.96, 49.9]);
  assert.deepEqual(trace.at(-1), [59.9, 50]);
  assert.equal(f.trace[3][1], null);
  await assert.rejects(
    readInput59(new File([csv + "\n"], file.name), f),
    /SHA-256/,
  );
  f[2].sites[0].request = 0;
  await assert.rejects(readInput59(file, f), /订单/);
});

test("30.6 秒设备先使用新偏好，下一拍才执行新上层派单", () => {
  const frames = parse59(fixture().data);
  const first = decisionSnapshot(frames, 7, "grid", null).cards;
  assert.equal(first[0][1], "30.4 s");
  assert.equal(Object.fromEntries(first[0][2])["上层偏好"], "选择前");
  assert.match(Object.fromEntries(first[1][2])["设备偏好"], /30.6/);
  assert.match(
    Object.fromEntries(decisionSnapshot(frames, 8, "grid", null).cards[0][2])[
      "上层偏好"
    ],
    /30.6/,
  );
});

import { readMatrix } from "../studio/web/matrix.js";
import { inspectTrace, manifests } from "../studio/web/experiment-catalog.js";

function swap() {
  const { data, csv } = fixture();
  const { sites, action, source, returns } = data;
  return {
    csv,
    data: {
      protocol: "r510",
      arm: "10",
      upper: "both-123",
      lower: "random-123",
      seed: 123,
      case: 4,
      step: 33,
      action,
      source,
      metrics: { mean_mw: 0, returns },
      sites,
    },
  };
}
test("R5.10 目录和回放保留上下层来源，外部频率独立核对订单", async () => {
  const { csv, data } = swap();
  const file = new File([JSON.stringify(data)], "swap-10-123-p33-c4.json");
  const entry = await inspectTrace(file);
  assert.equal(entry.format, "R5.10");
  assert.equal(entry.algorithm, "10 · 主网改革 / 设备基线");
  assert.equal(entry.frequency, "step33.csv");
  const frames = await readMatrix(file);
  assert.equal(frames.meta.protocol, "r510");
  assert.deepEqual(frames.meta.returns, data.metrics.returns);
  assert.equal(frames.meta.metrics.mean_mw, 0);
  assert.equal(frames.meta.source, "external-bus8");
  assert.equal(frames[0].hz, null);
  const input = new File([csv], entry.frequency);
  assert.equal((await readInput59(input, frames)).length, 1501);
  frames[2].sites[0].request = 0;
  await assert.rejects(readInput59(input, frames), /订单/);
  const record = {
    file: file.name,
    metrics: data.metrics,
    sha256: "a".repeat(64),
  };
  const lookup = await manifests([
    file,
    new File([JSON.stringify([record])], "panel.json"),
  ]);
  assert.deepEqual(lookup(file).entry, record);
});
test("R5.10 策略位、来源种子、统计和端口字段须匹配", () => {
  const { data } = swap();
  for (const patch of [
    { arm: "11" },
    { seed: 0 },
    { metrics: {} },
    { upper: "random-123" },
    { source: "closed" },
  ]) {
    assert.throws(() => parse59({ ...data, ...patch }), /R5.10/);
  }
  const alt = parse59({ ...data, arm: "11", lower: "both-123" });
  assert.match(alt.meta.policyLabel, /主网改革.*设备改革/);
  delete data.sites[0][0].devices[0].terminal_p_mw;
  assert.throws(() => parse59(data), /端口|读回/);
});

test("R5.11 同订单按 P/Q 标识来源，跨站偏好跳过机械槽位", async () => {
  const { data, csv } = swap();
  Object.assign(data, { protocol: "r511", lower: ["both-123", "random-123"] });
  for (const i of [1, 7, 14]) data.action[i] = [i / 100, 0];
  assert.match(parse59(data).meta.policyLabel, /有功 both .*无功 random/);
  assert.throws(() => parse59({ ...data, arm: "01" }), /策略/);
  Object.assign(data, {
    step: 32.5,
    arm: "split",
    lower: ["split-123", "split-123"],
  });
  const file = new File([JSON.stringify(data)], "pq-split-123-p32.5-c4.json");
  const entry = await inspectTrace(file);
  assert.equal(entry.format, "R5.11");
  assert.equal(entry.frequency, "step32_5.csv");
  const frames = await readMatrix(file);
  assert.equal(
    (await readInput59(new File([csv], entry.frequency), frames)).length,
    1501,
  );
  assert.equal(frames[6].sites[0].devices[0].preference_q, null);
  assert.equal(frames[7].sites[0].devices[0].preference_q, 0);
  assert.deepEqual(
    frames[105].sites.map((s) => s.devices[0].preference_p),
    [0.14, 0.01, 0.07],
  );
  assert.equal(frames[105].receive, 40.5);
  data.sites[0][105].devices[0].id = "other";
  assert.throws(() => parse59(data), /槽位/);
});
