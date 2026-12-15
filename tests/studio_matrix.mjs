import {
  readInput,
  transferLabel,
  policyName,
} from "../studio/web/matrix-input.js";
import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { gzipSync } from "node:zlib";
import { readMatrix, transferAction } from "../studio/web/matrix.js";

function fixture() {
  const ledger = {};
  for (const [site, bus] of [
    ["IEEE13", 6],
    ["IEEE37", 5],
    ["IEEE34", 8],
  ])
    ledger[site] = { bus, spec: { site, copies: 1 } };
  const decisions = Array.from({ length: 350 }, (_, i) => ({
    index: 300 + i * 2,
    orders: [1, 2, 3],
    offers: [2, 4, 6],
    request: 9,
    bid: 3,
  }));
  const rows = Array.from({ length: 1000 }, (_, i) => ({
    index: i,
    issued: i <= 300 ? null : 2 * Math.floor((i - 1) / 2),
    sites: [1, 2, 3].map((n) => ({
      pcc_order_mw: i <= 300 ? 0 : n,
      delivered_mw: n / 2,
      battery_mw: 0,
      pv_delta_mw: n / 4,
      soc: 0.3,
      p_mw: 2,
      q_mvar: -0.5,
      loading: 0.9,
      devices: [1, 2].map((id) => ({
        id: "pv" + id,
        kind: "pv",
        bus: String(n),
        p_mw: n,
        q_mvar: 0,
        ramp_mw_s: 1,
        soc: null,
        ramp_limited: false,
      })),
    })),
  }));
  return {
    step_mw: 25,
    case: 4,
    reserve_mw: 7.2,
    policy: "credit-17011",
    ledger,
    decisions,
    rows,
  };
}
function file(data, gzip = false) {
  const text = JSON.stringify(data);
  return new File(
    [gzip ? gzipSync(text) : text],
    gzip ? "matrix.json.gz" : "matrix.json",
  );
}

test("派单与实际执行按两套时刻对齐，保留系统请求、分配和双向功率", async () => {
  const rows = await readMatrix(file(fixture(), true));
  assert.equal(rows.meta.arm, "credit-17011");
  assert.equal(rows[300].decision.index, 300);
  assert.equal(rows[300].issued, null);
  assert.equal(rows[300].systemRequest, null);
  assert.equal(rows[300].sites[1].offer, null);
  assert.equal(rows[301].decision, null);
  assert.equal(rows[301].systemRequest, 9000);
  assert.equal(rows[302].issued, 30);
  assert.equal(rows[302].decision.index, 302);
  assert.equal(rows[302].device, 30.2);
  assert.equal(rows[302].receive, 30.3);
  assert.deepEqual(
    rows[302].sites.map((s) => s.bid),
    [0, 1, 1],
  );
  assert.deepEqual(
    rows[302].sites.map((s) => s.offer),
    [6000, 2000, 4000],
  );
  assert.deepEqual(
    rows[302].sites.map((s) => s.request),
    [3000, 1000, 2000],
  );
  assert.equal(rows[302].sites[0].pv, 6000);
  assert.equal(rows[302].sites[0].devices[1].bus, "3");
  assert.deepEqual(rows[302].actual.IEEE34.pcc, [2000, -500]);
  assert.equal(rows.at(-1).end, 100);
  assert.equal(rows.at(-1).hz, null);
  assert.equal(rows.trace.length, 5001);
  assert.deepEqual(rows.trace.at(-1), [100, null]);
});
test("可选并网点读数缺测不填零", async () => {
  const data = fixture();
  delete data.rows[301].sites[0].p_mw;
  const rows = await readMatrix(file(data));
  assert.equal(rows[301].actual.IEEE13.pcc, undefined);
});
test("拒绝派单错位、重复设备及不完整窗口", async () => {
  const data = fixture();
  data.rows[302].issued = 302;
  await assert.rejects(readMatrix(file(data)), /错位/);
  data.rows[302].issued = 300;
  data.rows[4].sites[0].devices[0].id = "pv2";
  await assert.rejects(readMatrix(file(data)), /设备编号/);
  data.rows.pop();
  await assert.rejects(readMatrix(file(data)), /不完整/);
});

test("拒绝非数值无功和非布尔校正状态", async () => {
  for (const patch of [{ q_used: "false" }, { delivered_mvar: "-1" }]) {
    const data = fixture();
    Object.assign(data.rows[300].sites[1], patch);
    await assert.rejects(readMatrix(file(data)), /无功/);
  }
});
test("无支援输入必须匹配扰动、时间轴与上行延迟对应的请求", async () => {
  const frames = await readMatrix(file(fixture()));
  const rows = frames.trace.map(([t]) => [t, 50]);
  for (const f of frames)
    if (f.decision) rows[f.decision.index * 5 - 2][1] = 50 - 0.05 - 9 / 80;
  const input = (name = "step25.csv") => new File([rows.join("\n")], name);
  assert.equal((await readInput(input(), frames)).length, 5001);
  assert.equal(frames.trace[1498][1], null);
  await assert.rejects(readInput(input("step30.csv"), frames), /扰动/);
  rows[1498][1] = 50;
  await assert.rejects(readInput(input(), frames), /请求/);
  rows[1][0] = 0;
  await assert.rejects(readInput(input(), frames), /时间轴/);
});

function fixture56() {
  const data = fixture();
  Object.assign(data, {
    source: "external-bus8",
    reserve_mw: 10,
    policy: "response-17011",
  });
  for (const d of data.decisions) {
    delete d.bid;
    d.action = 10;
    d.request = 5;
    d.orders = [3, 2, 0];
  }
  for (const r of data.rows)
    r.sites.forEach((s, j) => {
      s.pcc_order_mw = r.issued == null ? 0 : [3, 2, 0][j];
      s.mode = j;
      s.battery_target_mw = 0.35;
      s.pv_target_mw = 0.12;
    });
  return data;
}

test("R5.6 转移动作按执行引用对齐，站内目标保持独立", async () => {
  const data = fixture56();
  data.decisions[1].action = null;
  const rows = await readMatrix(file(data, true));
  assert.equal(rows.meta.source, "external-bus8");
  assert.equal(rows[300].transfer, null);
  assert.equal(rows[300].sites[0].baseMW, null);
  assert.equal(rows[300].sites[0].shiftMW, null);
  assert.deepEqual(rows[302].transfer, {
    from: "IEEE34",
    to: "IEEE13",
    fraction: 1,
    action: 10,
  });
  assert.deepEqual(
    rows[302].sites.map((s) => s.raw.mode),
    [2, 0, 1],
  );
  assert.deepEqual(
    rows[302].sites.map((s) => s.bid),
    [null, null, null],
  );
  assert.deepEqual(
    rows[302].sites.map((s) => s.baseMW),
    [2 / 3, 7 / 3, 2],
  );
  assert.equal(rows[302].sites[0].shiftMW, -2 / 3);
  assert.equal(rows[302].sites[0].raw.pv_target_mw, 0.12);
  assert.equal(rows[302].sites[0].pvDelta, 750);
  assert.equal(rows[303].transfer.action, null);
});

test("规则按订单对比带符号的限幅合同，不强行补足差额", async () => {
  const data = fixture56();
  data.policy = "legacy";
  for (const d of data.decisions) d.action = null;
  data.decisions[0].request = 12;
  data.decisions[1].request = -12;
  const rows = await readMatrix(file(data));
  assert.deepEqual(
    rows[301].sites.map((s) => s.baseMW),
    [20 / 15, 70 / 15, 4],
  );
  assert.deepEqual(
    rows[303].sites.map((s) => s.baseMW),
    [-20 / 15, -70 / 15, -4],
  );
  assert.equal(rows[301].sites[2].shiftMW, -2);
});

test("R5.6 拒绝非法动作、混用旧掩码、站内模式和目标缺测", async () => {
  for (const alter of [
    (d) => (d.decisions[0].action = 13),
    (d) => (d.decisions[0].action = 9),
    (d) => (d.decisions[0].bid = 0),
    (d) => (d.rows[0].sites[0].mode = 3),
    (d) => (d.rows[0].sites[0].pv_target_mw = null),
    (d) => (d.reserve_mw = 7.2),
  ]) {
    const data = fixture56();
    alter(data);
    await assert.rejects(readMatrix(file(data)), /固定输入轨迹/);
  }
});

test("转移动作按有序站对依次编码一半和全部", () => {
  for (const [i, [src, dest]] of [
    [13, 37],
    [13, 34],
    [37, 13],
    [37, 34],
    [34, 13],
    [34, 37],
  ].entries()) {
    for (const j of [0, 1]) {
      const action = i * 2 + j + 1;
      assert.deepEqual(transferAction(action), {
        action,
        from: "IEEE" + src,
        to: "IEEE" + dest,
        fraction: j === 0 ? 0.5 : 1,
      });
    }
  }
  for (const action of [0, null])
    assert.deepEqual(transferAction(action), {
      action,
      from: null,
      to: null,
      fraction: null,
    });
});

test("相同策略名按版本显示，无可转量时不画方向", () => {
  assert.equal(policyName("fixed"), "固定分配");
  assert.equal(policyName("fixed", "external-bus8"), "固定上层 + 学习站内");
  assert.equal(
    transferLabel({
      transfer: transferAction(10),
      sites: [{ shiftMW: 0 }, { shiftMW: 0 }, { shiftMW: 0 }],
    }),
    "动作 10 · 无实际转移",
  );
});

function fixture57() {
  const data = fixture56();
  Object.assign(data, {
    protocol: "r57",
    policy: "cross-17011",
    controller: { upper: "cross", lower: "happo", seed: 17011 },
  });
  for (const d of data.decisions) {
    delete d.action;
    d.z = [0.2, -0.3];
  }
  for (const row of data.rows)
    row.sites.forEach((site, j) => {
      delete site.mode;
      const name = ["IEEE13", "IEEE37", "IEEE34"][j];
      site.devices.forEach((device, i) => {
        Object.assign(device, {
          agent_id: name + "/" + device.id,
          active: true,
          target_mw: 0.1,
          terminal_p_mw: i === 0 ? 0.250001 : 0,
          terminal_q_mvar: 0,
          voltage_pu:
            name === "IEEE37" ? { AB: 1, BC: 1, CA: 1 } : { A: 1, B: 1, C: 1 },
          meter_source: "opendss_solve",
          base_mw: i === 0 ? 0.2 : 0,
        });
        if (i === 1) Object.assign(device, { kind: "battery", soc: 0.4 });
      });
    });
  return data;
}

test("R5.7 保留层级与连续动作，站级实发只汇总端口读回", async () => {
  const data = fixture57();
  const rows = await readMatrix(file(data, true));
  assert.equal(rows.meta.protocol, "r57");
  assert.deepEqual(rows.meta.controller, data.controller);
  assert.deepEqual(rows[300].decision.z, [0.2, -0.3]);
  assert.equal(rows[301].transfer, null);
  const site = rows[301].sites[1];
  assert.equal(site.raw.battery_mw, 0);
  assert.equal(site.devices[0].p_mw, 1);
  assert.equal(site.devices[0].target_mw, 0.1);
  assert.ok(Math.abs(site.pv - 250.001) < 1e-8);
  assert.ok(Math.abs(site.pvDelta - 50.001) < 1e-8);
  assert.equal(site.battery, 0);
  assert.equal(site.bid, null);
  assert.equal(site.baseMW, 7 / 3);
  assert.equal(site.shiftMW, 3 - 7 / 3);
});

test("R5.7 初始复用与缺测分开，不能用设定填充读回", async () => {
  const data = fixture57();
  const [pv, battery] = data.rows[0].sites[0].devices;
  pv.meter_source = "opendss_initial";
  delete pv.terminal_p_mw;
  battery.terminal_p_mw = null;
  const rows = await readMatrix(file(data));
  const first = rows[0].sites[1];
  assert.equal(first.devices[0].meter_source, "opendss_initial");
  assert.equal(first.pv, null);
  assert.equal(first.pvDelta, null);
  assert.equal(first.battery, null);
});

test("R5.7 拒绝错误的控制者、量测来源、相别与旧版动作", async () => {
  const data = fixture57();
  const target = data.rows[0].sites[1].devices[0];
  for (const [obj, key, bad] of [
    [data.controller, "upper", "ppo"],
    [target, "agent_id", "IEEE13/pv1"],
    [target, "meter_source", "estimate"],
    [target, "voltage_pu", { A: 1 }],
    [data.decisions[0], "action", 0],
    [data.decisions[0], "z", [0]],
  ]) {
    const prev = obj[key];
    obj[key] = bad;
    await assert.rejects(readMatrix(file(data)), /固定输入轨迹/);
    if (prev === undefined) delete obj[key];
    else obj[key] = prev;
  }
});
