import { readInput } from "../studio/web/matrix-input.js";
import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { gzipSync } from "node:zlib";
import { readMatrix } from "../studio/web/matrix.js";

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
