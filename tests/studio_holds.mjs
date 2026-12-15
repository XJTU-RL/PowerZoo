// node --test tests/studio_holds.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { gzipSync } from "node:zlib";
import {
  storageState,
  batteryRamp,
  flowReading,
  readHolds,
  demo,
  gap,
  holdIndex,
} from "../studio/web/holds.js";

function hold(slot) {
  return {
    phase: "hold",
    slot,
    write_s: slot + 0.03,
    end_s: slot + 1.03,
    frequency: [slot, 59.98],
    request: { IEEE13: 4, IEEE34: 6, IEEE37: 0 },
    delivered: { IEEE34: 5, IEEE13: 3, IEEE37: -0.01 },
    actual: {
      IEEE34: { battery_kw: [1, 2], pv_kw: 4 },
      IEEE13: { battery_kw: [null, 2] },
    },
  };
}

function file(rows, gzip = false) {
  const text = rows.map((row) => JSON.stringify(row)).join("\n");
  return gzip
    ? new File([gzipSync(text)], "native.jsonl.gz")
    : new File([text], "native.jsonl");
}

const start = { phase: "manifest" };
const end = { phase: "complete" };

test("兼容原文与压缩轨迹，按站排序，缺测保留为空", async () => {
  const rows = [start, hold(20), hold(21), end];
  const frames = await readHolds(file(rows));
  assert.deepEqual(frames, await readHolds(file(rows, true)));
  assert.equal(frames.length, 2);
  assert.deepEqual(frames[0].sites, [
    { request: 6, delivered: 5, battery: 3, pv: 4 },
    { request: 4, delivered: 3, battery: null, pv: null },
    { request: 0, delivered: -0.01, battery: null, pv: null },
  ]);
});

test("拒绝额外站点和缺失的计量值", async () => {
  for (const key of ["request", "delivered", "actual"]) {
    const row = hold(20);
    row[key].IEEE123 = 0;
    await assert.rejects(readHolds(file([start, row, end])), /站点/);
  }
  const row = hold(20);
  delete row.delivered.IEEE13;
  await assert.rejects(readHolds(file([start, row, end])), /数值/);
});

test("拒绝重复、跳帧、非一秒间隔和错误的段长", async () => {
  for (const row of [
    hold(20),
    hold(22),
    { ...hold(21), slot: 22 },
    { ...hold(21), write_s: 21.5, end_s: 22.5 },
    { ...hold(21), end_s: 23 },
  ]) {
    await assert.rejects(
      readHolds(file([start, hold(20), row, end])),
      /执行段/,
    );
  }
});

test("拒绝截断和拼接", async () => {
  await assert.rejects(readHolds(file([start, hold(20)])));
  await assert.rejects(
    readHolds(file([start, hold(20), end, start, hold(21), end])),
  );
});

test("合成示例为三站 24 帧", () => {
  assert.equal(demo().length, 24);
  assert.ok(demo().every((frame) => frame.sites.length === 3));
});

test("拒绝测频时间轴错位", async () => {
  const row = hold(21);
  row.frequency[0] -= 0.2;
  await assert.rejects(
    readHolds(file([start, hold(20), row, end])),
    /测频时间/,
  );
});

test("三站静态目录保持接入母线和可定位的全量设备", async () => {
  const { catalogs } = await import("../studio/web/feeder-catalog.js");
  const { layout } = await import("../studio/web/scene.js");
  for (const [network, count, buses] of [
    ["IEEE34", 159, ["890", "832", "832"]],
    ["IEEE13", 57, ["680", "675"]],
    ["IEEE37", 115, ["701", "730", "709"]],
  ]) {
    const devices = catalogs[network];
    assert.equal(Object.keys(devices).length, count);
    const { pos } = layout(devices, network.slice(4) + "Bus");
    for (const [id, d] of Object.entries(devices)) {
      assert.ok(pos[id]?.every(Number.isFinite), id);
      for (const bus of d.parents ?? []) assert.equal(devices[bus].kind, "Bus");
    }
    const roles = ["Storage", "PVSystem"].flatMap((kind) =>
      Object.values(devices)
        .filter((d) => d.kind === kind)
        .map((d) => d.parents[0].slice(4)),
    );
    assert.deepEqual(roles, buses);
  }
});

function r52() {
  const manifest = {
    phase: "manifest",
    schema: "powerzoo.lfc.display.v1",
    nominal_hz: 50,
    measurement_s: 0.02,
    hold_s: 0.1,
    duration_s: 100,
    dispatch_s: 0.2,
    arm: "droop",
    frequency_source: "coi",
    step_mw: 18,
    event: { bus: 6, start_s: 30, stop_s: 60 },
    units: {
      frequency: "Hz",
      time: "s",
      request: "kW",
      delivered: "kW",
      soc: "fraction",
    },
    ports: { IEEE13: 6, IEEE37: 5, IEEE34: 8 },
  };
  const samples = Array.from({ length: 5001 }, (_, k) => [
    k / 50,
    k === 1559 ? 49.90152 : 50,
  ]);
  const frames = Array.from({ length: 1000 }, (_, i) => ({
    phase: "hold",
    slot: i,
    write_s: i / 10,
    end_s: (i + 1) / 10,
    issued_s: null,
    device_s: null,
    frequency: samples[i * 5],
    request: { IEEE13: -400, IEEE37: 20, IEEE34: 0 },
    delivered: { IEEE13: -390, IEEE34: 2, IEEE37: 25 },
    actual: {
      IEEE13: {
        battery_kw: -200,
        pv_kw: 1000,
        pv_delta_kw: -180,
        soc_after: 0.63,
      },
    },
  }));
  return [
    manifest,
    { phase: "frequency_trace", samples },
    ...frames,
    { phase: "complete", holds: 1000, frequency_samples: 5001 },
  ];
}

test("R5.2 全量测频与右开功率区间共用时间轴，站级数据保持 kW", async () => {
  for (const zipped of [false, true]) {
    const frames = await readHolds(file(r52(), zipped));
    assert.equal(frames.meta.arm, "droop");
    assert.equal(frames.length, 1000);
    assert.equal(frames.trace.length, 5001);
    assert.equal(frames.trace[1559][1], 49.90152);
    assert.equal(holdIndex(frames, 31.18), 311);
    assert.equal(holdIndex(frames, 31.2), 312);
    assert.equal(holdIndex(frames, 100), 999);
    assert.deepEqual(frames[311].sites.map(gap), [0, 10, 0]);
    assert.equal(frames[311].sites[0].battery, null);
    assert.equal(frames[311].sites[1].battery, -200);
    assert.equal(frames[311].sites[1].soc, 0.63);
    assert.equal(frames[311].sites[1].pvDelta, -180);
  }
  assert.equal(gap({ request: -10, delivered: 2 }), 12);
  assert.equal(gap({ request: 0, delivered: -3 }), 0);
});
test("R5.2 拒绝错误版本、单位、时钟、来源和截断证据", async () => {
  for (const corrupt of [
    (r) => (r[0].schema += ".other"),
    (r) => (r[0].units.request = "MW"),
    (r) => (r[0].ports.IEEE13 = 5),
    (r) => (r[0].frequency_source = "unknown"),
    (r) => (r[0].hold_s = 1),
    (r) => r[1].samples.pop(),
    (r) => (r[1].samples[7][0] = 0.08),
    (r) => (r[2].frequency = [0, 51]),
    (r) => (r[2].issued_s = 1),
    (r) => (r[2].actual.IEEE13.soc_after = 63),
    (r) => r[7].slot++,
    (r) => r.at(-1).frequency_samples--,
    (r) => r.at(-1).holds--,
    (r) => r.splice(1, 1),
    (r) => r.splice(1, 0, r[1]),
    (r) => r.pop(),
  ]) {
    const rows = r52();
    corrupt(rows);
    await assert.rejects(readHolds(file(rows)));
  }
});

test("扩容后的等值轨迹按文件读取合约和增益，站级数据不拆分", async () => {
  const rows = r52();
  Object.assign(rows[0], {
    contract_mw: 7.2,
    gain_mw_per_hz: 80,
    arm: "adaptive",
  });
  const frames = await readHolds(file(rows, true));
  assert.equal(frames.meta.contract_mw, 7.2);
  assert.equal(frames.meta.gain_mw_per_hz, 80);
  assert.equal(frames.meta.frequency_source, "coi");
  assert.equal(frames[0].aggregate, true);
  assert.equal(frames[0].sites[1].pv, 1000);
  assert.equal(frames[0].sites[0].pv, null);
});

test("拒绝非数字参数、错位的全量测频和混入站级数据的单机数组", async () => {
  for (const corrupt of [
    (r) => (r[0].contract_mw = "7.2"),
    (r) => (r[0].gain_mw_per_hz = -80),
    (r) => (r[0].ports.IEEE123 = 3),
    (r) => (r[0].event.stop_s = 30),
    (r) => (r[0].event.stop_s = 101),
    (r) => (r[3].device_s = 0.1),
    (r) => (r[2].actual.IEEE13 = []),
    (r) => (r[2].issued_s = 0),
    (r) => (r[2].actual.IEEE13.battery_kw = [100]),
    (r) => r.splice(3, 0, r.splice(1, 1)[0]),
    (r) => r.splice(4, 0, { phase: "unrecognized" }),
  ]) {
    const rows = r52();
    corrupt(rows);
    await assert.rejects(readHolds(file(rows)));
  }
});

test("读取无支援与原生测频标识，保留文件中的扰动区间和控制时刻", async () => {
  const rows = r52();
  Object.assign(rows[0], {
    arm: "none",
    frequency_source: "bus8",
    event: { bus: 6, start_s: 20, stop_s: 45 },
    uplink_s: 0.04,
    downlink_s: 0.04,
  });
  Object.assign(rows[4], { issued_s: 0, device_s: 0.1 });
  const frames = await readHolds(file(rows));
  assert.equal(frames.meta.arm, "none");
  assert.equal(frames.meta.frequency_source, "bus8");
  assert.deepEqual(frames.meta.event, rows[0].event);
  assert.equal(frames[2].issued, 0);
  assert.equal(frames[2].device, 0.1);
});

test("站级储能按实发区分充放、浮点残差与缺测", () => {
  assert.deepEqual([-4, 0, 2e-15, 7, null, undefined].map(storageState), [
    "充电",
    "待机",
    "待机",
    "放电",
    "缺测",
    "缺测",
  ]);
});

test("粒子区分原生并网点进口与调节增量，缺测不替代", () => {
  const frame = {
    sites: [{ delivered: 45 }],
    actual: { IEEE34: { pcc: [125, -8] } },
  };
  assert.deepEqual(flowReading(frame, 0), { kind: "pcc", kw: 125 });
  frame.actual.IEEE34.pcc[0] = -32;
  assert.equal(flowReading(frame, 0).kw, -32);
  delete frame.actual;
  assert.equal(flowReading(frame, 0).kw, null);
  frame.aggregate = true;
  assert.deepEqual(flowReading(frame, 0), { kind: "delta", kw: -45 });
  frame.sites[0].delivered = -3;
  assert.equal(flowReading(frame, 0).kw, 3);
});

test("合成电量随放电下降，示意电压按帧变化", () => {
  const rows = demo();
  assert.ok(rows[8].sites[0].soc < rows[0].sites[0].soc);
  assert.equal(flowReading(rows[8], 0).kind, "delta");
  assert.notEqual(
    rows[0].demoVoltage("IEEE34", "800"),
    rows[8].demoVoltage("IEEE34", "800"),
  );
});

test("原生参考轨迹保留副本数与时钟核验状态，拒绝无效份数", async () => {
  const rows = r52();
  const copies = { IEEE34: 16, IEEE13: 48, IEEE37: 32 };
  Object.assign(rows[0], {
    feeder_copies: copies,
    fixed_input_gate: false,
    electrical_step_s: 0.02,
    arm: "fixed",
    frequency_source: "bus8",
  });
  const data = await readHolds(file(rows));
  assert.deepEqual(data.meta.feeder_copies, copies);
  assert.equal(data.meta.fixed_input_gate, false);
  for (const bad of [
    null,
    {},
    { ...copies, IEEE34: 0 },
    { ...copies, IEEE37: 1.5 },
  ]) {
    rows[0].feeder_copies = bad;
    await assert.rejects(readHolds(file(rows)), /份数/);
  }
});

test("爬坡率按相邻执行时刻的储能实发差分，不把缺测当零", () => {
  const f = (device, battery) => ({ device, sites: [{ battery }] });
  assert.equal(batteryRamp(f(1, 40), f(1.5, 10), 0), -60);
  assert.equal(batteryRamp(f(1, 40), f(1.5, 40), 0), 0);
  for (const prev of [undefined, f(null, 0), f(1, null), f(2, 20)])
    assert.equal(batteryRamp(prev, f(2, 20), 0), null);
});

test("逐秒主网只关联生效且分配匹配的派单，扰动按站点定位", async () => {
  const data = await readHolds(
    file([
      { ...start, identity: { case: { disturbance_site: "IEEE37" } } },
      {
        phase: "dispatch",
        sampled: 19,
        effective: 20,
        expiry: 21,
        demand_kw: 12,
        data: hold(20).request,
      },
      { ...hold(20), event_kw: 23 },
      hold(21),
      end,
    ]),
  );
  assert.equal(data[0].systemRequest, 12);
  assert.equal(data[0].issued, 19);
  assert.deepEqual(data[0].gridEvent, { bus: 5, kw: 23 });
  assert.equal(data[1].systemRequest, undefined);
});
