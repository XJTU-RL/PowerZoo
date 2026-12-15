// node --test tests/studio_holds.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { gzipSync } from "node:zlib";
import { readHolds, demo } from "../studio/web/holds.js";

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
