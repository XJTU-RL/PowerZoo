import { test } from "node:test";
import assert from "node:assert/strict";
import { File } from "node:buffer";
import { gzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import {
  inspectTrace,
  filterRecords,
  fingerprint,
} from "../studio/web/experiment-catalog.js";

test("JSONL 读取 manifest，版本和来源不依赖文件名", async () => {
  const header = {
    phase: "manifest",
    schema: "powerzoo.lfc.display.v1",
    frequency_source: "bus8",
    study_commit: "12345678",
    step_mw: 37,
    arm: "fixed",
    case: 4,
  };
  const bytes = gzipSync(JSON.stringify(header) + "\n" + "x".repeat(1e6));
  const f = new File([bytes], "coi.jsonl.gz");
  const meta = await inspectTrace(f);
  assert.equal(meta.source, "原生 Bus8");
  assert.equal(meta.version, "12345678");
  assert.equal(meta.scenario, 4);
  assert.equal(
    await fingerprint(f),
    createHash("sha256").update(bytes).digest("hex"),
  );
});

test("矩阵仅读取前缀，识别不同协议和外部输入", async () => {
  for (const [version, more] of [
    ["R5.5", {}],
    ["R5.6", { source: "external-bus8" }],
    [
      "R5.7",
      { protocol: "r57", source: "external-bus8", controller: { seed: 0 } },
    ],
  ]) {
    const record = {
      ...more,
      policy: "credit-17011",
      case: 1,
      step_mw: 24,
      reserve_mw: 10,
      rows: [{ policy: "not-a-header", samples: "x".repeat(1e6) }],
    };
    const file = new File([JSON.stringify(record)], "test.json");
    const meta = await inspectTrace(file);
    assert.equal(meta.format, version);
    assert.equal(meta.algorithm, "credit");
    assert.equal(meta.frequency, "step24.csv");
    assert.equal(Number(meta.seed), version === "R5.7" ? 0 : 17011);
  }
});

test("略过辅助数据，损坏压缩文件可报告错误", async () => {
  assert.equal(
    await inspectTrace(new File(['{"samples":[]}'], "weather.json")),
    null,
  );
  await assert.rejects(inspectTrace(new File(["broken"], "bad.json.gz")));
  await assert.rejects(
    inspectTrace({ name: "huge.json", size: 65 * 1024 * 1024 }),
    /64 MiB/,
  );
});

test("目录多词、算法、来源筛选与数值排序不修改原始顺序", () => {
  const rows = [
    {
      file: { name: "a.json" },
      algorithm: "CROSS",
      seed: 17011,
      source: "外部",
      step: 100,
      format: "R5.7",
    },
    {
      file: { name: "b.json" },
      algorithm: "CROSS",
      seed: 0,
      source: "外部",
      step: 20,
      format: "R5.7",
    },
  ];
  assert.deepEqual(filterRecords(rows, "外部 cross", "R5.7", "CROSS", "step"), [
    rows[1],
    rows[0],
  ]);
  assert.equal(filterRecords(rows, "外部 17011", "", "", "seed").length, 1);
  assert.equal(rows[0].step, 100);
});

test("同目录清单只绑定同名轨迹，指纹不符拒绝载入", async () => {
  const { manifests, verifyFile } =
    await import("../studio/web/experiment-catalog.js");
  const trace = new File(["data"], "a.json.gz");
  const digest = await fingerprint(trace);
  const results = new File(
    [JSON.stringify({ a: { sha256: digest } })],
    "results.json",
  );
  const lookup = await manifests([trace, results]);
  assert.equal(lookup(trace).entry.sha256, digest);
  assert.equal(lookup(new File(["data"], "b.json.gz")), null);
  await assert.rejects(
    verifyFile(new File(["wrong"], trace.name), digest),
    /清单/,
  );
});
