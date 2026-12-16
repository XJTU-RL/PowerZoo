import { test } from "node:test";
import assert from "node:assert/strict";
import { heldIndex, plotSeries, stepPath } from "../studio/web/paired-plot.js";
import { devicePlotData } from "../studio/web/decision-pair.js";

test("差值以对照减基准，单侧缺测只断开该侧和差值", () => {
  const { lines, limit } = plotSeries([0, 2, null, 5], [0, null, 7, 2]);
  assert.deepEqual(lines[2], [0, null, null, -3]);
  assert.equal(limit, 3);
  const paths = lines.map((line) =>
    stepPath(
      line,
      (i) => i,
      (v) => v,
      0,
      3,
    ),
  );
  assert.match(paths[0], /H1\.000V2\.000M3/);
  assert.match(paths[1], /M2\.000 7\.000h0H3/);
  assert.equal(paths[2], "M0.000 0.000h0M3.000 -3.000h0");
  assert.throws(() => plotSeries([1], []));
});
test("窗口外的峰值不压缩局部纵轴，微差保留，零值和空值分离", () => {
  const { lo, hi, limit, lines } = plotSeries(
    [999, 2, -2, 0],
    [-100, 3, 0, 0],
    1,
    2,
  );
  assert.deepEqual([lo, hi, limit], [-2, 3, 2]);
  assert.equal(lines[2][0], -1099);
  const tiny = plotSeries([0, 0, NaN], [0, 1e-13, 1]);
  assert.deepEqual(tiny.lines[2], [0, 1e-13, null]);
  assert.ok(tiny.limit > 1e-13);
  assert.ok(plotSeries([null], [null]).hi > 0);
});
test("阶梯线按执行时刻左闭右开定位，支持非均匀、非零起点和单帧", () => {
  const times = [29.9, 30, 30.4, 31];
  for (const [t, i] of [
    [0, 0],
    [29.99, 0],
    [30, 1],
    [30.3999, 1],
    [30.4, 2],
    [32, 3],
  ])
    assert.equal(heldIndex(times, t, 0, 3), i);
  assert.equal(heldIndex(times, 32, 1, 1), 1);
});
test("统计窗按到账筛选，横坐标保留执行拍，旧版只标设定", () => {
  const frames = [299, 300, 301].map((i) => ({
    device: i / 10,
    receive: (i + 1) / 10,
  }));
  frames.meta = {
    protocol: "r59",
    matrix: true,
    hold_s: 0.1,
    event: { start_s: 30, stop_s: 30.2 },
  };
  const focused = [{ target: { metric: "Q" }, unit: "Mvar" }];
  const d = devicePlotData(frames, focused);
  assert.deepEqual(d.times, [29.9, 30, 30.1]);
  assert.deepEqual([d.first, d.last], [0, 1]);
  assert.equal(d.rows[0].name, "端口无功 Q");
  frames.meta.protocol = "r56";
  assert.equal(devicePlotData(frames, focused).rows[0].name, "设定无功 Q");
});
