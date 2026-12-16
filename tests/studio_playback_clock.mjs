import { test } from "node:test";
import assert from "node:assert/strict";
import { createPlaybackClock } from "../studio/web/playback-clock.js";

function fixture() {
  const frames = [],
    states = [],
    callbacks = new Map();
  let time = 0,
    uid = 0;
  const clock = createPlaybackClock({
    move: (i) => frames.push(i),
    onPlaying: (value) => states.push(value),
    now: () => time,
    schedule(fn) {
      callbacks.set(++uid, fn);
      return uid;
    },
    cancel: (id) => callbacks.delete(id),
  });
  function tick(ms) {
    time = ms;
    const queued = [...callbacks.values()];
    callbacks.clear();
    for (const fn of queued) fn(ms);
  }
  return { frames, states, clock, callbacks, tick };
}

test("非均匀时标按执行拍左闭右开，末拍自动暂停，再播放回到首帧", () => {
  const { frames, states, clock, callbacks, tick } = fixture();
  const times = [29.9, 30, 30.02, 30.3];
  clock.play(times, 0, 1);
  tick(99);
  assert.deepEqual(frames, []);
  tick(100);
  tick(119);
  tick(120);
  assert.deepEqual(frames, [1, 2]);
  tick(400);
  assert.deepEqual(frames, [1, 2, 3]);
  assert.deepEqual(states, [true, false]);
  assert.equal(callbacks.size, 0);
  clock.play(times, 3, 2);
  assert.deepEqual(frames, [1, 2, 3, 0]);
  tick(450);
  assert.equal(frames.at(-1), 1);
});
test("单网每步 1600 毫秒，倍速切换保留步内进度，掉帧后按起点追时", () => {
  const { clock, tick, frames, callbacks } = fixture();
  const times = [0, 1.6, 3.2, 4.8, 6.4];
  clock.play(times, 0);
  tick(1599);
  assert.equal(frames.length, 0);
  tick(1600);
  tick(2400);
  clock.play(times, 1, 2);
  assert.equal(callbacks.size, 1);
  tick(2799);
  assert.deepEqual(frames, [1]);
  tick(2800);
  tick(4560);
  assert.deepEqual(frames, [1, 2, 4]);
  assert.equal(clock.playing, false);
});
test("更换时间轴、暂停后，旧回调不得驱动新回放", () => {
  const { clock, tick, frames, callbacks } = fixture();
  clock.play([1, 2], 0);
  const old = [...callbacks.values()][0];
  clock.play([4, 5, 6], 1, 0.5);
  old(1000);
  assert.deepEqual(frames, []);
  tick(1999);
  clock.pause();
  tick(3000);
  assert.equal(clock.playing, false);
  assert.deepEqual(frames, []);
});
test("单帧不启动，拒绝无效时刻、起点及倍速", () => {
  const { clock, states } = fixture();
  clock.play([9], 0);
  assert.deepEqual(states, []);
  for (const times of [[], [1, 1], [NaN, 2], [3, 0]])
    assert.throws(() => clock.play(times, 0), RangeError);
  for (const index of [-1, 0.4, 2])
    assert.throws(() => clock.play([1, 2], index), RangeError);
  for (const speed of [0, -1, Infinity, NaN])
    assert.throws(() => clock.play([1, 2], 0, speed), RangeError);
});
