// 只按时间戳选择已有样本，采样、渲染和播放速度相互独立。
// 由起点和经过的实时时间计算目标位置，渲染耗时不会累积到下一拍。
export function createPlaybackClock({
  move,
  onPlaying = () => {},
  now = () => performance.now(),
  schedule = (fn) => requestAnimationFrame(fn),
  cancel = (id) => cancelAnimationFrame(id),
}) {
  let active = null;

  function pause() {
    if (!active) return;
    cancel(active.id);
    active = null;
    onPlaying(false);
  }

  function position(run, time) {
    return run.origin + (Math.max(0, time - run.started) * run.speed) / 1000;
  }

  function play(times, index, speed = 1) {
    if (!Number.isInteger(index) || index < 0 || index >= times.length)
      throw RangeError("播放起点不在时间轴内");
    if (!Number.isFinite(speed) || speed <= 0) throw RangeError("播放速度无效");
    for (let i = 0; i < times.length; i++)
      if (!Number.isFinite(times[i]) || (i && times[i] <= times[i - 1]))
        throw RangeError("播放时刻须为严格递增的秒数");

    const started = now();
    const last = times.length - 1;
    // 同一时间轴播放中切换倍速，保留当前采样区间内已经走过的部分。
    if (active?.times === times && active.index === index) {
      active.origin = position(active, started);
      active.started = started;
      active.speed = speed;
      return;
    }
    pause();
    if (!last) return;
    const first = index === last ? 0 : index;
    const run = { times, index: first, started, origin: times[first], speed };
    active = run;
    function tick(timestamp) {
      if (active !== run) return;
      const t = position(run, timestamp);
      let low = run.index,
        high = last;
      while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        const tolerance =
          Number.EPSILON * Math.max(1, Math.abs(t), Math.abs(times[mid])) * 4;
        if (times[mid] <= t + tolerance) low = mid;
        else high = mid - 1;
      }
      if (low !== run.index) {
        run.index = low;
        move(low);
      }
      if (active !== run) return;
      if (low === last) pause();
      else run.id = schedule(tick);
    }
    run.id = schedule(tick);
    onPlaying(true);
    if (active === run && first !== index) move(first);
  }
  return {
    play,
    pause,
    get playing() {
      return active !== null;
    },
  };
}
