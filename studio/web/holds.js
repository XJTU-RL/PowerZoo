// 只读展示执行段，文件结构检查不能替代原生轨迹的物理复核。
export const stations = ["IEEE34", "IEEE13", "IEEE37"];
const limit = 64 * 1024 * 1024;

function check(ok, message) {
  if (!ok) throw new Error(message);
}

function number(value) {
  check(Number.isFinite(value), "轨迹缺少有效数值");
  return value;
}

function power(value) {
  if (value == null) return null;
  if (!Array.isArray(value)) return number(value);
  if (!value.length || value.includes(null)) return null;
  return number(value.map(number).reduce((a, b) => a + b));
}

function frame(row) {
  const t = number(row.write_s);
  check(Math.abs(number(row.end_s) - t - 1) < 1e-6, "执行段必须为 1 秒");
  for (const key of [
    "request",
    "delivered",
    "actual",
    "pcc",
    "reports",
    "target",
    "actions",
  ]) {
    const values = row[key];
    if (values != null) {
      check(
        Object.keys(values).every((id) => stations.includes(id)),
        "存在不支持的站点",
      );
    }
  }
  check(
    Array.isArray(row.frequency) && row.frequency.length === 2,
    "缺少测频记录",
  );
  const [sampleTime, hz] = row.frequency.map(number);
  check(sampleTime <= t && hz > 0, "测频时间或频率无效");
  const sites = stations.map((id) => ({
    request: number(row.request?.[id]),
    delivered: number(row.delivered?.[id]),
    battery: power(row.actual?.[id]?.battery_kw),
    pv: power(row.actual?.[id]?.pv_kw),
  }));
  return { t, sampleTime, hz, sites, actual: row.actual };
}

export async function readHolds(file) {
  check(/\.jsonl(\.gz)?$/i.test(file.name), "请选择 JSONL 或 JSONL.GZ 轨迹");
  check(file.size <= limit, "文件超过 64 MiB");
  let stream = file.stream();
  if (/\.gz$/i.test(file.name))
    stream = stream.pipeThrough(new DecompressionStream("gzip"));
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let bytes = 0;
  let text = "";
  for await (const chunk of stream) {
    bytes += chunk.length;
    check(bytes <= limit, "解压后超过 64 MiB");
    text += decoder.decode(chunk, { stream: true });
  }
  text += decoder.decode();
  const frames = [];
  let finished = false;
  let lastSlot;
  for (const [i, line] of text.trim().split("\n").entries()) {
    const row = JSON.parse(line);
    check(!finished && typeof row?.phase === "string", "原生轨迹记录异常");
    check(
      (i === 0) === (row.phase === "manifest"),
      "需要单条带 manifest 的完整轨迹",
    );
    finished = row.phase === "complete";
    if (row.phase !== "hold") continue;
    check(frames.length < 3600, "单次回放最多支持 3600 帧");
    const current = frame(row);
    check(Number.isSafeInteger(row.slot), "缺少执行段编号");
    if (frames.length) {
      check(
        row.slot === lastSlot + 1 &&
          Math.abs(current.t - frames.at(-1).t - 1) < 1e-6,
        "执行段必须按 1 秒连续排列",
      );
    }
    if (frames.length) {
      check(
        Math.abs(current.sampleTime - frames.at(-1).sampleTime - 1) < 1e-6,
        "测频时间必须按 1 秒连续排列",
      );
    }
    lastSlot = row.slot;
    frames.push(current);
  }
  check(finished && frames.length, "轨迹未结束或缺少执行段");
  return frames;
}

// 纯合成演示，无潮流求解。光伏实发包含基态功率。
export function demo() {
  return Array.from({ length: 24 }, (_, i) => {
    const t = 20 + i;
    const demand = [0, 0, 4, 8, 10, 10, 8, 6, 4, 2, 0, 0][Math.floor(i / 2)];
    const sites = stations.map((_, j) => {
      const request = Math.min(
        [6, 2, 2][j],
        Math.max(0, demand - [0, 6, 8][j]),
      );
      const battery = request >= 4 ? 4 : 0;
      const boost = request > battery ? 2 : 0;
      return {
        request,
        delivered: (battery + boost) * 0.98,
        battery,
        pv: 2 + boost,
      };
    });
    return {
      t,
      sampleTime: t,
      hz: 60 - 0.09 * Math.exp(-(((i - 7) / 4) ** 2)),
      sites,
    };
  });
}
