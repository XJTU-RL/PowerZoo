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

const v1 = "powerzoo.lfc.display.v1";
export const controllers = new Map([
  ["none", "无支援"],
  ["fixed", "固定比例"],
  ["droop", "本地下垂"],
  ["adaptive", "按能力重新分配"],
]);
const near = (a, b) => Math.abs(a - b) < 1e-7;
function metadata(row) {
  if (!Object.hasOwn(row, "schema")) return null;
  check(row.schema === v1, "不兼容的轨迹版本");
  check(
    row.nominal_hz === 50 &&
      row.duration_s === 100 &&
      row.measurement_s === 0.02 &&
      row.hold_s === 0.1 &&
      row.dispatch_s === 0.2,
    "版本与时钟不一致",
  );
  check(
    row.units?.time === "s" &&
      row.units?.frequency === "Hz" &&
      row.units?.request === "kW" &&
      row.units?.delivered === "kW" &&
      row.units?.soc === "fraction",
    "版本与单位不一致",
  );
  check(
    stations.every((s, i) => row.ports?.[s] === [8, 6, 5][i]) &&
      Object.keys(row.ports).length === stations.length,
    "站点与接入母线不匹配",
  );
  check(
    controllers.has(row.arm) && ["bus8", "coi"].includes(row.frequency_source),
    "控制方法或测频来源无效",
  );
  check(
    Number.isFinite(row.step_mw) &&
      row.event?.bus === 6 &&
      number(row.event.start_s) >= 0 &&
      number(row.event.stop_s) > row.event.start_s &&
      row.event.stop_s <= row.duration_s,
    "扰动记录无效",
  );
  for (const key of [
    "contract_mw",
    "gain_mw_per_hz",
    "deadband_hz",
    "uplink_s",
    "downlink_s",
  ]) {
    if (Object.hasOwn(row, key))
      check(number(row[key]) >= 0, "容量、下垂参数或延时无效");
  }
  if (Object.hasOwn(row, "feeder_copies")) {
    check(
      stations.every(
        (name) =>
          Number.isSafeInteger(row.feeder_copies?.[name]) &&
          row.feeder_copies[name] > 0,
      ) && Object.keys(row.feeder_copies).length === 3,
      "代表馈线份数无效",
    );
  }
  if (Object.hasOwn(row, "fixed_input_gate"))
    check(typeof row.fixed_input_gate === "boolean", "固定输入核验标记无效");
  if (Object.hasOwn(row, "electrical_step_s"))
    check(number(row.electrical_step_s) > 0, "电气步长无效");
  return row;
}

function samples(rows, meta) {
  check(
    Array.isArray(rows) &&
      rows.length === 1 + Math.round(meta.duration_s / meta.measurement_s),
    "测频采样点数不符",
  );
  rows.forEach((row, i) =>
    check(
      Array.isArray(row) &&
        row.length === 2 &&
        near(number(row[0]), i * meta.measurement_s) &&
        number(row[1]) > 0,
      "测频序列不连续或缺测",
    ),
  );
  return rows;
}

// Each power hold is left-closed and right-open. The final frequency sample
// can still be inspected alongside the preceding hold.
export function holdIndex(frames, t) {
  let lo = 0,
    hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid].t <= t + 1e-8) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

// kW 为正表示向外放电。忽略求解器在零附近的浮点残差。
export function storageState(kw) {
  if (!Number.isFinite(kw)) return "缺测";
  if (Math.abs(kw) < 1e-6) return "待机";
  return kw > 0 ? "放电" : "充电";
}

export function gap({ request, delivered }) {
  return Math.max(0, Math.abs(request) - Math.sign(request) * delivered);
}

function frame(row, meta) {
  const t = number(row.write_s);
  const period = meta?.hold_s ?? 1;
  check(Math.abs(number(row.end_s) - t - period) < 1e-6, "执行段长度不符");
  if (meta) {
    for (const key of ["issued_s", "device_s"])
      check(
        row[key] === null || (number(row[key]) >= 0 && row[key] <= t + 1e-7),
        "控制时钟异常",
      );
    // The exporter records the preceding device step at the grid write.
    check(
      row.device_s === null || near(row.device_s + period, t),
      "设备执行时刻与并网写入时间错位",
    );
    check(
      row.issued_s === null ||
        (row.device_s !== null && row.issued_s <= row.device_s + 1e-7),
      "执行早于派单",
    );
  }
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
  check(
    (meta ? near(sampleTime, t) : sampleTime <= t) && hz > 0,
    "测频时间或频率无效",
  );
  if (meta)
    for (const id of stations) {
      const actual = row.actual?.[id];
      check(
        actual == null ||
          (typeof actual === "object" && !Array.isArray(actual)),
        "站级遥测格式错误",
      );
      for (const key of ["battery_kw", "pv_kw", "pv_delta_kw", "soc_after"])
        if (actual?.[key] != null) number(actual[key]);
      if (actual?.soc_after != null)
        check(
          actual.soc_after >= 0 && actual.soc_after <= 1,
          "SOC 必须为 0 至 1 的比例",
        );
    }
  const sites = stations.map((id) => ({
    request: number(row.request?.[id]),
    delivered: number(row.delivered?.[id]),
    battery: power(row.actual?.[id]?.battery_kw),
    pv: power(row.actual?.[id]?.pv_kw),
    ...(meta && {
      pvDelta: power(row.actual?.[id]?.pv_delta_kw),
      soc: power(row.actual?.[id]?.soc_after),
    }),
  }));
  return {
    t,
    sampleTime,
    hz,
    sites,
    actual: row.actual,
    ...(meta && {
      aggregate: true,
      issued: row.issued_s,
      device: row.device_s,
      end: row.end_s,
    }),
  };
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
  let lastSlot, meta, trace, eventBus;
  const assignments = [];
  for (const [i, line] of text.trim().split("\n").entries()) {
    const row = JSON.parse(line);
    check(!finished && typeof row?.phase === "string", "原生轨迹记录异常");
    check(
      (i === 0) === (row.phase === "manifest"),
      "需要单条带 manifest 的完整轨迹",
    );
    if (i === 0) {
      meta = metadata(row);
      if (!meta)
        eventBus = [8, 6, 5][
          stations.indexOf(row.identity?.case?.disturbance_site)
        ];
      continue;
    }
    if (meta && row.phase === "frequency_trace") {
      check(!trace && !frames.length, "重复或错位的测频序列");
      trace = samples(row.samples, meta);
      continue;
    }
    if (row.phase === "complete") {
      if (meta)
        check(
          trace &&
            row.holds === frames.length &&
            row.frequency_samples === trace.length &&
            frames.length === Math.round(meta.duration_s / meta.hold_s),
          "轨迹缺测或完成计数不符",
        );
      finished = true;
      continue;
    }
    if (meta)
      check(trace && row.phase === "hold", "测频序列缺失或记录类型错误");
    if (
      !meta &&
      row.phase === "dispatch" &&
      Number.isFinite(row.effective) &&
      Number.isFinite(row.demand_kw)
    )
      assignments.push(row);
    if (row.phase !== "hold") continue;
    check(frames.length < 3600, "单次回放最多支持 3600 帧");
    const current = frame(row, meta);
    if (!meta && eventBus && Number.isFinite(row.event_kw))
      current.gridEvent = { bus: eventBus, kw: row.event_kw };
    check(Number.isSafeInteger(row.slot), "缺少执行段编号");
    if (meta) {
      check(
        row.slot === frames.length && near(current.t, row.slot * meta.hold_s),
        "执行段序号或时间异常",
      );
    } else if (frames.length) {
      check(
        row.slot === lastSlot + 1 &&
          Math.abs(current.t - frames.at(-1).t - 1) < 1e-6,
        "执行段必须按 1 秒连续排列",
      );
      check(
        Math.abs(current.sampleTime - frames.at(-1).sampleTime - 1) < 1e-6,
        "测频时间必须按 1 秒连续排列",
      );
    }
    lastSlot = row.slot;
    frames.push(current);
  }
  check(finished && frames.length, "轨迹未结束或缺少执行段");
  if (!meta && assignments.length) {
    assignments.sort((a, b) => a.effective - b.effective);
    let i = -1;
    for (const f of frames) {
      while (i + 1 < assignments.length && assignments[i + 1].effective <= f.t)
        i++;
      const d = assignments[i];
      if (!d || (Number.isFinite(d.expiry) && d.expiry <= f.t)) continue;
      if (
        stations.every(
          (name, j) =>
            Number.isFinite(d.data?.[name]) &&
            near(f.sites[j].request, d.data[name]),
        )
      ) {
        f.systemRequest = d.demand_kw;
        f.issued = d.sampled;
      }
    }
  }
  if (meta) {
    for (const f of frames)
      check(
        near(f.hz, trace[Math.round(f.t / meta.measurement_s)][1]),
        "测频快照与全量序列不一致",
      );
    frames.meta = meta;
    frames.trace = trace;
  }
  return frames;
}

export function flowReading(frame, i) {
  const pair = frame.actual?.[stations[i]]?.pcc;
  if ((!frame.aggregate || frame.sites[i].devices) && !frame.synthetic) {
    return {
      kind: "pcc",
      kw: Array.isArray(pair) && Number.isFinite(pair[0]) ? pair[0] : null,
    };
  }
  // 以主网到配网为正方向。减少进口只表示增量朝主网方向。
  return { kind: "delta", kw: -frame.sites[i].delivered };
}

// 纯合成演示，无潮流求解。光伏实发包含基态功率。
export function demo() {
  const charge = [0.79, 0.58, 0.34];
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
      // 仅供演示，等效 0.1 kWh，1 秒步长。
      charge[j] -= battery / 360;
      return {
        request,
        soc: charge[j],
        delivered: (battery + boost) * 0.98,
        battery,
        pv: 2 + boost,
      };
    });
    return {
      t,
      sampleTime: t,
      synthetic: true,
      demoVoltage(network, bus) {
        const offset = Array.from(network + bus).reduce(
          (n, ch) => n + ch.charCodeAt(0),
          0,
        );
        return 1 + 0.045 * Math.sin(offset * 0.71 + i * 0.24);
      },
      hz: 60 - 0.09 * Math.exp(-(((i - 7) / 4) ** 2)),
      sites,
    };
  });
}

// 站级实发差分，不能用于推断设备限值或未记录的能力上报。
export function batteryRamp(previous, current, i) {
  const a = previous?.sites[i].battery,
    b = current.sites[i].battery;
  if (
    ![a, b, previous?.device, current.device].every(Number.isFinite) ||
    current.device <= previous.device
  )
    return null;
  return (b - a) / (current.device - previous.device);
}
