// 旧逐秒轨迹只有 t。v1 的 device:null 明确表示尚未执行，不借用下一拍。
export function feederTime(frame) {
  return frame.device === undefined ? frame.t : frame.device;
}

const record = (v) => v && typeof v === "object" && !Array.isArray(v);
function check(ok, message) {
  if (!ok) throw Error(message);
}

function checkReading(device, reading, path) {
  check(
    ["Line", "Transformer", "Load"].includes(device?.kind),
    path + " 元件不在支持的接线目录中",
  );
  check(
    record(reading) && typeof reading.closed === "boolean",
    path + " 缺少有效通断状态",
  );
  const { powers, loading_pu: load } = reading;
  check(
    load == null || (Number.isFinite(load) && load >= 0),
    path + " 负载率无效",
  );
  // 与 Studio 单网一致，按目录端口顺序记录流入元件的 kW、kvar。
  check(
    Array.isArray(powers) &&
      powers.length === device.parents.length &&
      powers.every(
        (pair) =>
          Array.isArray(pair) &&
          pair.length === 2 &&
          pair.every((v) => v === null || Number.isFinite(v)),
      ),
    path + " 端口数或功率无效",
  );
}

export function parseFeederReadings(doc, frames, catalogs) {
  check(doc?.schema === "powerzoo.feeder.readings.v1", "配网量测版本无效");
  check(
    ["simulation", "measurement", "synthetic"].includes(doc.source),
    "配网量测来源无效",
  );
  if (Object.hasOwn(doc, "trace_sha256"))
    check(
      typeof doc.trace_sha256 === "string" &&
        /^[a-f0-9]{64}$/i.test(doc.trace_sha256),
      "轨迹指纹格式无效",
    );
  check(Array.isArray(doc.rows) && doc.rows.length, "配网量测为空");
  const times = new Map();
  // 仅消除小数秒的浮点舍入误差，索引仍返回轨迹原始时间。
  for (const frame of frames) {
    const t = feederTime(frame);
    if (!Number.isFinite(t)) continue;
    const key = t.toFixed(9);
    check(!times.has(key), "轨迹执行时刻重复");
    times.set(key, t);
  }
  const result = new Map();
  for (const [i, row] of doc.rows.entries()) {
    const path = "配网量测第 " + (i + 1) + " 行";
    const { station, t_s, readings } = row ?? {};
    check(
      typeof station === "string" && Object.hasOwn(catalogs, station),
      path + " 未知配网",
    );
    check(
      Number.isFinite(t_s) && t_s >= 0 && times.has(t_s.toFixed(9)),
      path + " 执行时刻与轨迹不符",
    );
    const t = times.get(t_s.toFixed(9));
    const sites = result.get(t) ?? {};
    check(!Object.hasOwn(sites, station), path + " 同一时刻配网重复");
    check(record(readings) && Object.keys(readings).length, path + " 量测为空");
    for (const [id, reading] of Object.entries(readings))
      checkReading(catalogs[station][id], reading, path + " " + id);
    sites[station] = readings;
    result.set(t, sites);
  }
  return result;
}
