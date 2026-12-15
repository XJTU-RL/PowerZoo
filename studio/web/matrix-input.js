import { matrixOrder } from "./matrix.js";
import { stations } from "./holds.js";
// 无支援输入只供对照，绝不从执行功率反推闭环频率。
export async function readInput(file, frames) {
  const {
    step_mw: step,
    nominal_hz,
    measurement_s,
    uplink_s,
    gain_mw_per_hz,
    deadband_hz,
  } = frames.meta;
  if (file.name !== "step" + step + ".csv" || file.size > 1024 * 1024)
    throw Error("请选择对应扰动的 step" + step + ".csv");
  const rows = (await file.text()).trim().split(/\r?\n/);
  if (rows.length !== 5001) throw Error("应有 5001 个无支援频率样本");
  const trace = rows.map((line, i) => {
    const parts = line.split(",");
    const [t, hz] = parts.map(Number);
    if (
      parts.length !== 2 ||
      parts.some((s) => !s.trim()) ||
      !Number.isFinite(t) ||
      Math.abs(t - i / 50) > 1e-7 ||
      !Number.isFinite(hz) ||
      hz <= 0
    )
      throw Error("频率时间轴或读数无效，第 " + (i + 1) + " 行");
    return [i / 50, hz];
  });
  // R5.5 固定输入需求上限为 12 MW，与各工况备用容量分开。
  for (const { decision } of frames) {
    if (!decision) continue;
    const i = Math.round((decision.index / 10 - uplink_s) / measurement_s);
    const deviation = nominal_hz - trace[i][1];
    const expected =
      Math.sign(deviation) *
      Math.min(
        12,
        gain_mw_per_hz * Math.max(0, Math.abs(deviation) - deadband_hz),
      );
    if (Math.abs(decision.request - expected) > 1e-6)
      throw Error("频率与系统请求不匹配");
  }
  return trace;
}

export function policyName(policy) {
  const labels = {
    capacity: "按能力分配",
    fixed: "固定分配",
    no_q: "禁用无功校正",
    old_ports: "旧接入点对照",
  };
  if (Object.hasOwn(labels, policy)) return labels[policy];
  if (/^credit-\d+$/.test(policy)) return "信用策略 · 站级出价";
  if (/^ppo-\d+$/.test(policy)) return "PPO · 站级出价";
  return "控制来源未识别";
}

export function dispatchText(frame, time) {
  const d = frame.decision;
  const value = (x) => (Number.isFinite(x) ? x.toFixed(3) : "缺测");
  const active =
    "执行所依据的派单 " +
    (frame.issued == null ? "无" : frame.issued.toFixed(1) + " s") +
    " · 系统请求 " +
    (frame.systemRequest == null
      ? "缺测"
      : value(frame.systemRequest / 1000) + " MW");
  if (time >= frame.end) return "回放终点 · 无新执行段，保留上一段读数";
  if (!d) return active + " ｜ 本段无新派单";
  const orders = stations.map((name) => {
    const j = matrixOrder.indexOf(name);
    return name + " " + value(d.offers[j]) + " / " + value(d.orders[j]);
  });
  return (
    active +
    " ｜ " +
    (d.index / 10).toFixed(1) +
    " s 新派单 · 请求 " +
    value(d.request) +
    " MW · 上报 / 分配（MW） " +
    orders.join("　")
  );
}
