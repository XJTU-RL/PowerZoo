import { feederProfile } from "./feeder-protocol.js";
import { readInput59 } from "./matrix59.js";
import { matrixOrder } from "./matrix.js";
import { stations } from "./holds.js";
// 无支援输入只供对照，绝不从执行功率反推闭环频率。
export async function readInput(file, frames) {
  if (feederProfile(frames.meta).windowed) return readInput59(file, frames);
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

export function policyName(policy, source, meta) {
  if (feederProfile(meta).windowed) return meta.policyLabel ?? meta.arm;
  if (feederProfile(meta).agentPreference)
    return (
      {
        original: "原比例",
        contract: "合同分配",
        reported: "按上报分配",
        ppo: "连续 PPO",
        cross: "跨层信用 PPO",
      }[meta.controller.upper] ?? "上层分配"
    );
  if (feederProfile({ source }).transfer) {
    const name = policy.split("-")[0];
    return (
      {
        original: "原比例",
        legacy: "旧报量规则",
        fixed: "固定上层 + 学习站内",
        reported: "守恒报量权重",
        greedy: "按上报短视选择",
        ppo: "普通 PPO",
        credit: "跨层信用校正 PPO",
        response: "转移净收益校正",
      }[name] ?? "控制来源未识别"
    );
  }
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
    " s 新派单" +
    ("action" in d
      ? d.action === null
        ? " · 规则"
        : " · 动作 " + d.action
      : "") +
    " · 请求 " +
    value(d.request) +
    " MW · 上报 / 分配（MW） " +
    orders.join("　")
  );
}

export const modeName = (mode) =>
  ["原比例", "光伏优先", "储能优先"][mode] ?? "缺测";

export function transferLabel(frame) {
  const move = frame.transfer;
  if (!move) return "尚无生效派单";
  if (move.action === null) {
    const delta = frame.sites.reduce((sum, s) => sum + s.shiftMW, 0);
    return Math.abs(delta) < 1e-9
      ? "规则分配 · 总量守恒"
      : "规则分配 · 总差额 " + delta.toFixed(4) + " MW";
  }
  if (move.action === 0) return "保留合同分配";
  const amount = frame.sites[stations.indexOf(move.to)].shiftMW;
  if (Math.abs(amount) < 1e-9) return "动作 " + move.action + " · 无实际转移";
  return (
    move.from +
    " → " +
    move.to +
    " · " +
    (move.fraction === 1 ? "全部" : "一半") +
    " · " +
    amount.toFixed(4) +
    " MW"
  );
}

const mw = (v) => (Number.isFinite(v) ? Number(v.toFixed(4)).toFixed(4) : "—");

export function deviceTeam(site) {
  if (site.devices.some((d) => d.agent_id === undefined)) return "控制者缺测";
  const agents = site.devices.filter((d) => d.agent_id != null);
  if (agents.some((d) => typeof d.active !== "boolean")) return "偏好状态缺测";
  return agents.length
    ? "偏好可选 " + agents.filter((d) => d.active).length + "/" + agents.length
    : "规则执行";
}

export function continuousLabel(frame) {
  if (frame.issued == null) return "尚无生效派单";
  const moved = frame.sites.reduce((sum, s) => sum + Math.max(0, s.shiftMW), 0);
  return moved < 1e-9 ? "保留合同分配" : "订单改派 " + moved.toFixed(4) + " MW";
}

export function transferPanel(root, frames, seek) {
  const { agentPreference, transfer } = feederProfile(frames.meta);
  root.hidden = !(agentPreference || transfer);
  root.replaceChildren();
  if (root.hidden) return null;
  const title = document.createElement("div");
  title.className = "tools";
  const heading = document.createElement("strong");
  const jump = document.createElement("button");
  const caption = document.createElement("small");
  caption.textContent = agentPreference
    ? "订单差额 = 分配 − 合同基准 · 读回为设备端口合计 · 单位 MW"
    : "订单差额 = 分配 − 合同基准 · 半量和全量均以可转量为准 · 单位 MW";
  title.append(heading, jump, caption);
  const cards = document.createElement("div");
  cards.className = "shift-cards";
  root.append(title, cards);
  let max = 0,
    peak = -1;
  frames.forEach((f, k) => {
    for (const site of f.sites) {
      const value = Math.abs(site.shiftMW);
      if (value > max + 1e-9) {
        max = value;
        peak = k;
      }
    }
  });
  jump.textContent =
    peak < 0
      ? "无订单偏移"
      : "定位最大差额 · " + frames[peak].t.toFixed(1) + " s";
  jump.disabled = peak < 0;
  jump.onclick = () => seek(peak);
  const renderers = stations.map((name, i) => {
    const card = document.createElement("div");
    card.innerHTML =
      '<div class="shift-title"><b>' +
      name +
      '</b><strong></strong><em></em></div><div class="shift-bar"><i></i></div><div class="shift-values"></div>';
    cards.append(card);
    const bar = card.querySelector("i"),
      label = card.querySelector("strong"),
      mode = card.querySelector("em"),
      values = card.querySelector(".shift-values");
    return (site, selected) => {
      card.classList.toggle("focus", selected === String(i));
      const v = site.shiftMW;
      const size =
        max && v != null ? Math.min(50, (50 * Math.abs(v)) / max) : 0;
      bar.style.width = size + "%";
      bar.style.left = (v < 0 ? 50 - size : 50) + "%";
      label.style.color = bar.style.backgroundColor =
        v < -1e-9 ? "#ac5317" : "#067568";
      label.textContent =
        v == null ? "未派单" : (v >= 0.00005 ? "+" : "") + mw(v);
      mode.textContent = agentPreference
        ? deviceTeam(site)
        : modeName(site.raw.mode);
      if (agentPreference) {
        const total = (kind) => {
          const rows = site.devices.filter((d) => d.kind === kind);
          return rows.length && rows.every((d) => Number.isFinite(d.target_mw))
            ? rows.reduce((n, d) => n + d.target_mw, 0)
            : null;
        };
        const asMW = (v) => (Number.isFinite(v) ? v / 1000 : null);
        values.textContent =
          "合同 " +
          mw(site.baseMW) +
          " → 分配 " +
          mw(site.request / 1000) +
          " · 实交 " +
          mw(site.delivered / 1000) +
          "\n储能指令 " +
          mw(total("battery")) +
          " · 读回 " +
          mw(asMW(site.battery)) +
          "\n光伏增量指令 " +
          mw(total("pv")) +
          " · 读回增量 " +
          mw(asMW(site.pvDelta));
        return;
      }
      values.textContent =
        "合同 " +
        mw(site.baseMW) +
        " → 分配 " +
        mw(site.request / 1000) +
        " · 实交 " +
        mw(site.delivered / 1000) +
        "\n储能目标 " +
        mw(site.raw.battery_target_mw) +
        " · 实发 " +
        mw(site.raw.battery_mw) +
        "\n光伏增量目标 " +
        mw(site.raw.pv_target_mw) +
        " · 实际增量 " +
        mw(site.raw.pv_delta_mw);
    };
  });
  return (frame, selected) => {
    heading.textContent =
      "执行中 · " +
      (agentPreference ? continuousLabel(frame) : transferLabel(frame));
    renderers.forEach((render, i) => render(frame.sites[i], selected));
  };
}
