import { pairedStats, csvCell, downloadPair } from "./experiment-diff.js";
import { fmt, sources } from "./visualization-data.js";

// 同一指标下，所有运行使用相同的执行帧交集。权重为帧数，不推算采样时长。
export function summarize(columns, reference) {
  const base = columns[reference];
  if (!base || columns.some((c) => c.length !== base.length))
    throw Error("比较时间轴不一致");
  const weights = base.map((_, i) =>
    Number(columns.every((c) => Number.isFinite(c[i]))),
  );
  return columns.map((values) => {
    const { span, meanB, delta, mae, peak } = pairedStats(
      base,
      values,
      weights,
    );
    return {
      valid: values.filter(Number.isFinite).length,
      common: span,
      mean: meanB,
      delta,
      mae,
      peak,
    };
  });
}

export function summaryCSV({ network, device, reference, runs, times, rows }) {
  const lines = [
    "network,device,reference,run,source,metric,quantity,unit,total_frames,valid_frames,common_frames,frame_mean,mean_delta,mean_abs_delta,peak_signed_delta,peak_execution_s",
  ];
  for (const row of rows) {
    summarize(row.columns, reference).forEach((s, j) => {
      const peak = s.peak?.delta ? s.peak : null;
      lines.push(
        [
          network,
          device,
          runs[reference].id,
          runs[j].id,
          runs[j].source,
          row.key,
          row.name,
          row.unit,
          times.length,
          s.valid,
          s.common,
          s.mean,
          s.delta,
          s.mae,
          s.peak?.delta,
          peak ? times[peak.index] : null,
        ]
          .map(csvCell)
          .join(","),
      );
    });
  }
  return "\uFEFF" + lines.join("\r\n");
}

export function createRunSummary(root, locate) {
  root.className = "run-summary";
  root.innerHTML = `<div class="viz-tools"><strong>全部运行对比</strong><span></span><button type="button">导出全部指标 CSV</button></div>
 <div class="rs-scroll"><table><thead><tr><th>运行</th><th>当前值</th><th>有效帧</th><th>共同帧均值</th><th>相对基准均差</th><th>平均绝对差</th><th>最大绝对差定位</th></tr></thead><tbody></tbody></table></div>
 <p>全时段按共同有效帧等权统计，差值为本行减基准。上图只比较所选两条轨迹，缺测时峰值可能不同。点击表中峰值可切换对照并定位。</p>`;
  const body = root.querySelector("tbody"),
    caption = root.querySelector("span");
  let model,
    row,
    index,
    cells = [];
  root.querySelector("button").onclick = () => {
    if (model) downloadPair(summaryCSV(model), "PowerZoo-run-summary.csv");
  };
  function paint(i) {
    index = i;
    cells.forEach((cell, j) => (cell.textContent = fmt(row.columns[j][i])));
  }
  function select(key) {
    if (!model) return;
    const next = model.rows.find((r) => r.key === key);
    if (!next || row === next) return;
    row = next;
    const stats = summarize(row.columns, model.reference);
    const total = model.times.length;
    caption.textContent = [
      model.network,
      model.device,
      row.name,
      row.unit,
      "共同有效 " + stats[0].common + " / " + total + " 帧",
    ]
      .filter(Boolean)
      .join(" · ");
    body.replaceChildren();
    cells = stats.map((s, j) => {
      const tr = body.insertRow();
      const run = model.runs[j];
      const label =
        j === model.reference ? "基准" : j === model.peer ? "对照" : "";
      if (label) tr.className = j === model.reference ? "rs-base" : "rs-peer";
      tr.insertCell().textContent = [label, run.id, sources[run.source]]
        .filter(Boolean)
        .join(" · ");
      const current = tr.insertCell();
      tr.insertCell().textContent = s.valid + " / " + total;
      for (const v of [s.mean, s.delta, s.mae])
        tr.insertCell().textContent = fmt(v);
      const cell = tr.insertCell();
      if (s.peak?.delta) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent =
          fmt(s.peak.delta) + " · " + model.times[s.peak.index] + " s";
        btn.onclick = () => locate(j, s.peak.index, key);
        cell.append(btn);
      } else cell.textContent = s.peak ? "无差异" : "缺测";
      return current;
    });
    paint(index);
  }
  return {
    paint,
    select,
    load(channels, runs, network, device, reference, peer, i, key) {
      root.hidden = !channels;
      row = null;
      cells = [];
      index = i;
      model = channels
        ? { ...channels, runs, network, device, reference, peer }
        : null;
      select(key);
    },
  };
}
