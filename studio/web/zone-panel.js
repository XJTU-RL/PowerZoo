import { stations } from "./holds.js";
import { parseWeather, weatherAt } from "./zone-weather.js";

const $ = (id) => document.getElementById(id);
const metrics = {
  pv_kw: ["光伏", "kW"],
  wind_kw: ["风电", "kW"],
  cloud_pct: ["云量", "%"],
  poa_wm2: ["阵列面辐照", "W/m²"],
  wind_mps: ["风速", "m/s"],
  wind_deg: ["风向来向", "°"],
  gust_mps: ["阵风", "m/s"],
  temp_c: ["气温", "°C"],
};
const fmt = (x, unit) =>
  Number.isFinite(x) ? x.toFixed(2) + " " + unit : "缺测";

function chart(svg, rows, key, end) {
  let lo = Infinity,
    hi = -Infinity;
  for (const row of rows)
    for (const v of [row[key], row.forecast?.[key]])
      if (Number.isFinite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
  if (key === "wind_deg" && Number.isFinite(lo)) {
    lo = 0;
    hi = 360;
  }
  svg.nextElementSibling.textContent = Number.isFinite(lo)
    ? "0–" +
      end +
      " s · 范围 " +
      lo.toFixed(1) +
      "–" +
      hi.toFixed(1) +
      " " +
      metrics[key][1]
    : "无可用量测";
  if (!Number.isFinite(lo)) {
    svg.replaceChildren();
    return () => {};
  }
  const x = (t) => 5 + (350 * t) / (end || 1);
  const y = (v) => (hi === lo ? 40 : 74 - (68 * (v - lo)) / (hi - lo));
  const path = (forecast) => {
    let d = "",
      last;
    for (const row of rows) {
      const v = forecast ? row.forecast?.[key] : row[key];
      if (Number.isFinite(v)) {
        // 风向跨北时断开，避免绘制经过相反方向的假斜线。
        const join =
          Number.isFinite(last) &&
          (key !== "wind_deg" || Math.abs(v - last) <= 180);
        const point = x(row.t_s).toFixed(2) + " " + y(v).toFixed(2);
        d += (join ? "L" : "M") + point + (join ? "" : "h0.01");
      }
      last = v;
    }
    return d;
  };
  svg.innerHTML = `<g fill="none" stroke-width="2" stroke-linecap="round"><path stroke="#ba6716" stroke-dasharray="4 5" d="${path(true)}"/><path stroke="#087970" d="${path(false)}"/><line y1="1" y2="80" stroke="#416784" stroke-width="1.2"/></g><circle r="4" fill="#087970" stroke="white"/>`;
  const line = svg.querySelector("line"),
    dot = svg.querySelector("circle");
  return (t, v) => {
    line.style.display = t > end ? "none" : "";
    line.setAttribute("x1", x(t));
    line.setAttribute("x2", x(t));
    dot.style.display = Number.isFinite(v) ? "" : "none";
    if (Number.isFinite(v)) {
      dot.setAttribute("cx", x(t));
      dot.setAttribute("cy", y(v));
    }
  };
}

export async function exampleWeather() {
  const response = await fetch("/zone-weather.json");
  if (!response.ok) throw Error("内置天气文件不可用");
  return new File([await response.blob()], "zone-weather.json", {
    type: "application/json",
  });
}
export async function readWeatherFile(file, example = false) {
  if (file.size > 16 * 1024 * 1024) throw Error("天气文件超过 16 MiB");
  const data = parseWeather(JSON.parse(await file.text()));
  if (example && data.source !== "synthetic")
    throw Error("内置天气须为合成情景");
  const end = Math.max(
    ...Object.values(data.stations).map((s) => s.samples.at(-1).t_s),
  );
  return { file, data, example, end };
}
// 首帧可能在非零秒。去除时刻相减的舍入误差，保留样本边界。
export function weatherElapsed(t, origin) {
  return Number((t - origin).toFixed(9));
}
export function validatePreview(source, time) {
  if (
    time !== null &&
    !(source && Number.isFinite(time) && time >= 0 && time <= source.end)
  )
    throw Error("独立天气预览时刻越界");
}

export function zonePanel(update) {
  let data,
    source,
    manual = null,
    now = 0,
    end = 0,
    renderers = [],
    revision = 0;
  const metric = $("zoneMetric");
  for (const [key, [name]] of Object.entries(metrics))
    metric.add(new Option(name, key));
  function preview(t) {
    manual = t;
    update();
  }
  function cards() {
    const root = $("zoneCards");
    root.replaceChildren();
    const key = metric.value,
      [title, unit] = metrics[key];
    renderers = stations.map((name, i) => {
      const station = data.stations[name];
      const card = document.createElement("div");
      card.className = "site-card";
      card.innerHTML = `<div class="site-head"><strong>${name} · ${title}</strong><b></b></div><svg viewBox="0 0 360 80" preserveAspectRatio="none" aria-label="${name} ${title}"></svg><small></small><div class="zone-forecast"></div><p></p><div class="zone-power"></div>`;
      root.append(card);
      const svg = card.querySelector("svg");
      const cursor = chart(svg, station?.samples ?? [], key, end);
      svg.onclick = (e) => {
        const rect = svg.getBoundingClientRect();
        preview(
          Math.max(
            0,
            Math.min(
              1,
              (((e.clientX - rect.left) * 360) / rect.width - 5) / 350,
            ),
          ) * end,
        );
      };
      const main = card.querySelector("b"),
        forecast = card.querySelector(".zone-forecast"),
        notes = card.querySelector("p"),
        power = card.querySelector(".zone-power");
      return (row, selected) => {
        card.classList.toggle("zone-active", selected === String(i));
        const value = row?.[key],
          pred = row?.forecast?.[key];
        cursor(now, value);
        main.textContent = fmt(value, unit);
        let diff =
          Number.isFinite(value) && Number.isFinite(pred) ? value - pred : null;
        if (key === "wind_deg" && diff != null)
          diff = ((diff + 540) % 360) - 180;
        forecast.textContent =
          "预测 " + fmt(pred, unit) + " · 偏差 " + fmt(diff, unit);
        notes.textContent = row
          ? "云量 " +
            fmt(row.cloud_pct, "%") +
            " · 辐照 " +
            fmt(row.poa_wm2, "W/m²") +
            " · 气温 " +
            fmt(row.temp_c, "°C") +
            "\n风速 " +
            fmt(row.wind_mps, "m/s") +
            " · 来向 " +
            fmt(row.wind_deg, "°") +
            " · 阵风 " +
            fmt(row.gust_mps, "m/s")
          : station
            ? "超出气象时段"
            : "未提供本站数据";
        power.textContent = row
          ? "光伏 " + fmt(row.pv_kw, "kW") + " · 风电 " + fmt(row.wind_kw, "kW")
          : "";
      };
    });
  }
  function install(next, previewTime = null) {
    source = next;
    data = source?.data;
    manual = previewTime;
    $("zoneError").textContent = "";
    $("zoneBody").hidden = $("zoneOff").disabled = !data;
    $("zoneSource").textContent =
      "未加载天气。可导入同一时段的分区文件，或选择合成样本。";
    if (!data) {
      renderers = [];
      $("zoneCards").replaceChildren();
      return;
    }
    end = source.end;
    $("zoneRange").max = end;
    $("zoneSource").textContent =
      (data.source === "observed"
        ? "文件声明实测 · 未核验"
        : "合成情景" + (data.seed == null ? "" : " · 种子 " + data.seed)) +
      " · " +
      data.start +
      " · 0–" +
      end +
      " s · 气象零点对齐回放首帧，仅作对照，不改变调频求解。";
    cards();
  }
  async function load(file) {
    const token = ++revision;
    try {
      const next = await readWeatherFile(
        file ?? (await exampleWeather()),
        !file,
      );
      if (token !== revision) return;
      install(next);
      update();
    } catch (err) {
      if (token === revision)
        $("zoneError").textContent = "天气加载失败，保留原设置。" + err.message;
    }
  }
  $("weatherJump").onclick = () => $("zones").scrollIntoView();
  $("zoneExample").onclick = () => load();
  $("zoneOff").onclick = () => {
    revision++;
    install(null);
    update();
  };
  $("zoneImport").onclick = () => $("zoneFile").click();
  $("zoneFile").onchange = (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (file) load(file);
  };
  metric.onchange = () => {
    cards();
    update();
  };
  $("zoneSync").onclick = () => preview(null);
  $("zoneRange").oninput = (e) => preview(+e.target.value);
  return {
    snapshot: () => ({
      file: source?.file,
      example: source?.example,
      manual,
      metric: metric.value,
    }),
    revision: () => revision,
    reset(demo, next = null, time = null) {
      revision++;
      install(next, time);
      if (demo) load();
    },
    sampleAt: (name, t) => weatherAt(data, name, manual ?? t),
    time: () => now,
    render(t, selected) {
      if (!data) {
        $("weatherJump").textContent = "分区天气 ↓";
        return null;
      }
      now = manual ?? t;
      $("zoneStamp").textContent =
        (manual == null ? "同步 " : "独立预览 ") + now.toFixed(2) + " s";
      $("weatherJump").textContent =
        (data.source === "synthetic" ? "合成天气" : "外部天气") +
        (manual == null ? " ↓" : " · 独立预览 ↓");
      $("zoneRange").value = now;
      $("zoneSync").disabled = manual == null;
      return stations.map((name, i) => {
        const row = weatherAt(data, name, now);
        renderers[i](row, selected);
        return row;
      });
    },
  };
}
