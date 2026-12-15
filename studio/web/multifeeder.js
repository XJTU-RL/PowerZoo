import { feederPanel } from "./feeder-panel.js";
import { draw } from "./archipelago.js";
import { demo, readHolds, stations } from "./holds.js";

const $ = (id) => document.getElementById(id);
const panel = feederPanel();
let inside = false;
const canvas = document.querySelector("canvas");
const names = ["主网", ...stations];
const keys = ["grid", "0", "1", "2"];
let selected = "grid",
  frames,
  index,
  timer,
  source;
const fmt = (v, d = 2) =>
  Number.isFinite(v) ? Number(v.toFixed(d)).toFixed(d) : "缺测";
const gap = (s) => Math.max(0, s.request - s.delivered);
const sum = (rows, key) => rows.reduce((acc, s) => acc + s[key], 0);
const series = (key) =>
  frames.map((f) =>
    selected === "grid" ? sum(f.sites, key) : f.sites[selected][key],
  );

function plot(el, lines, digits) {
  const w = el.clientWidth,
    h = el.clientHeight,
    left = digits > 2 ? 68 : 40,
    right = w - 12;
  const values = lines.flatMap((l) => l.values);
  let lo = Math.min(...values),
    hi = Math.max(...values);
  if (lo === hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  const x = (i) => left + ((right - left) * i) / Math.max(1, frames.length - 1);
  const y = (v) => 10 + ((h - 34) * (hi - v)) / (hi - lo);
  let svg = [lo, (hi + lo) / 2, hi]
    .map(
      (v) =>
        `<path d="M${left} ${y(v)}H${right}" stroke="#dce6ed"/><text x="0" y="${y(v) + 4}">${fmt(v, digits)}</text>`,
    )
    .join("");
  for (const { values, color } of lines) {
    svg += `<polyline points="${values.map((v, i) => x(i) + "," + y(v)).join(" ")}" fill="none" stroke="${color}" stroke-width="2.4" stroke-linejoin="round"/><circle cx="${x(index)}" cy="${y(values[index])}" r="4" fill="${color}" stroke="white"/>`;
  }
  svg += `<path d="M${x(index)} 3V${h - 20}" stroke="#426579" stroke-dasharray="3 3"/>`;
  for (const i of new Set([
    0,
    Math.floor(frames.length / 2),
    frames.length - 1,
  ])) {
    svg += `<text text-anchor="${i === frames.length - 1 ? "end" : "middle"}" x="${x(i)}" y="${h - 3}">${fmt(el.id === "hz" ? frames[i].sampleTime : frames[i].t, 2)} s</text>`;
  }
  el.innerHTML = `<g font-size="11" fill="#4d687f">${svg}</g>`;
  el.onclick = (e) =>
    seek(
      Math.round(
        ((e.clientX - el.getBoundingClientRect().left - left) /
          (right - left)) *
          (frames.length - 1),
      ),
    );
}
function update() {
  const f = frames[index],
    grid = selected === "grid",
    s = f.sites[selected];
  $("stamp").textContent = fmt(f.t, 3) + " s";
  $("scrub").value = index;
  $("prev").disabled = index === 0;
  $("next").disabled = index === frames.length - 1;
  $("role").textContent = grid
    ? "IEEE9 · 慢层调度"
    : stations[selected] + " · Bus " + [8, 6, 5][selected];
  $("description").textContent = grid
    ? "PPO 每 2 秒选择三站优先次序。下垂规则给出需求，各站按可用能力接收分配。"
    : "快层每秒依次选择储能和光伏动作。三站共享两套冻结策略参数。光伏实发含基态功率。";
  const rows = grid
    ? [
        ["慢层 · 站点优先序", "1 个策略"],
        ["快层 · 储能与光伏", "3 站 × 2 角色"],
      ]
    : [
        ["储能智能体 → 电池组", s.battery],
        ["光伏智能体 → 光伏阵列", s.pv],
      ];
  $("agents").innerHTML = rows
    .map(
      ([name, v]) =>
        `<div><span>${name}</span><b>${grid ? v : v == null ? "缺测" : fmt(v) + " kW"}</b></div>`,
    )
    .join("");
  document.querySelector("tbody").innerHTML = f.sites
    .map(
      (r, i) =>
        `<tr class="${String(i) === selected ? "active" : ""}"><td>${stations[i]}</td><td>${fmt(r.request)}</td><td>${fmt(r.delivered)}</td><td>${fmt(gap(r))}</td></tr>`,
    )
    .join("");
  const request = series("request"),
    delivered = series("delivered");
  $("power").innerHTML =
    `${grid ? "三站合计" : stations[selected]}　<i>请求 ${fmt(request[index])}</i>　<em>PCC 实交 ${fmt(delivered[index])}</em> kW`;
  $("frequency").textContent =
    "主网采样频率 " + fmt(f.hz, 6) + " Hz · " + fmt(f.sampleTime, 3) + " s";
  plot(
    $("kw"),
    [
      { values: request, color: "#cc681c" },
      { values: delivered, color: "#087970" },
    ],
    1,
  );
  plot($("hz"), [{ values: seriesHz(), color: "#3867b0" }], 5);
  if (inside) panel.update(f);
  else draw(canvas, selected, enter, 0, f.sites);
}
function seriesHz() {
  return frames.map((f) => f.hz);
}
function enter(key) {
  if (key === "grid") {
    leave();
    select(key);
    return;
  }
  if (!inside) history.pushState({ feeder: true }, "", "#" + stations[key]);
  else history.replaceState({ feeder: true }, "", "#" + stations[key]);
  show(key);
}
function show(key) {
  inside = true;
  $("hint").textContent = "拖动平移 · 滚轮缩放 · 选择设备查看当前帧量测";
  $("inside").hidden = $("inventory").hidden = false;
  document.querySelector(".map").hidden = $("summary").hidden = true;
  panel.open(stations[key]);
  select(key);
}
function leave() {
  if (!inside) return;
  inside = false;
  $("hint").textContent = "点击配网岛进入站内沙盘 · 站间连线表示控制关系";
  panel.close();
  $("inside").hidden = $("inventory").hidden = true;
  document.querySelector(".map").hidden = $("summary").hidden = false;
  update();
}
function back() {
  if (history.state?.feeder) history.back();
  else {
    history.replaceState(null, "", location.pathname);
    leave();
  }
}
$("back").onclick = back;
window.addEventListener("keydown", (e) => {
  if (inside && e.key === "Escape") back();
});
window.addEventListener("popstate", route);
function route() {
  const idx = stations.indexOf(location.hash.slice(1));
  if (idx >= 0) show(String(idx));
  else leave();
}
function select(key) {
  selected = key;
  document
    .querySelectorAll("nav button")
    .forEach((b, i) => b.setAttribute("aria-pressed", String(keys[i] === key)));
  update();
}
names.forEach((name, i) => {
  const button = document.createElement("button");
  button.textContent = name;
  button.onclick = () => {
    if (!i && inside) {
      history.replaceState(null, "", location.pathname);
      leave();
    }
    enter(keys[i]);
  };
  document.querySelector("nav").append(button);
});
function pause() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶ 播放";
}
function seek(i) {
  index = Math.min(frames.length - 1, Math.max(0, i));
  if (index === frames.length - 1) pause();
  update();
}
$("play").onclick = () => {
  if (timer) return pause();
  if (index === frames.length - 1) seek(0);
  $("play").textContent = "Ⅱ 暂停";
  timer = setInterval(() => seek(index + 1), 1000);
};
$("prev").onclick = () => seek(index - 1);
$("next").onclick = () => seek(index + 1);
$("scrub").oninput = (e) => seek(+e.target.value);
function install(data, label, start) {
  pause();
  frames = data;
  source = label;
  index = start;
  $("error").textContent = "";
  $("source").textContent = label;
  $("scrub").max = frames.length - 1;
  select(selected);
}
$("load").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  pause();
  $("load").disabled = $("reset").disabled = true;
  try {
    install(await readHolds(file), "本地轨迹 · 未核验来源 · " + file.name, 0);
  } catch (err) {
    $("error").textContent = "导入失败，保留原轨迹。" + err.message;
  } finally {
    e.target.value = "";
    $("load").disabled = $("reset").disabled = false;
  }
};
$("reset").onclick = () => install(demo(), "合成演示 · 未求解", 8);
$("csv").onclick = () => {
  const rows = [
    "source,write_s,sample_s,hz,station,request_kw,pcc_delta_kw,positive_gap_kw,battery_kw,pv_kw",
  ];
  for (const f of frames)
    f.sites.forEach((s, i) =>
      rows.push(
        [
          '"' + source.replaceAll('"', '""') + '"',
          f.t,
          f.sampleTime,
          f.hz,
          stations[i],
          s.request,
          s.delivered,
          gap(s),
          s.battery,
          s.pv,
        ].join(","),
      ),
    );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\uFEFF" + rows.join("\r\n")], {
      type: "text/csv;charset=utf-8",
    }),
  );
  a.download = "PowerZoo-" + source + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("reset").click();
route();
window.addEventListener("resize", update);
let last = 0;
function animate(t) {
  if (!inside && t - last > 50) {
    draw(canvas, selected, enter, t / 1000, frames[index].sites);
    last = t;
  }
  requestAnimationFrame(animate);
}
if (!matchMedia("(prefers-reduced-motion: reduce)").matches)
  requestAnimationFrame(animate);
