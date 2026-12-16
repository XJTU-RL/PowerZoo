import { hasTerminal } from "./feeder-protocol.js";
import { draw } from "./archipelago.js";
import { feederPanel } from "./feeder-panel.js";
import { gridMap } from "./grid-map.js";
import { stations } from "./holds.js";

// 所有视图只消费主时钟发出的帧。禁止各屏另开播放计时器。
function peerView(template, enter, onSelect, onCamera, onGrid) {
  const root = template.cloneNode(true);
  root.removeAttribute("id");
  const nodes = new Map();
  for (const el of root.querySelectorAll("[id]")) {
    nodes.set(el.id, el);
    el.dataset.ref = el.id;
    el.removeAttribute("id");
  }
  // 仅挂载地图。主屏保留设备清单与编辑控件。
  const lookup = (id) => {
    if (!nodes.has(id))
      nodes.set(id, document.getElementById(id).cloneNode(false));
    return nodes.get(id);
  };
  const map = root.querySelector(".map"),
    canvas = map.querySelector("canvas");
  const panel = feederPanel(null, { lookup, onSelect, onCamera, peer: true });
  const grid = gridMap(enter, onGrid, lookup);
  const info = document.createElement("div");
  info.className = "run-reading";
  root.append(info);
  let prior, latest;
  function render(run, state) {
    const { selected, transmission, index, time, motion } = state;
    const f = run.frames[index],
      display = run.display;
    latest = { f, display, inside: selected !== "grid", transmission };
    const inside = selected !== "grid";
    if (prior !== selected) {
      if (prior != null && prior !== "grid") panel.close();
      if (inside) panel.open(stations[selected]);
      prior = selected;
    }
    map.hidden = inside || transmission;
    lookup("inside").hidden = !inside;
    lookup("transmission").hidden = !transmission;
    if (inside) panel.update(f, display.power, null, 0, run.frames, index);
    else if (transmission) {
      grid.choose(state.asset);
      grid.render(f, run.frames.meta, time, display, motion);
    } else draw(canvas, selected, enter, motion, f, display);
    const values = inside ? [f.sites[selected]] : f.sites;
    const sum = (key) => values.reduce((v, s) => v + s[key], 0);
    const device =
      inside && state.unitId
        ? values[0].devices?.find((d) => d.id === state.unitId)
        : null;
    const p = hasTerminal(run.frames.meta?.protocol)
      ? device?.terminal_p_mw
      : device?.p_mw;
    info.textContent =
      display.order +
      " " +
      display.power(sum("request")) +
      " · PCC 实交 " +
      display.power(sum("delivered")) +
      " " +
      display.unit +
      (device
        ? " · " +
          device.id +
          " P " +
          (Number.isFinite(p) ? p.toFixed(5) + " MW" : "缺测")
        : "");
  }
  function animate(t) {
    if (!latest || latest.inside) return;
    if (latest.transmission) grid.paint(t);
    else draw(canvas, "grid", enter, t, latest.f, latest.display);
  }
  return {
    root,
    panel,
    render,
    animate,
    dispose: () => {
      panel.close();
      panel.destroy();
      root.remove();
    },
  };
}

export function comparisonBoard(primary, enter, refresh) {
  const maps = document.getElementById("maps"),
    main = document.getElementById("primaryMap"),
    bar = document.getElementById("runBar");
  const template = main.cloneNode(true);
  const peers = [];
  let runs = [],
    camera = null;
  function syncCamera(state, origin) {
    camera = state;
    for (const p of [primary, ...peers.map((v) => v.panel)])
      if (p !== origin) p.camera(state);
  }
  function pick(id, focus, origin) {
    for (const p of [primary, ...peers.map((v) => v.panel)])
      if (p !== origin) p.pick(id, focus);
    if (focus) syncCamera(origin.snapshot(), origin);
    refresh();
  }
  function set(next) {
    runs = next;
    for (const p of peers.splice(0)) p.dispose();
    const active = runs.length > 1;
    bar.hidden = !active;
    maps.classList.toggle("comparing", active);
    document.getElementById("workspace").classList.toggle("paired", active);
    bar.replaceChildren();
    main.querySelector(".run-label").hidden = !active;
    if (!active) return;
    const hint = document.createElement("b");
    hint.textContent = "同步对照 · 橙框标记与 A 不同的设备";
    bar.append(hint);
    const note = document.createElement("small");
    note.textContent = "右栏和电气曲线显示 A。外部天气与独立主网量测仅绑定 A。";
    bar.append(note);
    runs.forEach((run, i) => {
      let root = main;
      if (i) {
        const pane = peerView(
          template,
          enter,
          (id, focus) => pick(id, focus, pane.panel),
          (s) => syncCamera(s, pane.panel),
          (id) => {
            const select = document.getElementById("asset");
            select.value = id;
            select.dispatchEvent(new Event("change"));
          },
        );
        peers.push(pane);
        root = pane.root;
        maps.append(root);
      }
      const label = root.querySelector(".run-label");
      label.hidden = false;
      label.textContent = run.label;
      const button = document.createElement("button");
      button.textContent = i ? "移除 " + run.label[0] : "结束对照";
      button.onclick = () => {
        set(i ? runs.filter((r) => r !== run) : [runs[0]]);
        refresh();
      };
      bar.append(button);
    });
    camera = null;
  }
  function render(state) {
    if (!peers.length) return;
    const { index, selected, unitId } = state;
    const base = runs[0].frames[index];
    const total = (f) =>
      (selected === "grid" ? f.sites : [f.sites[selected]]).reduce(
        (n, s) => n + s.delivered,
        0,
      );
    main.querySelector(".run-label").textContent =
      runs[0].label +
      " · PCC " +
      runs[0].display.power(total(base)) +
      " " +
      runs[0].display.unit;
    for (const [j, peer] of peers.entries()) {
      const run = runs[j + 1];
      run.display.particles = runs[0].display.particles;
      run.display.signals = runs[0].display.signals;
      if (selected !== "grid") peer.panel.syncHeat(primary.heatEnabled());
      peer.render(run, state);
      if (selected !== "grid") {
        if (peer.panel.selection() !== primary.selection())
          peer.panel.pick(primary.selection());
        if (!camera) peer.panel.camera(primary.snapshot());
        const left = base.sites[selected].devices;
        if (left) {
          const byId = new Map(left.map((d) => [d.id, d]));
          for (const d of run.frames[index].sites[selected].devices) {
            const a = byId.get(d.id);
            const different = [
              "target_mw",
              "p_mw",
              "q_mvar",
              "terminal_p_mw",
              "terminal_q_mvar",
              "soc",
            ].some(
              (k) =>
                Number.isFinite(a?.[k]) &&
                Number.isFinite(d[k]) &&
                Math.abs(a[k] - d[k]) > 1e-7,
            );
            const marker = peer.root.querySelector(
              '[data-id="' + CSS.escape("Unit." + d.id) + '"]',
            );
            marker?.classList.toggle("changed", different);
          }
        }
      }
    }
    camera = selected === "grid" ? null : primary.snapshot();
  }
  return {
    set,
    render,
    animate: (t) => peers.forEach((p) => p.animate(t)),
    get runs() {
      return runs;
    },
    pick: (id, focus) => pick(id, focus, primary),
    camera: (s) => syncCamera(s, primary),
  };
}
