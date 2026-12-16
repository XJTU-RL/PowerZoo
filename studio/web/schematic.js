import { automaticBuses } from "./topology.js";
import { category, displayKind, names } from "./scene.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const VIEW_W = 320;
const VIEW_H = 214;
const PAD_X = 28;
const PAD_Y = 22;
const KIND_COLOR = {
  normal: "#007e87",
  heavy: "#dc8300",
  over: "#dc4441",
  unknown: "#687589",
};

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) node.setAttribute(k, String(v));
  }
  if (text != null) node.textContent = text;
  return node;
}

function busShortName(id) {
  const raw = id.startsWith("Bus.") ? id.slice(4) : id;
  if (raw === "sourcebus") return "SRC";
  return raw.toUpperCase();
}

function computeSchematicLayout(devices) {
  const entries = Object.entries(devices);
  const buses = entries.filter(([, d]) => d.kind === "Bus");
  const withXy = buses.filter(([, d]) => Array.isArray(d.xy) && d.xy.length >= 2);
  const raw = {};

  if (withXy.length >= Math.max(2, Math.ceil(buses.length * 0.6))) {
    for (const [id, d] of withXy) {
      // 电气单线图通常 Y 轴向上（北），映射到 SVG 时翻转 Y。
      raw[id] = [Number(d.xy[0]), -Number(d.xy[1])];
    }
    // 对少数缺失 xy 的母线（如新建母线），按相邻支路补齐位置。
    for (const [id] of buses) {
      if (raw[id]) continue;
      const neighbor = entries.find(
        ([, d]) =>
          (d.kind === "Line" || d.kind === "Transformer") &&
          d.parents?.includes(id) &&
          d.parents.some((p) => raw[p]),
      );
      const anchor = neighbor ? raw[neighbor[1].parents.find((p) => raw[p])] : [0, 0];
      raw[id] = [anchor[0] + 40, anchor[1] + 24];
    }
  } else {
    const auto = automaticBuses(entries);
    for (const [id] of buses) raw[id] = auto[id] || [0, 0];
  }

  const pts = Object.values(raw);
  if (!pts.length) return {};
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, maxY - minY);
  const availW = VIEW_W - PAD_X * 2;
  const availH = VIEW_H - PAD_Y * 2;
  const scale = Math.min(availW / spanX, availH / spanY);
  const offsetX = PAD_X + (availW - spanX * scale) / 2;
  const offsetY = PAD_Y + (availH - spanY * scale) / 2;

  const pos = {};
  for (const [id, [x, y]] of Object.entries(raw)) {
    pos[id] = [offsetX + (x - minX) * scale, offsetY + (y - minY) * scale];
  }
  return pos;
}

function buildBranchPath(a, b, slot = 0) {
  if (slot === 0) return { d: `M ${a[0].toFixed(1)} ${a[1].toFixed(1)} L ${b[0].toFixed(1)} ${b[1].toFixed(1)}`, mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const mag = (slot % 2 === 1 ? 1 : -1) * Math.ceil(slot / 2) * 12;
  const cx = (a[0] + b[0]) / 2 + nx * mag;
  const cy = (a[1] + b[1]) / 2 + ny * mag;
  return {
    d: `M ${a[0].toFixed(1)} ${a[1].toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b[0].toFixed(1)} ${b[1].toFixed(1)}`,
    mid: [(a[0] + 2 * cx + b[0]) / 4, (a[1] + 2 * cy + b[1]) / 4],
  };
}

export class Schematic {
  constructor(root, { onHover, onSelect, brief, title }) {
    this.root = root;
    this.svg = root.querySelector("#topoSvg, [data-topo=svg]");
    this.titleEl = root.querySelector("#topoTitle, [data-topo=title]");
    this.metaEl = root.querySelector("#topoMeta, [data-topo=meta]");
    this.toggleBtn = root.querySelector("#topoToggle, [data-topo=toggle]");
    this.onHover = onHover;
    this.onSelect = onSelect;
    this.brief = brief;
    this.title = title;
    this.model = null;
    this.frame = null;
    this.pos = {};
    this.branches = new Map();
    this.attachedByBus = new Map();
    this.hoveredId = null;
    this.selectedId = null;
    this.threshold = 0.8;
    this._entries = [];
    this._busIds = [];
    this.collapsed = false;
    this.hiLayer = null;

    this.toggleBtn.onclick = () => {
      this.collapsed = !this.collapsed;
      this.root.classList.toggle("collapsed", this.collapsed);
      this.toggleBtn.textContent = this.collapsed ? "展开" : "收起";
      this.toggleBtn.setAttribute("aria-expanded", String(!this.collapsed));
    };
  }

  update(model, frame, selectedId = null, threshold = this.threshold) {
    this.model = model;
    this.frame = frame;
    this.selectedId = selectedId;
    if (Number.isFinite(threshold)) this.threshold = threshold;
    if (!model || !frame) {
      this.root.hidden = true;
      return;
    }
    this.root.hidden = false;
    this.pos = computeSchematicLayout(model.devices);
    this.branches.clear();
    this.attachedByBus.clear();

    const entries = Object.entries(model.devices);
    const busIds = entries.filter(([, d]) => d.kind === "Bus").map(([id]) => id);
    this._entries = entries;
    this._busIds = busIds;
    for (const id of busIds) this.attachedByBus.set(id, []);

    for (const [id, d] of entries) {
      if (d.kind === "Bus" || d.kind === "Line" || d.kind === "Transformer" || d.kind === "RegControl") continue;
      const parent = d.parents?.[0];
      if (parent && this.attachedByBus.has(parent)) {
        this.attachedByBus.get(parent).push(id);
      }
    }

    this.titleEl.textContent = `${model.network || "配电网"} 电路拓扑`;
    this.renderBase(entries, busIds);
    this.renderHighlight();
  }

  setThreshold(threshold) {
    if (!Number.isFinite(threshold) || threshold === this.threshold) return;
    this.threshold = threshold;
    if (!this.model || !this.frame) return;
    this.renderBase(this._entries, this._busIds);
    this.renderHighlight();
  }

  renderBase(entries, busIds) {
    const svg = this.svg;
    svg.replaceChildren();
    const { devices } = this.model;
    const { readings } = this.frame;
    const threshold = this.threshold;

    const gGrid = el("g", { class: "topo-grid" });
    const gBranch = el("g", { class: "topo-branches" });
    const gShunt = el("g", { class: "topo-shunts" });
    const gBus = el("g", { class: "topo-buses" });
    const gHi = el("g", { class: "topo-hi" });
    this.hiLayer = gHi;

    const pairSeen = {};
    let branchCount = 0;

    for (const [id, d] of entries) {
      if (d.kind !== "Line" && d.kind !== "Transformer") continue;
      if (!d.parents || d.parents.length < 2) continue;
      const [busA, busB] = d.parents;
      const a = this.pos[busA];
      const b = this.pos[busB];
      if (!a || !b) continue;
      branchCount += 1;

      const pairKey = [busA, busB].sort().join("|");
      const slot = pairSeen[pairKey] || 0;
      pairSeen[pairKey] = slot + 1;
      const { d: pathD, mid } = buildBranchPath(a, b, slot);
      const row = readings[id] || {};
      const state = category(row, threshold);
      const strokeColor = KIND_COLOR[state] || KIND_COLOR.normal;
      const isOpen = row.closed === false;

      this.branches.set(id, { d: pathD, mid, busA, busB, kind: d.kind, switch: !!d.switch, link: d.link });

      const group = el("g", { class: "topo-branch", "data-id": id });
      group.appendChild(
        el("path", {
          d: pathD,
          class: "topo-line" + (isOpen ? " is-open" : ""),
          stroke: strokeColor,
          "stroke-width": d.kind === "Transformer" ? 2.4 : 2,
          fill: "none",
        }),
      );
      if (d.kind === "Transformer") {
        group.appendChild(el("circle", { cx: (mid[0] - 2.6).toFixed(1), cy: mid[1].toFixed(1), r: 3.6, class: "topo-xfmr" }));
        group.appendChild(el("circle", { cx: (mid[0] + 2.6).toFixed(1), cy: mid[1].toFixed(1), r: 3.6, class: "topo-xfmr" }));
      } else if (d.switch) {
        group.appendChild(
          el("rect", {
            x: (mid[0] - 3.5).toFixed(1),
            y: (mid[1] - 3.5).toFixed(1),
            width: 7,
            height: 7,
            rx: 1.5,
            class: "topo-switch" + (isOpen ? " is-open" : ""),
          }),
        );
      }
      const hit = el("path", { d: pathD, class: "topo-hit", fill: "none" });
      this.bindInteractive(group, id);
      group.appendChild(hit);
      gBranch.appendChild(group);
    }

    const dense = busIds.length > 50;
    const medium = busIds.length > 22 && !dense;
    const nodeR = dense ? 2.1 : medium ? 3.1 : 4.2;

    for (const id of busIds) {
      const p = this.pos[id];
      if (!p) continue;
      const row = readings[id] || {};
      const hasAlert = row.status && Object.values(row.status).some((s) => s !== "正常");
      const attached = this.attachedByBus.get(id) || [];
      const hasSource = attached.some((aid) => devices[aid]?.kind === "Vsource");
      const loads = attached.filter((aid) => devices[aid]?.kind === "Load");
      const ders = attached.filter((aid) => ["PVSystem", "Generator", "Storage", "Capacitor"].includes(devices[aid]?.kind));

      if (loads.length && !dense) {
        const lx = p[0];
        const ly = p[1] + nodeR + 5.5;
        gShunt.appendChild(
          el("path", {
            d: `M ${lx.toFixed(1)} ${(p[1] + nodeR).toFixed(1)} L ${lx.toFixed(1)} ${ly.toFixed(1)} M ${(lx - 2.4).toFixed(1)} ${(ly - 2.2).toFixed(1)} L ${lx.toFixed(1)} ${(ly + 1.2).toFixed(1)} L ${(lx + 2.4).toFixed(1)} ${(ly - 2.2).toFixed(1)}`,
            class: "topo-load-stub",
          }),
        );
      }
      if (ders.length && !dense) {
        ders.slice(0, 3).forEach((aid, idx) => {
          const kind = displayKind(aid, devices[aid]);
          const cls =
            kind === "PVSystem"
              ? "is-pv"
              : kind === "Generator"
                ? "is-wind"
                : kind === "SVG"
                  ? "is-svg"
                  : kind === "Storage"
                    ? "is-storage"
                    : "is-cap";
          gShunt.appendChild(
            el("circle", {
              cx: (p[0] + nodeR + 4 + idx * 4.5).toFixed(1),
              cy: (p[1] - nodeR - 2).toFixed(1),
              r: 2.1,
              class: "topo-der-pip " + cls,
            }),
          );
        });
      }

      const group = el("g", { class: "topo-bus", "data-id": id });
      if (hasSource) {
        group.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: nodeR + 3.2, class: "topo-source-ring" }));
      }
      group.appendChild(
        el("circle", {
          cx: p[0].toFixed(1),
          cy: p[1].toFixed(1),
          r: nodeR,
          class: "topo-node" + (hasAlert ? " is-alert" : hasSource ? " is-source" : ""),
        }),
      );
      if (!dense && (!medium || hasSource)) {
        const labelY = p[1] < PAD_Y + 14 ? p[1] - 7 : p[1] - nodeR - 4.5;
        const label = el(
          "text",
          {
            x: p[0].toFixed(1),
            y: labelY.toFixed(1),
            class: "topo-label" + (hasAlert ? " is-alert" : ""),
            "text-anchor": "middle",
          },
          busShortName(id),
        );
        group.appendChild(label);
      }
      group.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: dense ? 6 : 10, class: "topo-hit-node" }));
      this.bindInteractive(group, id);
      gBus.appendChild(group);
    }

    svg.append(gGrid, gBranch, gShunt, gBus, gHi);
    this.summaryText = `${this.model.network || "配电网"} · ${busIds.length} 母线 / ${branchCount} 支路 · 悬停联动高亮`;
  }

  bindInteractive(node, id) {
    node.onpointerenter = () => {
      this.setHighlight(id, this.selectedId);
      this.onHover?.(id);
    };
    node.onpointerleave = () => {
      this.setHighlight(null, this.selectedId);
      this.onHover?.(null);
    };
    node.onclick = (e) => {
      e.stopPropagation();
      this.onSelect?.(id);
    };
  }

  setHighlight(hoveredId, selectedId = this.selectedId) {
    this.hoveredId = hoveredId || null;
    this.selectedId = selectedId || null;
    if (!this.model || !this.frame || !this.hiLayer) return;
    this.renderHighlight();
  }

  resolveTarget(id) {
    if (!id || !this.model?.devices[id]) return null;
    const d = this.model.devices[id];
    if (d.kind === "Bus") return { mode: "bus", busId: id, deviceId: id };
    if (d.kind === "Line" || d.kind === "Transformer") {
      return { mode: "branch", branchId: id, busA: d.parents?.[0], busB: d.parents?.[1], deviceId: id };
    }
    if (d.kind === "RegControl") {
      const parentBranch = Object.entries(this.model.devices).find(([, dev]) => dev.link === id)?.[0];
      if (parentBranch) {
        const bd = this.model.devices[parentBranch];
        return { mode: "branch", branchId: parentBranch, busA: bd.parents?.[0], busB: bd.parents?.[1], deviceId: id };
      }
    }
    const busId = d.parents?.[0];
    if (busId && this.pos[busId]) {
      return { mode: "device", busId, deviceId: id, kind: displayKind(id, d) };
    }
    return null;
  }

  drawTarget(target, variant) {
    if (!target) return;
    const g = this.hiLayer;
    const cls = variant === "hover" ? "is-hover" : "is-selected";

    const addPill = (p, text) => {
      const tx = Math.max(26, Math.min(VIEW_W - 26, p[0]));
      const ty = p[1] < 34 ? p[1] + 19 : p[1] - 13;
      const w = Math.max(28, text.length * 6.5 + 10);
      g.appendChild(
        el("rect", {
          x: (tx - w / 2).toFixed(1),
          y: (ty - 10).toFixed(1),
          width: w.toFixed(1),
          height: 14,
          rx: 5,
          class: "topo-pill-bg " + cls,
        }),
      );
      g.appendChild(
        el(
          "text",
          {
            x: tx.toFixed(1),
            y: (ty + 0.5).toFixed(1),
            "text-anchor": "middle",
            class: "topo-pill-text " + cls,
          },
          text,
        ),
      );
    };

    if (target.mode === "branch") {
      const br = this.branches.get(target.branchId);
      if (br) {
        g.appendChild(el("path", { d: br.d, class: "topo-hi-line " + cls, fill: "none" }));
      }
      for (const bid of [target.busA, target.busB]) {
        const p = this.pos[bid];
        if (!p) continue;
        g.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: 7.5, class: "topo-hi-ring " + cls }));
        g.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: 4.5, class: "topo-hi-dot " + cls }));
        if (variant === "hover") addPill(p, busShortName(bid));
      }
      return;
    }

    const p = this.pos[target.busId];
    if (!p) return;
    g.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: variant === "hover" ? 10.5 : 8.5, class: "topo-hi-pulse " + cls }));
    g.appendChild(el("circle", { cx: p[0].toFixed(1), cy: p[1].toFixed(1), r: 5.5, class: "topo-hi-dot " + cls }));
    if (target.mode === "device") {
      const label = `${names[target.kind] || target.kind} → ${busShortName(target.busId)}`;
      addPill(p, label);
    } else if (variant === "hover") {
      addPill(p, busShortName(target.busId));
    }
  }

  renderHighlight() {
    const g = this.hiLayer;
    g.replaceChildren();
    const selTarget = this.resolveTarget(this.selectedId);
    const hovTarget = this.resolveTarget(this.hoveredId);
    if (selTarget && this.selectedId !== this.hoveredId) {
      this.drawTarget(selTarget, "selected");
    }
    if (hovTarget) {
      this.drawTarget(hovTarget, "hover");
    }

    this.renderMeta(hovTarget || selTarget);
  }

  renderMeta(activeTarget) {
    const activeId = this.hoveredId || this.selectedId;

    if (!activeId || !activeTarget) {
      this.metaEl.textContent = this.summaryText || "悬停沙盘或拓扑节点查看联动高亮";
      this.metaEl.classList.remove("is-active");
      return;
    }
    const label = this.title ? this.title(activeId) : activeId;
    const detail = this.brief ? this.brief(activeId) : "";
    if (activeTarget.mode === "device") {
      this.metaEl.textContent = `${label} (${activeId}) → 母线 ${busShortName(activeTarget.busId)} · ${detail}`;
    } else if (activeTarget.mode === "branch") {
      this.metaEl.textContent = `${label} · ${busShortName(activeTarget.busA)} ↔ ${busShortName(activeTarget.busB)} · ${detail}`;
    } else {
      const count = (this.attachedByBus.get(activeTarget.busId) || []).length;
      this.metaEl.textContent = `母线 ${busShortName(activeTarget.busId)} · ${detail}` + (count ? ` · 挂接 ${count} 台设备` : "");
    }
    this.metaEl.classList.add("is-active");
  }
}
