import { Schematic } from "./schematic.js";

// 单线图和单网共用同一个渲染器。每屏独立保存高亮和折叠状态。
export function createFeederTopology(
  viewport,
  onSelect,
  { onResize, onHover, brief } = {},
) {
  viewport.querySelector(":scope > .feeder-topology")?.remove();
  const root = document.createElement("div");
  root.setAttribute("role", "region");
  root.className = "feeder-topology";
  root.hidden = true;
  root.innerHTML = `<div class="ft-head"><strong data-topo="title"></strong>
    <button type="button" data-topo="toggle" aria-expanded="true">收起</button></div>
    <svg data-topo="svg" viewBox="0 0 320 214" aria-label="配网单线图"></svg>
    <div data-topo="meta"></div>`;
  viewport.append(root);
  const diagram = new Schematic(root, { onSelect, onHover, brief });
  diagram.toggleBtn.addEventListener("click", () => {
    if (diagram.collapsed) onHover?.(null);
    onResize?.();
  });
  function highlight(hovered, selected) {
    if (diagram.hoveredId === hovered && diagram.selectedId === selected) {
      if (brief && (hovered || selected))
        diagram.renderMeta(diagram.resolveTarget(hovered || selected));
      return;
    }
    diagram.setHighlight(hovered, selected);
  }
  const lines = new Map();
  function close() {
    lines.clear();
    diagram.hoveredId = null;
    diagram.update(null, null);
    diagram.svg.replaceChildren();
    diagram.hiLayer = null;
  }
  return {
    root,
    get collapsed() {
      return diagram.collapsed;
    },
    place(top) {
      root.style.top = top + "px";
      return {
        x: root.offsetLeft,
        y: root.offsetTop,
        width: root.offsetWidth,
        height: root.offsetHeight,
      };
    },
    open(network, devices) {
      root.setAttribute("aria-label", network + " 电路拓扑");
      diagram.hoveredId = null;
      // 接线目录提供结构，不能据此宣称支路已合闸或运行正常。
      diagram.update({ network, devices }, { readings: {} });
      diagram.summaryText =
        diagram.attachedByBus.size +
        " 母线 · " +
        diagram.branches.size +
        " 支路";
      diagram.renderHighlight();
      lines.clear();
      for (const item of diagram.svg.querySelectorAll(".topo-branch")) {
        lines.set(item.dataset.id, item.querySelector(".topo-line"));
      }
      for (const item of diagram.svg.querySelectorAll("[data-id]")) {
        item.setAttribute("role", "button");
        item.setAttribute("aria-label", item.dataset.id);
        item.setAttribute("tabindex", "0");
        item.onfocus = item.onpointerenter;
        item.onblur = item.onpointerleave;
        item.onkeydown = (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelect(item.dataset.id);
          }
        };
      }
    },
    measure(data) {
      for (const [id, line] of lines) {
        const open = data.rows.get(id)?.closed === false;
        const rate = data.loading[id.toLowerCase()];
        const color = open
          ? "#8598a8"
          : !Number.isFinite(rate)
            ? ""
            : rate >= 1
              ? "#ca3434"
              : rate >= 0.8
                ? "#d97809"
                : "#008372";
        line.style.stroke = color;
        line.style.strokeDasharray = open ? "3 3" : "";
      }
    },
    select(id) {
      highlight(diagram.hoveredId, id ?? null);
    },
    hover(id) {
      highlight(id ?? null, diagram.selectedId);
    },
    close,
    destroy() {
      close();
      root.remove();
    },
  };
}
