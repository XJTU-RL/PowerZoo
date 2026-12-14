"""真实 OpenDSS 后端的 Studio SVG 端到端 Chrome 浏览器检查。

启动本地 `python3 -m studio --port 0`（真实 OpenDSS 求解，非离线合成演示）：
1. 在 13Bus 临时实例的 Bus.675 新增 SVG（Generator.var1）
2. 在 Studio 地图画布点击该 SVG 选中设备，核对 device_type="svg" 渲染与零初态
3. 依次预览正无功 (+60 kvar)、负无功 (-60 kvar) 与相电流限幅工况 (+100 kvar 请求 -> 实测 < 100 kvar)
4. 验证地图标签、详情标题与详情实测无功均来自 OpenDSS 求解结果，不用设定值冒充实测
5. 点击恢复原模型并验证 0 浏览器错误
"""

import argparse
from pathlib import Path
import subprocess
import sys

from playwright.sync_api import sync_playwright

LABELS = """
window.labels = [];
const ctx = CanvasRenderingContext2D.prototype;
const {clearRect, fillText} = ctx;
ctx.clearRect = function(...args) {
  if (this.canvas.id === 'city') labels.length = 0;
  return clearRect.apply(this, args);
};
ctx.fillText = function(...args) {
  if (this.canvas.id === 'city') labels.push(args[0]);
  return fillText.apply(this, args);
};
"""

# 仅读取页面已绘制的设备坐标，不替换点击或绘图逻辑。
CANVAS_POINT = """async (id) => {
  const {layout} = await import('/scene.js');
  const res = await fetch('/api', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({op: 'open', network: '13Bus', wind: false}),
  });
  const base = await res.json();
  const added = await (await fetch('/api', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      op: 'model',
      token: base.token,
      version: base.frame.version,
      plan: {
        ...base.model.plan,
        changes: [{kind: 'SVG', name: 'var1', bus: 'Bus.675', phases: [1, 2, 3]}],
      },
    }),
  })).json();
  await fetch('/api', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({op: 'close', token: base.token}),
  });
  const {pos, extent} = layout(added.model.devices, added.model.network);
  const fit = Math.min(innerWidth / 1530, (innerHeight - 120) / 875) / extent;
  const [x, y] = pos[id];
  return [innerWidth / 2 + fit * x, innerHeight / 2 + fit * (y - 19)];
}"""


def wait_frame(page, version):
    page.wait_for_selector(f'body[data-frame="{version}"]', timeout=10000)


def preview_value(page, value, next_version):
    page.fill("#number", str(value))
    page.click("#preview")
    wait_frame(page, next_version)


def check(page, url, output):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.add_init_script(LABELS)
    page.goto(url + "?control=manual")
    wait_frame(page, 1)

    # 通过设备清单打开 Bus.675，新增 SVG 并求解
    page.click("#list")
    page.fill("#find", "Bus.675")
    page.click('#results button[data-id="Bus.675"]')
    assert page.inner_text("#panelHead").strip() == "Bus.675"
    page.select_option("#addKind", "SVG")
    page.fill("#addName", "var1")
    page.click("#addDevice")
    wait_frame(page, 2)
    assert page.inner_text("#panelHead").strip() == "Generator.var1"

    # 收起面板并归位视野，再直接点击地图画布上的 SVG，验证真实点击命中
    page.keyboard.press("Escape")
    page.click("#fit")
    point = page.evaluate(CANVAS_POINT, "Generator.var1")
    page.mouse.click(*point)
    assert page.inner_text("#panelHead").strip() == "Generator.var1"

    # 1) 零初态
    head0 = page.inner_text("#content .flex strong")
    assert "SVG 静止无功发生器" in head0 and "0 kvar" in head0, head0
    labels0 = page.evaluate("labels")
    assert "SVG 0 kvar" in labels0, labels0
    page.screenshot(path=output / "svg-0-zero.png")

    # 2) 正无功（发出 +60 kvar）
    preview_value(page, 60, 3)
    head_pos = page.inner_text("#content .flex strong")
    body_pos = page.inner_text("#content")
    labels_pos = page.evaluate("labels")
    assert "发出 60 kvar" in head_pos, head_pos
    assert "SVG 发出 60 kvar" in labels_pos, labels_pos
    assert "实测无功注入 kvar" in body_pos and "60.00" in body_pos, body_pos
    assert "-60.00" in body_pos, body_pos
    page.screenshot(path=output / "svg-1-inject-60.png")

    # 3) 负无功（吸收 -60 kvar）
    preview_value(page, -60, 4)
    head_neg = page.inner_text("#content .flex strong")
    body_neg = page.inner_text("#content")
    labels_neg = page.evaluate("labels")
    assert "吸收 60 kvar" in head_neg, head_neg
    assert "SVG 吸收 60 kvar" in labels_neg, labels_neg
    assert "-60.00" in body_neg, body_neg
    page.screenshot(path=output / "svg-2-absorb-60.png")

    # 4) 相电流限幅（请求 +100 kvar，Bus.675 低电压下实测应 < 100 kvar，绝不显示 100）
    preview_value(page, 100, 5)
    head_lim = page.inner_text("#content .flex strong")
    body_lim = page.inner_text("#content")
    labels_lim = page.evaluate("labels")
    svg_label = next(lbl for lbl in labels_lim if lbl.startswith("SVG 发出 "))
    measured_val = float(svg_label.split()[2])
    assert 80 < measured_val < 99, f"预期相电流限幅后实测在 80–99 kvar，实际 {svg_label}"
    assert f"发出 {svg_label.split()[2]} kvar" in head_lim, head_lim
    assert "SVG 发出 100 kvar" not in labels_lim, labels_lim
    assert "SVG 额定相电流限幅" in body_lim, body_lim
    assert "100.00 kvar" in body_lim, body_lim
    page.screenshot(path=output / "svg-3-clamped.png")
    print(
        f"SVG 地图选中实测核对通过: 0 kvar / +60 kvar / -60 kvar / 请求 100 -> 实测 {measured_val} kvar（限幅）",
        flush=True,
    )

    # 5) 恢复原模型
    page.click("#design summary")
    page.click("#baseModel")
    wait_frame(page, 6)
    assert not errors, errors
    assert not page.is_visible("#error"), page.inner_text("#error")
    print("PASS: 真实 OpenDSS + Chrome SVG 端到端检查通过，0 浏览器错误", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/studio-svg"),
        help="截图输出目录",
    )
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        [sys.executable, "-m", "studio", "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            url = server.stdout.readline().strip().split()[-1]
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                print("Chrome", browser.version, url, flush=True)
                page = browser.new_page(viewport={"width": 1700, "height": 1080})
                check(page, url, output)
                browser.close()
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
