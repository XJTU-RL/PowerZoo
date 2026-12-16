"""用独立合成量测验证双轨图组件，不需要研究数据或仿真环境。"""

from threading import Thread

from playwright.sync_api import sync_playwright

from studio.backend import LocalServer


def check(browser, url):
    page = browser.new_page(viewport={"width": 390, "height": 800}, has_touch=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.goto(url)
    page.evaluate("""async () => {
      const {createPairedPlot} = await import('/paired-plot.js');
      const root = document.createElement('div');
      document.body.replaceChildren(root);
      const view = createPairedPlot(root, i => view.paint(i), v => v ?? '缺测');
      view.load({
        times: [4, 5, 6, 7], first: 1, last: 2,
        rows: [
          {key:'heat', name:'热功率', unit:'kW', left:[0, 0, 2, null],
           values:[0, 3, 0, 4], peak:{index:1, delta:3}},
          {key:'gap', name:'缺测', unit:'kW', left:[null,null,null,null],
           values:[0, 0, 0, 0], peak:null}
        ]
      }, 0);
    }""")
    plot = page.locator(".paired-plot svg")
    assert plot.locator(".pp-data").count() == 3
    plot.tap(position={"x": 85, "y": 100})
    plot.press("End")
    assert "缺测" in plot.get_attribute("aria-valuetext")
    page.select_option('[aria-label="曲线范围"]', "peak")
    assert plot.get_attribute("aria-valuenow") == "5"
    assert "对照 − 基准 +3 kW" in plot.get_attribute("aria-valuetext")
    plot.press("ArrowRight")
    assert "对照 − 基准 -2 kW" in plot.get_attribute("aria-valuetext")
    page.select_option('[aria-label="曲线指标"]', "gap")
    assert page.locator(".pp-tools button").is_disabled()
    assert plot.locator(".pp-data").last.get_attribute("d") == ""
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


if __name__ == "__main__":
    with LocalServer(0, None, ()) as server, sync_playwright() as pw:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pw.chromium.launch(channel="chrome") as browser:
                check(browser, f"http://127.0.0.1:{server.server_port}/multifeeder")
        finally:
            server.shutdown()
            thread.join()
