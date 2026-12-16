"""用合成端口读数检查多配网接线、分时潮流与窄屏布局。"""

import json
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def check(browser, url, *, monitor=None):
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    if monitor:
        monitor(page)
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.goto(url)
    for name in ("IEEE13", "IEEE37", "IEEE34"):
        page.locator("nav button").filter(has_text=name).click()
        topo = page.locator("#inside .feeder-topology")
        expect(topo).to_be_visible()
        expect(topo.locator("strong")).to_contain_text(name)
        assert topo.locator(".topo-bus").count() > 0
        assert topo.locator(".topo-branch").count() > 0
        topo.get_by_role("button", name="收起").click()
        expect(topo.locator("svg")).to_be_hidden()
        topo.get_by_role("button", name="展开").click()
        expect(topo.locator("svg")).to_be_visible()

    def sample(t, closed, p):
        return {
            "station": "IEEE34",
            "t_s": t,
            "readings": {
                "Line.l1": {"closed": closed, "powers": [[p, 0], [None, None]]}
            },
        }

    doc = {
        "schema": "powerzoo.feeder.readings.v1",
        "source": "synthetic",
        "rows": [sample(20, True, -12), sample(21, False, 0)],
    }
    page.set_input_files(
        "#branchFile",
        {
            "name": "sample.json",
            "mimeType": "application/json",
            "buffer": json.dumps(doc).encode(),
        },
    )
    expect(page.locator("#branchStatus")).to_contain_text("合成示意")
    page.locator("#scrub").press("Home")
    line = page.locator('.topo-branch[data-id="Line.l1"]')
    line.press("Enter")
    expect(page.locator("#detail")).to_contain_text("-12.000 kW")
    page.click("#next")
    expect(page.locator("#detail")).to_contain_text("断开")
    assert line.locator(".topo-line").evaluate("e=>!!e.style.strokeDasharray")
    page.click("#next")
    expect(page.locator("#detail")).to_contain_text("缺少支路")
    assert not line.locator(".topo-line").evaluate("e=>!!e.style.strokeDasharray")
    page.click("#fit")
    page.set_viewport_size({"width": 390, "height": 840})
    page.wait_for_function(
        """() => {
      const boxes = [...document.querySelectorAll(
        '#inside .unit-marker:not([hidden]),#inside .feeder-topology,#flowHud'
      )].map(e => e.getBoundingClientRect());
      return boxes.length > 2 && boxes.every((a,i) => boxes.slice(i+1).every(b =>
        a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
    }""",
        timeout=3000,
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors


if __name__ == "__main__":
    from studio.backend import LocalServer

    with LocalServer(0, None, ()) as server, sync_playwright() as pw:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pw.chromium.launch(channel="chrome") as browser:
                check(browser, f"http://127.0.0.1:{server.server_port}/multifeeder")
        finally:
            server.shutdown()
            thread.join()
