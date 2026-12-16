"""用内置合成双网和单网录制验证通用回放，不依赖实验目录。"""

import csv
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def check(browser, url, *, monitor=None):
    page = browser.new_page(
        viewport={"width": 1540, "height": 1060}, reduced_motion="reduce"
    )
    if monitor:
        monitor(page)
    errors = []
    page.on("pageerror", lambda error: errors.append(error))
    page.goto(url)
    page.click("#openResearch")
    root = page.locator("#researchMap")
    panes = root.locator(".viz-pane")
    first = panes.first

    def control(key):
        return root.locator(f'[data-k="{key}"]')

    expect(panes).to_have_count(2)
    expect(control("network")).to_have_value("West")
    control("next").click()
    expect(control("device")).to_have_value("Storage.s")
    expect(root.locator('.unit-marker[aria-pressed="true"]')).to_have_count(2)
    expect(first.locator("dl")).to_contain_text("West/storage")
    expect(first.locator("dl")).to_contain_text("SOC 51.9722%")
    expect(first.locator(".viz-weather")).to_contain_text("云量 11%")
    expect(root.locator(".pp-legend")).to_contain_text("对照 − 基准 -5 kW")
    summary = control("summary")
    expect(summary.locator("tbody tr")).to_have_count(2)
    expect(summary).to_contain_text("共同有效 3 / 3 帧")
    with page.expect_download() as download:
        summary.get_by_text("导出全部指标 CSV").click()
    with download.value.path().open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    peer = next(r for r in records if r["metric"] == "p" and r["run"] == "B")
    assert float(peer["peak_signed_delta"]) == -5
    assert float(peer["peak_execution_s"]) == 1
    metric = root.get_by_label("曲线指标", exact=True)
    metric.select_option("credit")
    expect(summary).to_contain_text("共同有效 2 / 3 帧")
    expect(root.locator(".pp-legend")).to_contain_text("基准 0")
    metric.select_option("p")
    control("network").select_option("East")
    expect(control("seek")).to_have_value("1")
    expect(control("device")).to_have_value("Storage.s")
    expect(first.locator("dl")).to_contain_text("East/storage")
    expect(first.locator("dl")).to_contain_text("SOC 52.0278%")
    expect(first.locator(".viz-weather")).to_contain_text("云量 41%")
    expect(first.locator("dl")).to_contain_text("0.9 s → 1 s → 1.1 s")

    control("device").select_option("Line.main")
    expect(first.locator("dl")).to_contain_text("端口 2 · P -64 kW")
    expect(first.locator("dl")).to_contain_text("负载率 64.63%")
    first.locator('.topo-bus[data-id="Bus.2"]').press("Enter")
    expect(control("device")).to_have_value("Bus.2")
    expect(first.locator("dl")).to_contain_text("0.978 pu")
    first.locator(".camera").get_by_text("全景").click()
    # 右屏操作须改变两侧画面，无须依赖内部的镜头状态。
    canvases = panes.locator("canvas")
    before = canvases.evaluate_all("els=>els.map(e=>e.toDataURL())")
    panes.last.get_by_role("button", name="放大").click()
    after = canvases.evaluate_all("els=>els.map(e=>e.toDataURL())")
    assert len(before) == len(after) == 2 and all(a != b for a, b in zip(before, after))
    first.locator(".camera").get_by_text("全景").click()
    control("device").select_option("Storage.s")
    control("seek").press("Home")
    control("speed").select_option("10")
    control("play").click()
    expect(control("seek")).to_have_value("2")
    expect(control("play")).to_have_text("播放")
    expect(first.locator("dl")).to_contain_text("无可选有功偏好")
    expect(first.locator("dl")).to_contain_text("P 4 kW")
    expect(first.locator('.unit-marker[data-id="Storage.s"]')).to_contain_text("充电")
    # 拒绝无效上传时原网络、设备、时刻和量测不应改变。
    previous = first.locator("dl").inner_text()
    root.locator('input[type="file"]').set_input_files(
        {
            "name": "invalid.json",
            "mimeType": "application/json",
            "buffer": b'{"schema":"powerzoo.visualization.v1","runs":[]}',
        }
    )
    expect(root.get_by_role("alert")).to_contain_text("加载失败")
    expect(control("network")).to_have_value("East")
    expect(control("device")).to_have_value("Storage.s")
    expect(control("seek")).to_have_value("2")
    assert first.locator("dl").inner_text() == previous
    page.set_viewport_size({"width": 390, "height": 840})
    expect(first.locator(".feeder-topology")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1540, "height": 1060})
    control("recording").click()
    expect(control("network")).to_have_value("13Bus")
    expect(root.get_by_role("alert")).to_be_hidden()
    expect(control("device")).to_have_value("Storage.batt1")
    expect(summary.locator("tbody tr")).to_have_count(3)
    summary.locator("tbody tr").nth(2).get_by_role("button").click()
    expect(control("comparison")).to_have_value("2")
    expect(summary.locator(".rs-peer")).to_contain_text("IPPO")
    control("seek").press("Home")
    expect(control("seek")).to_have_value("0")
    expect(panes).to_have_count(2)
    control("next").click()
    expect(control("seek")).to_have_value("1")
    control("close").click()
    expect(page.locator("#sitePlots svg").first).to_be_visible()
    page.goto(url.removesuffix("/multifeeder") + "/")
    expect(page.locator("#topoCard .topo-bus").first).to_be_visible()
    page.click("#layers")
    page.check("#heat")
    expect(page.locator("#heat")).to_be_checked()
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
