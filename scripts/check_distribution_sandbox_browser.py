"""可选浏览器验收。先启动本机沙盘，需要 Playwright Python 和 Chrome。"""

import argparse
import json
from pathlib import Path
from statistics import median

# 从生产布局获取对象锚点，再用真实鼠标命中测试核验详情，不能直接调用选择器逻辑。
ANCHORS = """async model=>{
 const {pos,wires,extent}= (await import('/scene.js')).layout(model.devices,model.network)
 const clicks={}
 const fit=Math.min(innerWidth/1530,(innerHeight-120)/875)/extent
 for(const [id,[x,y]] of Object.entries(pos)){
   const d=model.devices[id]
   const [u,v]=d.kind==="Line"&&!d.switch
     ? wires.find(w=>w.id===id).path[1] : [x,y-(d.kind==='RegControl'?0:19)]
   clicks[id]=[innerWidth/2+fit*u,innerHeight/2+fit*v]
 }
 return clicks
}"""

PERFORMANCE = """async()=>{
 const start=performance.now()
 let n=0
 while(performance.now()-start<3000){
   await new Promise(requestAnimationFrame)
   n++
 }
 const fps=n*1000/(performance.now()-start)
 const samples=[]
 for(let i=0;i<20;i++){
   const before=document.body.dataset.frame
   document.getElementById("number").value=i%2?"1.00":"1.15"
   const t=performance.now()
   document.getElementById("preview").click()
   while(before===document.body.dataset.frame){
     if(performance.now()-t>5000) throw new Error("预览超时")
     await new Promise(requestAnimationFrame)
   }
   samples.push(performance.getEntriesByName("sandbox-frame").at(-1).startTime-t)
 }
 return [fps,samples]
}"""


def verify(page, output, port):
    def click(name):
        page.locator("#" + name).click()

    def find(key):
        click("list")
        page.fill("#find", key)
        page.locator(f'#results [data-id="{key}"]').click()
        assert page.inner_text("#panelHead").strip() == key

    def save(name):
        if output:
            page.mouse.move(65, 40)
            # 显式声明类型：部分 Playwright 版本不再从扩展名推断，png 不支持 quality。
            page.screenshot(path=output / (name + ".jpg"), type="jpeg", quality=94)

    def change(name, value=None, button=None):
        if value is not None:
            page.fill("#number", str(value))
        with page.expect_response(
            lambda r: r.url.endswith("/api")
            and f'"op":"{name}"' in (r.request.post_data or "")
        ) as req:
            click(button or name)
        assert req.value.ok, req.value.text()
        frame = req.value.json()["frame"]
        page.wait_for_selector(f'body[data-frame="{frame["version"]}"]')
        return frame

    def switch(case, control="case"):
        with page.expect_response(
            lambda r: r.url.endswith("/api")
            and '"op":"open"' in (r.request.post_data or "")
        ) as req:
            page.select_option("#" + control, case)
        page.wait_for_selector('body[data-frame="1"]')
        return req.value.json()

    with page.expect_response("**/api") as req:
        page.goto(f"http://127.0.0.1:{port}/?control=manual")
    data = req.value.json()
    page.wait_for_selector('body[data-frame="1"]')
    first = page.evaluate("performance.getEntriesByName('sandbox-frame')[0].startTime")
    # 单线图展开时覆盖部分沙盘坐标，先核实有拓扑，再用公开控件收起。
    page.wait_for_selector("#topoSvg .topo-bus")
    click("topoToggle")
    assert not page.is_visible("#topoSvg")
    save("overview")

    def hit_test(case):
        objects = page.evaluate(ANCHORS, case["model"])
        assert set(objects) == set(case["frame"]["readings"])
        for key, (x, y) in objects.items():
            page.mouse.click(x, y)
            assert (
                page.is_visible("#panel")
                and page.inner_text("#panelHead").strip() == key
            ), key
            click("fit")
        print(f"点选 {len(objects)} 个对象")

    print(f"首帧 {first:.1f} ms")
    hit_test(data)
    # 图上标签、悬停、告警清单和来电侧追踪均使用同一解。
    bus = data["frame"]["readings"]["Bus.675"]
    x, y = page.evaluate(ANCHORS, data["model"])["Bus.675"]
    page.mouse.move(x, y)
    tip = page.inner_text("#tip")
    assert "A 相低压" in tip and "C 相低压" in tip and "B 相低压" not in tip
    assert f'{bus["voltage"]["3"]:.4f}' in tip
    click("issues")
    page.fill("#find", "低压")
    page.locator('#results [data-id="Bus.675"]').click()
    reason = page.inner_text(".busReason")
    assert "Bus.692" in reason and "Line.692675" in reason
    upstream = data["frame"]["readings"]["Bus.692"]["voltage"]["3"]
    assert f'{bus["voltage"]["3"] - upstream:.5f}' in reason
    save("bus-reason")
    page.locator('.busReason [data-id="Bus.692"]').click()
    assert page.inner_text("#panelHead").strip() == "Bus.692"
    click("fit")
    find("Bus.675")
    click("diagnose")
    page.wait_for_selector(".trialItem")
    assert page.input_value("#testPhase") == "3"
    assert "加剧" in page.inner_text("#trialResult")
    page.locator(".trialItem").filter(has_text="16 → 17").filter(
        has_text="reg3"
    ).click()
    assert "缓解" in page.inner_text("#trialResult")
    assert "reg3" in page.inner_text(".diagFinding") and "仍越限" in page.inner_text(
        ".diagFinding"
    )
    save("diagnosis")
    click("cycleTrials")
    page.locator(".trialItem[aria-pressed=true]").filter(
        has_text="Storage.batt1"
    ).wait_for()
    click("cycleTrials")
    with page.expect_response(
        lambda r: r.url.endswith("/api")
        and '"op":"diagnose"' in (r.request.post_data or "")
    ) as scan:
        page.select_option("#testGroup", "loads")
    report = scan.value.json()["report"]
    page.wait_for_selector(".trialItem")
    assert report["group"] == "loads" and report["results"][0]["device"] == "Load.675c"
    assert "Load.675c" in page.inner_text("#trialResult")
    with page.expect_download() as download:
        click("saveTrials")
    assert json.loads(download.value.path().read_text(encoding="utf-8")) == report
    assert page.get_attribute("body", "data-frame") == str(data["frame"]["version"])
    click("fit")
    click("layers")
    page.uncheck("#reasons")
    page.check("#reasons")
    click("fit")
    # 受控显示夹具，检查非默认相、缺测与同一母线同时高低压，不作为物理结果。
    diagnostics = page.evaluate(
        """async () => {
      const {busAlert, minimumVoltage} = await import('/analysis.js');
      const row = {status:{1:'低压',2:'高压',3:'缺测'},voltage:{1:0.93,2:1.11,3:null}};
      const off = {status:{1:'失电',2:'断开'},voltage:{1:0,2:0}};
      return [busAlert(row,[0.94,1.06]), minimumVoltage(row),
              busAlert(off,[0.94,1.06]),busAlert({status:{1:'正常'},voltage:{1:1}},[0.94,1.06])];
    }"""
    )
    mixed, minimum, off, normal = diagnostics
    assert mixed["worst"]["phase"] == "B" and "1.06" in mixed["details"][1]
    assert "缺测" in mixed["name"] and minimum == 0.93
    assert "失电" in off["name"] and "断开" in off["name"] and normal is None
    page.mouse.move(700, 460)
    page.mouse.wheel(0, -540)
    page.mouse.down()
    page.mouse.move(821, 517, steps=5)
    page.mouse.up()
    click("fit")
    for name in [
        "Load.634a",
        "Load.634b",
        "Load.634c",
        "RegControl.reg1",
        "RegControl.reg2",
        "RegControl.reg3",
    ]:
        find(name)
        page.locator("#native summary").first.click()
        page.fill("#native input", "winding" if name.startswith("Reg") else "kW")
        assert page.locator("#native details").count() > 0
    click("fit")
    click("scale")
    save("before")
    after = change("preview", 1.15)
    assert after["losses"][0] > data["frame"]["losses"][0]
    assert f'{after["losses"][0]:.2f}' in page.inner_text("#panel")
    save("after")
    click("compare")
    click("pin")
    assert change("reset")["readings"] == data["frame"]["readings"]
    click("pin")
    find("Capacitor.cap1")
    assert change("preview", 0)["readings"]["Capacitor.cap1"]["state"] == 0
    change("undo")
    find("RegControl.reg2")
    assert (
        abs(change("preview", 20)["readings"]["RegControl.reg2"]["tap"] - 1.025) < 1e-6
    )
    change("reset")
    find("Storage.batt1")
    click("pause")
    for _ in range(2):
        f = change("preview", 40)
        assert f["seconds"] == 0 and f["readings"]["Storage.batt1"]["soc"] == 0.5
    save("battery")
    assert change("step")["seconds"] == 3600
    click("pause")
    wind = switch("wind")
    assert wind["model"]["sha"] != data["model"]["sha"]
    find("Generator.wind")
    assert change("preview", 450)["readings"]["Line.671680"]["powers"][0][0] < -400
    save("wind")
    find("Line.671680")
    save("reverse")
    assert switch("base")["frame"]["readings"] == data["frame"]["readings"]
    click("scale")
    fps, samples = page.evaluate(PERFORMANCE)
    print(
        f"3 s 动画帧回调 {fps:.1f} Hz，20 次预览中位 {median(samples):.1f} ms，P95 {sorted(samples)[18]:.1f} ms"
    )

    click("fit")
    native34 = switch("34Bus", "network")
    assert native34["model"]["network"] == "34Bus"
    save("native34")
    hit_test(native34)
    hybrid = switch("hybrid")
    assert hybrid["model"]["network"] == "34Bus"
    save("hybrid34")
    hit_test(hybrid)
    click("sky")
    page.locator(".presets button").get_by_text("多云").click()
    page.fill("#seed", "375")
    page.check("#schedule")
    cloudy = change("weather", button="applyWeather")
    assert cloudy["weather"]["settings"]["seed"] == 375
    save("weather34")
    step = change("step")
    assert step["weather"]["sun"] != cloudy["weather"]["sun"]
    assert change("undo")["weather"] == cloudy["weather"]
    click("loads")
    page.get_by_label("工厂倍率").fill("0.85")
    with page.expect_response("**/api") as req:
        page.locator('[data-profile="工厂"]').click()
    group = req.value.json()["frame"]
    assert group["values"]["Load.s890"] == 0.85
    page.wait_for_selector(f'body[data-frame="{group["version"]}"]')
    save("loads34")
    # 在手动 34Bus 修改后临时查看另一条馈线，不请求任何物理操作。
    requests = []

    def observe(request):
        if request.url.endswith("/api"):
            requests.append(request.method)

    page.on("request", observe)
    with page.expect_response("**/replay.json") as replay:
        click("replay")
    page.wait_for_selector("#score")
    record = replay.value.json()
    assert record["demo"] and "13Bus" in page.inner_text("#replayName")
    assert "缺测" not in page.inner_text("#score")
    assert "31.00" in page.inner_text("#score")
    save("replay")
    page.locator('[title="Storage.batt1"]').click()
    assert not page.locator("#native, #preview").count()
    click("next")
    assert "47.37" in page.inner_text("#panel")
    page.wait_for_timeout(700)
    save("replay-storage")
    page.select_option("#arm", "hold")
    assert "100.00" in page.inner_text("#panel")
    page.select_option("#arm", "candidate")
    page.locator('[title="Capacitor.cap2"]').click()
    page.fill("#seek", "13")
    assert "已切除" in page.inner_text("#panel")
    click("next")
    assert "已投入" in page.inner_text("#panel")
    page.wait_for_timeout(700)
    save("replay-cap")
    page.select_option("#playSpeed", "2×")
    click("play")
    page.wait_for_selector('body[data-frame="15"]')
    click("play")
    assert "已切除" in page.inner_text("#panel")
    click("back")
    assert "已投入" in page.inner_text("#panel")
    page.select_option("#arm", "alternate")
    assert "IPPO" in page.inner_text("#replayName")
    page.select_option("#arm", "candidate")
    page.select_option("#rival", "alternate")
    page.fill("#seek", "1")
    page.locator('[title="Storage.batt1"]').click()
    with page.expect_response("**/experiment") as response:
        click("tryAction")
    assert response.value.ok, response.value.text()
    page.wait_for_selector("#restoreArm")
    assert "单区间试验" in page.inner_text("#status")
    save("experiment")
    click("restoreArm")
    assert "18.75" in page.inner_text("#panel")
    click("leave")
    assert not requests
    page.remove_listener("request", observe)
    assert page.input_value("#network") == "34Bus"
    assert page.input_value("#case") == "hybrid"
    assert page.get_attribute("body", "data-frame") == str(group["version"])
    find("Load.s890")
    assert float(page.input_value("#number")) == 0.85
    save("factory34")
    find("PVSystem.solar")
    save("solar34")
    # 光伏曲线：平台效率曲线从 0.1 起，低辐照时工作点落在定义域外；示例曲线从 0 起。
    platform = "0.1 0.86\n0.2 0.9\n1 0.98\n1.2 0.99"

    def low_sun(sun=60):
        click("adjustWeather")
        page.locator("#sun").evaluate("(e, value) => e.value = value", sun)
        frame = change("weather", button="applyWeather")
        find("PVSystem.solar")
        return frame

    page.locator("#design > summary").click()
    assert page.input_value("#pvEffPoints") == platform
    low_sun()
    assert "定义域外" in page.inner_text("#panel")
    page.locator("#design > summary").click()
    efficiency = page.locator("#design details:has(#pvEffPoints)")
    efficiency.locator("summary").click()
    efficiency.get_by_text("填入示例曲线").click()
    with page.expect_response(
        lambda r: r.url.endswith("/api")
        and '"op":"model"' in (r.request.post_data or "")
    ) as req:
        click("editModel")
    assert req.value.ok, req.value.text()
    edited = req.value.json()
    page.wait_for_selector(f'body[data-frame="{edited["frame"]["version"]}"]')
    params = edited["model"]["parameters"]["PVSystem.solar"]
    # 平台温度曲线外推后的最大直流为 1.728 pu，示例曲线的末点随之上取到 1.8。
    assert params["efficiency_curve"] == [
        [0, 0.82],
        [0.3, 0.95],
        [0.9, 0.97],
        [1.8, 0.97],
    ]
    assert params["temperature_curve"] == [[0, 1.2], [25, 1.0], [75, 0.8], [100, 0.6]]
    # 重建模型从零时刻开始，天气回到默认值，需要重新设低辐照。
    path = low_sun()["readings"]["PVSystem.solar"]["pv"]
    # 示例曲线 0–0.3 段从 0.82 升到 0.95；详情读数须等于引擎按新曲线求得的结果。
    x = path["dc_kw"] / edited["model"]["devices"]["PVSystem.solar"]["kva"]
    assert x < 0.3
    assert abs(path["efficiency"] - (0.82 + 0.13 * x / 0.3)) < 1e-6
    panel = page.inner_text("#panel")
    assert "定义域外" not in panel and f'{path["efficiency"] * 100:.1f}%' in panel
    # 夜间期望出力为 0：显示待机，不报限幅。
    low_sun(0)
    panel = page.inner_text("#panel")
    assert "待机" in panel and "限幅" not in panel
    page.locator("#design > summary").click()
    efficiency.locator("summary").click()
    # 合法曲线可以超出默认绘图范围：横轴随输入放宽到 1.9，末点落在绘图区右上角。
    # 横轴写死 0–1.5 时这条线在 x=480 处位于 y≈92，(480, 13) 取不到线色 #098a85。
    page.locator("#pvEffPoints").fill("0 0.5\n1.9 1")
    red, green, blue = page.evaluate(
        "([x, y]) => { const d = document.querySelector('#design details:has(#pvEffPoints) canvas')"
        ".getContext('2d').getImageData(x, y, 1, 1).data; return [d[0], d[1], d[2]]; }",
        [480, 13],
    )
    assert red < 60 and green > 110 and blue > 90, (red, green, blue)
    page.locator("#pvEffPoints").scroll_into_view_if_needed()
    save("pvcurve")
    change("model", button="baseModel")
    find("PVSystem.solar")
    page.locator("#design > summary").click()
    assert page.input_value("#pvEffPoints") == platform
    click("fit")
    native = switch("base")
    assert native["frame"]["readings"] == native34["frame"]["readings"]
    switch("13Bus", "network")
    hybrid13 = switch("hybrid")
    save("hybrid13")
    hit_test(hybrid13)
    click("fit")
    click("sky")
    page.check("#cycle")
    page.check("#schedule")
    page.fill("#startHour", "20")
    assert change("weather", button="applyWeather")["weather"]["sun"] == 0
    click("fit")
    save("night")
    click("sky")
    page.get_by_role("button", name="阵雨").click()
    page.fill("#startHour", "12")
    rain = change("weather", button="applyWeather")
    assert rain["weather"]["rain"] == 36
    save("showers")
    with page.expect_download() as download:
        click("weatherSave")
    with page.expect_response("**/api") as request:
        page.set_input_files("#weatherFile", str(download.value.path()))
    assert request.value.ok, request.value.text()
    page.wait_for_selector('#weatherSeries:has-text("synthetic")')
    assert request.value.json()["frame"]["grid"] == rain["grid"]
    page.locator("#weatherSeries").scroll_into_view_if_needed()
    page.wait_for_timeout(250)
    save("sequence")
    assert change("step")["weather"]["index"] == 1
    click("fit")
    switch("base")
    find("Bus.675")
    page.select_option("#addKind", "Transformer")
    page.select_option("#windings", "3")
    page.fill("#addName", "campus")
    new = change("model", button="addDevice")
    assert len(new["readings"]["Transformer.campus"]["windings"]) == 3
    page.locator("#design > summary").click()
    page.locator("#design details summary").nth(1).click()
    page.fill('[data-winding="tap_pu1"]', "1.00625")
    assert (
        change("model", button="editModel")["readings"]["Transformer.campus"][
            "windings"
        ][1]["tap"]
        == 1.00625
    )
    find("Bus.campus_lv")
    page.select_option("#addKind", "Storage")
    page.fill("#addName", "bat")
    change("model", button="addDevice")
    page.locator("#design > summary").click()
    page.locator("#design details summary").click()
    page.get_by_text("填入示例曲线").click()
    page.locator("#effPoints").scroll_into_view_if_needed()
    save("curve")
    change("model", button="editModel")
    frame = change("preview", 50)
    assert frame["trace"]["Storage.bat"]["applied"]["kw"] == 36.48
    energy = change("step")["interval"]["Storage.bat"]["energy"]
    assert abs(energy["residual_kwh"]) < 1e-5
    page.locator("#panel").evaluate("e=>e.scrollTop=0")
    page.wait_for_timeout(800)
    save("energy")
    change("preview", -30)
    find("Transformer.campus")
    save("windings")
    page.locator("#design > summary").click()
    change("model", button="baseModel")
    click("fit")
    switch("hybrid")
    click("layers")
    for mode in ("voltage", "loss", "vuf"):
        page.select_option("#metric", mode)
        assert page.locator("#content [data-id]").count() > 0
    save("vuf")
    page.select_option("#metric", "loading")
    click("fit")
    assert switch("base")["frame"]["readings"] == data["frame"]["readings"]

    find("Bus.675")
    page.fill("#addName", "studio_test")
    with page.expect_response("**/api") as request:
        click("addDevice")
    assert request.value.ok, request.value.text()
    page.wait_for_selector('[data-frame="2"]')
    assert "Load.studio_test" in page.inner_text("#panelHead")
    positions = page.evaluate(ANCHORS, request.value.json()["model"])
    x, y = positions["Load.studio_test"]
    assert 0 < x < page.viewport_size["width"] and 0 < y < page.viewport_size["height"]
    page.locator("#design>summary").click()
    page.locator('[data-field="kW"]').fill("70")
    save("model")
    with page.expect_response("**/api") as request:
        click("editModel")
    assert request.value.json()["model"]["devices"]["Load.studio_test"]["kw"] == 70
    page.wait_for_selector('[data-frame="3"]')
    page.locator("#design>summary").click()
    with page.expect_response("**/api") as request:
        click("baseModel")
    assert request.value.json()["model"]["sha"] == data["model"]["sha"]
    click("fit")
    find("Line.650632")
    page.locator("#design>summary").click()
    page.locator("#design details summary").first.click()
    page.locator('[data-cell="Rmatrix0"]').fill("0.00007546875")
    page.locator("#panel").evaluate(
        "(e)=>e.scrollTop=e.querySelector('#design').offsetTop-60"
    )
    save("matrix")
    with page.expect_response("**/api") as request:
        click("editModel")
    assert request.value.json()["frame"]["losses"][0] > data["frame"]["losses"][0] + 1
    click("fit")
    large = switch("123Bus", "network")
    page.wait_for_selector('#status:text("已收敛")')
    anchors = page.evaluate(ANCHORS, large["model"])
    assert len(anchors) == 373 and anchors == page.evaluate(ANCHORS, large["model"])
    assert all(0 < x < 1440 and 0 < y < 900 for x, y in anchors.values())
    save("large")
    click("list")
    assert set(
        page.locator("#results [data-id]").evaluate_all("els=>els.map(e=>e.dataset.id)")
    ) == set(anchors)
    click("list")
    for key in ["Storage.batt4", "Bus.300_open", "Line.sw7", "Capacitor.c83"]:
        find(key)
    click("fit")
    assert len(switch("hybrid")["model"]["devices"]) == 375
    find("PVSystem.solar")


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="可选截图目录")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        print("Chrome", browser.version)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(6000)
        try:
            verify(page, args.output, args.port)
            assert not errors, errors
        finally:
            page.goto("about:blank")
            browser.close()


if __name__ == "__main__":
    main()
