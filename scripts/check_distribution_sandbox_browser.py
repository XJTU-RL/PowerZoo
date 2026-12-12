"""可选浏览器验收。先启动本机沙盘，需要 Playwright Python 和 Chrome。"""

import argparse
from pathlib import Path
from statistics import median

# 从生产布局获取对象锚点，再用真实鼠标命中测试核验详情，不能直接调用选择器逻辑。
ANCHORS = """async model=>{
 const {pos,wires}= (await import('/scene.js')).layout(model.devices)
 const clicks={}
 const fit=Math.min(innerWidth/1530,(innerHeight-120)/875)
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
        page.locator(f'[data-id="{key}"]').click()
        assert page.inner_text("#panelHead").strip() == key

    def save(name):
        if output:
            page.mouse.move(1, 1)
            page.screenshot(path=output / (name + ".jpg"), quality=94)

    def change(name, value=None):
        if value is not None:
            page.fill("#number", str(value))
        with page.expect_response(
            lambda r: r.url.endswith("/api")
            and f'"op":"{name}"' in (r.request.post_data or "")
        ) as req:
            click(name)
        frame = req.value.json()["frame"]
        page.wait_for_selector(f'body[data-frame="{frame["version"]}"]')
        return frame

    def switch(case):
        with page.expect_response(
            lambda r: r.url.endswith("/api")
            and '"op":"open"' in (r.request.post_data or "")
        ) as req:
            page.select_option("#case", case)
        page.wait_for_selector('body[data-frame="1"]')
        return req.value.json()

    with page.expect_response("**/api") as req:
        page.goto(f"http://127.0.0.1:{port}/")
    data = req.value.json()
    page.wait_for_selector('body[data-frame="1"]')
    first = page.evaluate("performance.getEntriesByName('sandbox-frame')[0].startTime")
    save("overview")
    objects = page.evaluate(ANCHORS, data["model"])
    assert set(objects) == set(data["frame"]["readings"])
    for key, (x, y) in objects.items():
        page.mouse.click(x, y)
        assert (
            page.is_visible("#panel") and page.inner_text("#panelHead").strip() == key
        ), key
        click("fit")
    print(f"点选 {len(objects)} 个对象，首帧 {first:.1f} ms")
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
