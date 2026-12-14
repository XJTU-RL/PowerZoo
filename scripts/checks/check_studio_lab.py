"""通过本机浏览器验收三馈线控制与研究台。使用新的空参数工作区。"""

import argparse
from pathlib import Path
import json
from playwright.sync_api import sync_playwright


def check(port, out):
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        p = browser.new_page(viewport={"width": 1512, "height": 936})
        p.set_default_timeout(18000)
        errors = []
        p.on("pageerror", lambda error: errors.append(str(error)))

        def action(op, fn):
            with p.expect_response(
                lambda r: r.url.endswith("/api")
                and r.request.method == "POST"
                and json.loads(r.request.post_data)["op"] == op
            ) as pending:
                fn()
            data = pending.value.json()
            assert "error" not in data, data
            if "frame" in data and op != "history":
                p.wait_for_function(
                    "v=>document.body.dataset.frame===String(v)",
                    arg=data["frame"]["version"],
                )
            print(op, data.get("frame", {}).get("seconds"), flush=True)
            return data

        def button(op, id):
            return action(op, lambda: p.click("#" + id))

        def save(name):
            p.screenshot(path=out / (name + ".png"))

        action("open", lambda: p.goto(f"http://127.0.0.1:{port}"))
        for n in ("34Bus", "123Bus", "13Bus"):
            action("open", lambda: p.select_option("#network", n))
            for mode in ("happo", "ppo"):
                got = action("controller", lambda: p.select_option("#controller", mode))
                assert got["frame"]["decision"]["weights"]
                assert button("step", "step")["frame"]["settled"]["reward"]
        p.click("#lab")
        p.click('[data-page="study"]')
        for method in (
            "compare",
            "ablate",
            "sensitivity",
            "joint",
            "outage",
            "risk",
            "opf",
        ):
            p.select_option("#method", method)
            result = button("study", "compute")["report"]
            assert result["kind"] == method
            p.wait_for_selector("#report details")
            if method == "compare":
                assert len(result["arms"]) == 5
                save("compare")
        p.click('[data-page="time"]')
        p.select_option("#interval", "5")
        assert button("open", "newInterval")["model"]["step"] == 300
        p.fill("#evStart", "5")
        p.fill("#evEnd", "15")
        p.fill("#evValue", "0.7")
        button("events", "schedule")
        for _ in range(4):
            parent = button("step", "step")
        p.locator("#panel").evaluate("el=>el.scrollTop=0")
        save("timeline")
        p.locator("#historyIndex").evaluate(
            "el=>{el.value=2;el.dispatchEvent(new Event('input'))}"
        )
        old = button("history", "fullHistory")
        assert old["frame"]["seconds"] == 300
        child = button("fork", "fork")
        assert child["frame"]["case_hash"] == old["frame"]["case_hash"]
        button("step", "step")
        assert (
            button("resume", "resume")["frame"]["case_hash"]
            == parent["frame"]["case_hash"]
        )
        action("open", lambda: p.select_option("#case", "hybrid"))
        p.click("#lab")
        p.click('[data-page="physics"]')
        first = button("physics", "enablePhysics")["frame"]
        f = button("step", "step")["frame"]
        assert (
            f["field"]["PVSystem.solar"]["sun"]
            != first["field"]["PVSystem.solar"]["sun"]
        )
        assert f["physical"]["Storage.batt1"]["soh"] <= 1
        save("physics")
        assert not errors, errors
        browser.close()
        print("STUDIO_LAB_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.port, args.output)
