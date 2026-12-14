from playwright.sync_api import sync_playwright
from pathlib import Path
import argparse
import subprocess
import sys
from tempfile import TemporaryDirectory


def check(url, out):
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def save(name):
            page.screenshot(path=out / (name + ".png"))

        def request(fn):
            with page.expect_response(
                lambda r: r.url.endswith("/api")
                and r.request.method == "POST"
                and '"op":"close"' not in r.request.post_data
            ) as pending:
                fn()
            data = pending.value.json()
            assert "error" not in data, data.get("error")
            f = data["frame"]
            page.wait_for_function(
                "v=>document.body.dataset.frame==String(v)", arg=f["version"]
            )
            print(f["version"], f["mode"], f["seconds"], f["indicators"], flush=True)
            return data

        def select(key, value):
            return request(lambda: page.select_option("#" + key, value))

        def click(key):
            return request(lambda: page.click("#" + key))

        first = request(lambda: page.goto(url))
        assert first["frame"]["mode"] == "native"
        save("overview")
        page.click("#cockpit")
        save("native")
        assert (
            select("controller", "manual")["frame"]["values"]["RegControl.reg1"] == 25
        )
        assert click("reset")["frame"]["values"]["RegControl.reg1"] == 16
        save("manual")
        for mode in ["happo", "ppo"]:
            if page.input_value("#controller") != "manual":
                select("controller", "manual")
            click("reset")
            page.click("#fit")
            if not page.locator("#panel").is_visible():
                page.click("#cockpit")
            f = select("controller", mode)["frame"]
            assert f["mode"] == mode and len(f["decision"]["observation"]) == 54
            page.wait_for_selector(".command")
            save(mode)
            page.click(".command")
            assert not page.locator("#preview").count()
            page.click("#cockpit")
            after = click("step")["frame"]
            assert after["seconds"] == f["seconds"] + 3600
            assert (
                after["interval"]["Storage.batt1"]["requested"]
                == f["trace"]["Storage.batt1"]["requested"]
            )
            page.click("#scale")
            page.fill("#number", "0.7")
            request(lambda: page.click("#preview"))
            page.click("#cockpit")
            save(mode + "-load")
        select("controller", "native")
        assert (
            select("edition", "reference")["model"]["devices"]["Load.646"]["load_model"]
            == "2"
        )
        assert page.locator("#controller option[value=ppo]").is_disabled()
        select("edition", "research")
        page.click("#list")
        page.locator('button[data-id="Line.650632"]').click()
        page.click("#design > summary")
        page.fill('[data-field="NormAmps"]', "530")
        updated = click("editModel")
        assert updated["model"]["devices"]["Line.650632"]["normal_a"] == 530
        assert page.locator("#controller option[value=ppo]").is_disabled()
        page.click("#cockpit")
        save("workbench")
        assert click("reload")["model"]["devices"]["Line.650632"]["normal_a"] == 530
        assert click("defaults")["model"]["sha"] == first["model"]["sha"]
        select("network", "34Bus")
        click("continuous")
        page.wait_for_function("()=>Number(document.body.dataset.frame)>2")
        page.click("#continuous")
        page.click("#cockpit")
        page.locator("#snapshot").scroll_into_view_if_needed()
        save("timeline")
        select("network", "123Bus")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用本地权重和临时工作区核验在线模式")
    parser.add_argument("--happo", type=Path, required=True)
    parser.add_argument("--ppo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder, subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "studio",
            "--port",
            "0",
            "--backend",
            "opendss",
            "--workspace",
            folder,
            "--happo",
            str(args.happo),
            "--ppo",
            str(args.ppo),
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            url = next(
                line.split()[-1]
                for line in server.stdout
                if line.startswith("PowerZoo Studio http")
            )
            check(url, args.output)
        finally:
            server.terminate()
