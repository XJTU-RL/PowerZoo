"""Studio 右上角电路单线拓扑图静态资源与前端契约回归测试。"""

from pathlib import Path
from threading import Thread
from urllib.request import urlopen

from studio.backend import ASSETS, LocalServer


def test_schematic_asset_registered_and_served():
    assert ASSETS["/schematic.js"] == "schematic.js"
    with LocalServer(0, None, ()) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(f"{base}/schematic.js", timeout=5) as resp:
                assert resp.status == 200
                assert "javascript" in resp.headers.get("Content-Type", "")
                body = resp.read().decode("utf-8")
                assert "export class Schematic" in body
                assert "style=" not in body
            with urlopen(f"{base}/", timeout=5) as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                for element_id in (
                    'id="topoCard"',
                    'id="topoSvg"',
                    'id="topoToggle"',
                    'id="topoMeta"',
                ):
                    assert element_id in html
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_app_and_scene_wire_schematic_highlighting():
    web_dir = Path(__file__).resolve().parents[1] / "studio" / "web"
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")
    scene_js = (web_dir / "scene.js").read_text(encoding="utf-8")
    assert 'from "./schematic.js"' in app_js
    assert "schematic.setHighlight(" in app_js
    assert "schematic.update(" in app_js
    assert "setHover(id)" in scene_js


def test_schematic_shares_heavy_threshold_with_scene():
    """拓扑图须与沙盘共享同一重载预警阈值，并在滑块变化时同步刷新着色。"""
    web_dir = Path(__file__).resolve().parents[1] / "studio" / "web"
    app_js = (web_dir / "app.js").read_text(encoding="utf-8")
    schematic_js = (web_dir / "schematic.js").read_text(encoding="utf-8")
    assert "heavy_threshold" not in schematic_js
    assert "setThreshold(threshold)" in schematic_js
    assert "schematic.update(model, frame, key, scene.threshold)" in app_js
    assert "schematic.setThreshold(scene.threshold)" in app_js
