"""python -m envs.distribution_sandbox"""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from secrets import token_urlsafe
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

from envs.powergrid.session import DSSSession
from utils.config_pipeline import ConfigLoader
from .simulation import Sandbox

WEB = Path(__file__).with_name("web")
ASSETS = {
    "/logo.svg": "logo.svg",
    "/": "index.html",
    "/app.js": "app.js",
    "/scene.js": "scene.js",
    "/art.js": "art.js",
    "/style.css": "style.css",
}
TYPES = {
    "svg": "image/svg+xml",
    "html": "text/html",
    "js": "text/javascript",
    "css": "text/css",
}
OVERLAY = "New Generator.wind bus1=680.1.2.3 phases=3 kV=4.16 kW=0 kvar=0 kVA=600 model=1 status=fixed"


def create(wind=False):
    loader = ConfigLoader()
    args = loader.load(experiment="configs/experiments/vvc_13bus_smoke.yaml").env_args
    folder = loader.base_path / args["dss_folder"]
    overlays = list(args["overlays"])
    with TemporaryDirectory() as temporary:
        if wind:
            folder = Path(shutil.copytree(folder, Path(temporary) / "wind"))
            (folder / "wind.dss").write_text(OVERLAY, encoding="ascii")
            overlays.append("wind.dss")
        session = DSSSession(
            folder, args["dss_file"], overlays, args["data"]["step_seconds"]
        )
    try:
        return Sandbox(session, [args["voltage_min"], args["voltage_max"]])
    except Exception:
        session.close()
        raise


class Sessions:
    def __init__(self, factory):
        self.factory = factory
        self.active = {}

    def expire(self, age=1800):
        for token, (last, box) in list(self.active.items()):
            if monotonic() - last >= age:
                self.active.pop(token)
                box.session.close()

    def handle(self, op, token=None, version=None, **args):
        self.expire()
        if op == "open" and args.keys() == {"wind"} and type(args["wind"]) is bool:
            if len(self.active) >= 16:
                raise ValueError("本地会话已满，请关闭闲置页面")
            token = token_urlsafe(24)
            box = self.factory(args["wind"])
            self.active[token] = (monotonic(), box)
            return dict(token=token, model=box.description(), frame=box.frame)
        if not isinstance(token, str) or token not in self.active:
            raise ValueError("会话已结束，请刷新页面")
        _, box = self.active[token]
        self.active[token] = (monotonic(), box)
        if op == "close":
            self.active.pop(token)
            box.session.close()
            return {}
        if type(version) is not int or box.version != version:
            raise ValueError("帧号过期，请刷新页面")
        if op == "properties" and args.keys() == {"key"}:
            return dict(properties=box.properties(args["key"]), version=version)
        return dict(token=token, frame=box.run(op, **args))


class LocalHandler(BaseHTTPRequestHandler):
    timeout = 3

    def respond(self, code, content, mime="application/json"):
        if isinstance(content, dict):
            content = json.dumps(content, allow_nan=False, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"
        )
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path not in ASSETS:
            self.send_error(404)
            return
        name = ASSETS[self.path]
        self.respond(200, (WEB / name).read_bytes(), TYPES[name.split(".")[-1]])

    def do_POST(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        if (
            self.path != "/api"
            or self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
            or self.headers.get_content_type() != "application/json"
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2048:
                raise ValueError("请求大小不合法")
            payload = json.loads(self.rfile.read(size))
            result = self.server.sessions.handle(**payload)
        except Exception as exc:
            self.respond(400, dict(error=str(exc)))
            return
        self.respond(200, result)


class LocalServer(HTTPServer):
    def __init__(self, port, factory):
        super().__init__(("127.0.0.1", port), LocalHandler)
        self.sessions = Sessions(factory)

    def service_actions(self):
        self.sessions.expire()

    def server_close(self):
        self.sessions.expire(0)
        super().server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    with closing(LocalServer(parser.parse_args().port, create)) as server:
        print(f"配电沙盘 http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
