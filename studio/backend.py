"""本机 HTTP 边界。按进程串行访问所有会话。"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic

from powerzoo.contracts.distribution import check_session
from .contracts import PROTOCOL, load_recording, pair

WEB = Path(__file__).with_name("web")
ASSETS = {
    "/run-summary.js": "run-summary.js",
    "/visualization.json": "../examples/visualization.json",
    "/map-layers.js": "map-layers.js",
    "/playback-clock.js": "playback-clock.js",
    "/visualization-data.js": "visualization-data.js",
    "/visualization-contract.js": "visualization-contract.js",
    "/visualization.js": "visualization.js",
    "/visualization.css": "visualization.css",
    "/experiment-layout.js": "experiment-layout.js",
    "/feeder-protocol.js": "feeder-protocol.js",
    "/feeder-topology.js": "feeder-topology.js",
    "/feeder-topology.css": "feeder-topology.css",
    "/feeder-readings.js": "feeder-readings.js",
    "/feeder-flow.js": "feeder-flow.js",

    "/mechanical.js": "mechanical.js",
    "/mechanical.css": "mechanical.css",
    "/matrix59.js": "matrix59.js",
    "/experiment-catalog.js": "experiment-catalog.js",
    "/experiment-catalog.css": "experiment-catalog.css",
    "/paired-plot.js": "paired-plot.js",
    "/decision-pair.js": "decision-pair.js",
    "/decision-pair.css": "decision-pair.css",
    "/experiment-diff.js": "experiment-diff.js",
    "/experiment-diff.css": "experiment-diff.css",
    "/decision-view.js": "decision-view.js",
    "/decision-view.css": "decision-view.css",
    "/comparison-board.js": "comparison-board.js",
    "/comparison-board.css": "comparison-board.css",

    "/feeder-view.js": "feeder-view.js",
    "/feeder-catalog.js": "feeder-catalog.js",
    "/feeder-panel.js": "feeder-panel.js",
    "/multifeeder": "multifeeder.html",
    "/multifeeder.css": "multifeeder.css",
    "/multifeeder.js": "multifeeder.js",
    "/archipelago.js": "archipelago.js",
    "/matrix.js": "matrix.js",
    "/matrix-input.js": "matrix-input.js",
    "/grid-map.js": "grid-map.js",
    "/grid-data.js": "grid-data.js",
    "/grid-plant.js": "grid-plant.js",
    "/unit-series.js": "unit-series.js",
    "/unit-series.css": "unit-series.css",
    "/holds.js": "holds.js",
    "/logo.svg": "logo.svg",
    "/": "index.html",
    "/lab.js": "lab.js",
    "/control.js": "control.js",
    "/app.js": "app.js",
    "/replay.js": "replay.js",
    "/topology.js": "topology.js",
    "/schematic.js": "schematic.js",
    "/diagnosis.js": "diagnosis.js",
    "/analysis.js": "analysis.js",
    "/zone-art.js": "zone-art.js",
    "/zone-panel.js": "zone-panel.js",
    "/zone-weather.js": "zone-weather.js",
    "/zone-weather.json": "../examples/zone-weather.json",
    "/weather.js": "weather.js",
    "/equipment.js": "equipment.js",
    "/line_editor.js": "line_editor.js",
    "/modeling.js": "modeling.js",
    "/lighting.js": "lighting.js",
    "/scene.js": "scene.js",
    "/art.js": "art.js",
    "/style.css": "style.css",
}
TYPES = {
    "svg": "image/svg+xml",
    "html": "text/html",
    "js": "text/javascript",
    "json": "application/json",
    "css": "text/css",
}


class Sessions:
    def __init__(self, factory, networks, diagnose=None, workspace=None):
        self.workspace = workspace
        self.diagnose = diagnose
        self.networks = networks
        self.factory = factory
        self.active = {}
        self.files = {}
        self.branches = set()

    def expire(self, age=1800):
        for token, (last, box) in list(self.active.items()):
            if monotonic() - last >= age:
                self.files.pop(token, None)
                self.branches.discard(token)
                self.active.pop(token)
                box.close()

    def _new(self, token, args, op, old=None):
        options = args.copy()
        if old is not None:
            options["climate"] = old.climate_input()
            if hasattr(old, "environment_input"):
                options["environment"] = old.environment_input()
            if op != "open":
                options["initial_version"] = old.version
        if self.workspace:
            preset = (
                "hybrid" if args.get("weather") else "wind" if args["wind"] else "base"
            )
            path = self.workspace.file(
                args.get("network", "13Bus"), args.get("edition", "research"), preset
            )
            stored, digest = self.workspace.read(path)
            if op in ("open", "reload"):
                options["plan"] = stored
        candidate = self.factory(**options)
        try:
            check_session(candidate)
            if self.workspace:
                if op in ("model", "defaults"):
                    digest = self.workspace.write(
                        path, self.files[token][1], candidate.description()["plan"]
                    )
                self.files[token] = path.name, digest
            return candidate
        except Exception:
            candidate.close()
            raise

    def _response(self, token, box):
        model = box.description()
        if token in self.branches:
            model["branch"] = True
        elif self.workspace:
            model["parameter_file"] = self.files[token][0]
        return dict(token=token, model=model, frame=box.frame)

    def handle(self, op, token=None, version=None, **args):
        self.expire()
        if op == "open":
            carry = args.pop("carry", False)
            if (
                type(carry) is not bool
                or set(args)
                - {"wind", "network", "weather", "edition", "mode", "step_s"}
                or args.get("mode", "manual")
                not in ("manual", "native", "happo", "ppo", "rule")
                or args.get("edition", "research") not in ("research", "reference")
                or type(args.get("wind")) is not bool
                or type(args.get("weather", False)) is not bool
                or not isinstance(args.get("network", "13Bus"), str)
                or args.get("network", "13Bus") not in self.networks
                or (args["wind"] and args.get("weather"))
            ):
                raise ValueError("不支持的网络或电源模式")
            if len(self.active) >= 16:
                raise ValueError("本地会话已满，请关闭闲置页面")
            source = None
            if carry:
                if not isinstance(token, str) or token not in self.active:
                    raise ValueError("原天气会话已过期")
                source = self.active[token][1]
                if type(version) is not int or source.version != version:
                    raise ValueError("天气帧已过期")
            token = token_urlsafe(24)
            box = self._new(token, args, op, source)
            self.active[token] = (monotonic(), box)
            return self._response(token, box)
        if not isinstance(token, str) or token not in self.active:
            raise ValueError("会话已结束，请刷新页面")
        _, box = self.active[token]
        self.active[token] = (monotonic(), box)
        if op == "close":
            self.files.pop(token, None)
            self.active.pop(token)
            self.branches.discard(token)
            box.close()
            return {}
        if type(version) is not int or box.version != version:
            raise ValueError("帧号过期，请刷新页面")
        if op == "resume" and not args:
            return self._response(token, box)
        if (
            op in ("fork", "history")
            and args.keys() == {"index"}
            and hasattr(box, "fork")
        ):
            if op == "fork" and len(self.active) >= 16:
                raise ValueError("会话已满")
            child = box.fork(self.factory, **args)
            if op == "history":
                try:
                    return dict(frame=child.frame, version=version)
                finally:
                    child.close()
            branch = token_urlsafe(24)
            self.active[branch] = (monotonic(), child)
            self.branches.add(branch)
            return self._response(branch, child)
        if op == "study" and hasattr(box, "study"):
            return dict(report=box.study(self.factory, **args), version=version)
        if op in ("model", "reload", "defaults") and token in self.branches:
            raise ValueError("历史分支禁止覆盖参数工作区")
        if (
            op == "model" and args.keys() == {"plan"} and isinstance(args["plan"], dict)
        ) or (self.workspace and op in ("reload", "defaults") and not args):
            old = box.description()
            preset = old.get("preset")
            if preset is None:
                weather = bool(old.get("pv"))
                wind = bool(old.get("wind")) and not weather
            else:
                weather = preset == "hybrid"
                wind = preset == "wind"
            options = dict(network=old["network"], weather=weather, wind=wind, **args)
            if "edition" in old:
                mode = box.frame["mode"]
                if mode not in ("native", "manual"):
                    raise ValueError("编辑模型前请先退出策略控制")
                options.update(edition=old["edition"], mode=mode)
                if old["step"] != 3600:
                    options["step_s"] = int(old["step"])
            candidate = self._new(token, options, op, box if "edition" in old else None)
            self.active[token] = (monotonic(), candidate)
            box.close()
            return self._response(token, candidate)
        if (
            op == "diagnose"
            and self.diagnose
            and args.keys() == {"bus", "phase", "group"}
        ):
            return dict(token=token, report=self.diagnose(self.factory, box, **args))
        if op == "export_weather" and not args:
            return dict(series=box.export_weather(), version=version)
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
        if self.path == "/studio.json":
            self.respond(
                200,
                dict(
                    protocol=PROTOCOL,
                    networks=self.server.sessions.networks,
                    assets=self.server.assets,
                    diagnosis=bool(self.server.sessions.diagnose),
                    default_mode=self.server.default_mode,
                ),
            )
            return
        if self.path == "/replay.json":
            try:
                self.respond(200, self.server.recording())
            except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
                self.respond(400, dict(error=f"无法加载回放：{exc}"))
            return
        if self.path == "/?control=manual":
            self.path = "/"
        if self.path not in ASSETS:
            self.send_error(404)
            return
        name = ASSETS[self.path]
        self.respond(200, (WEB / name).read_bytes(), TYPES[name.split(".")[-1]])

    def do_POST(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        if (
            self.path not in ("/api", "/experiment")
            or self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
            or self.headers.get_content_type() != "application/json"
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                raise ValueError("请求大小不合法")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/experiment":
                if not self.server.experiment:
                    raise ValueError("本地物理适配器不可用")
                result = self.server.experiment(
                    self.server.sessions.factory, self.server.recording(), **payload
                )
            else:
                result = self.server.sessions.handle(**payload)
        except Exception as exc:
            self.respond(400, dict(error=str(exc)))
            return
        self.respond(200, result)


class LocalServer(HTTPServer):
    # Windows 上复用同一回环端口会使请求随机落在不同进程。
    allow_reuse_address = False

    def __init__(
        self,
        port,
        factory,
        networks,
        replay=None,
        compare=None,
        experiment=None,
        diagnose=None,
        workspace=None,
        default_mode="native",
    ):
        self.default_mode = default_mode
        self.assets = None
        self.compare = compare
        self.experiment = experiment
        self.replay = replay
        super().__init__(("127.0.0.1", port), LocalHandler)
        self.sessions = Sessions(factory, tuple(networks), diagnose, workspace)
        self._data = None

    def recording(self):
        if self._data is None:
            data = load_recording(self.replay or WEB / "demo.json.gz")
            alternate = self.compare or (
                WEB / "ippo.json.gz" if self.replay is None else None
            )
            if alternate:
                data = pair(data, load_recording(alternate))
            enabled = self.experiment is not None and bool(
                data["model"].get("interventions")
            )
            self._data = dict(data, demo=self.replay is None, experiment=enabled)
        return self._data

    def service_actions(self):
        self.sessions.expire()

    def server_close(self):
        self.sessions.expire(0)
        super().server_close()
