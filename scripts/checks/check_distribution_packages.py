"""分别构建配电组件，在仓库外验证无 Studio 短训与安装后端的 Studio。"""

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer

ROOT = Path(__file__).resolve().parents[2]


def run(cwd, *args):
    subprocess.run([sys.executable, "-I", *args], cwd=cwd, check=True)


def install(cwd, target, wheels):
    run(
        cwd,
        "-m",
        "pip",
        "install",
        "--no-deps",
        "--no-index",
        "--target",
        str(target),
        *map(str, wheels),
    )


def compat(work, ref, training, viewer):
    """可选地用指定历史提交中的实际客户端和后端双向测试公开会话协议。"""
    from io import BytesIO
    from zipfile import ZipFile

    if not (8 <= len(ref) <= 40 and all(c in "0123456789abcdef" for c in ref)):
        raise ValueError("需指定仓库中受信任的十六进制提交")
    legacy = work / "legacy"
    raw = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            ref,
            "studio",
            "powerzoo/core",
            "powerzoo/contracts",
            "powerzoo/backends",
        ],
        cwd=ROOT,
    )
    with ZipFile(BytesIO(raw)) as z:
        z.extractall(legacy)
    for old_client in (False, True):
        client = legacy if old_client else viewer
        physical = training if old_client else legacy
        run(
            work,
            "-c",
            f"""
import sys
from pathlib import Path
sys.path[:0]=[{str(training)!r},{str(client)!r}]
import powerzoo
powerzoo.__path__.insert(0,{str(physical / "powerzoo")!r})
from studio.backend import Sessions
from powerzoo.backends.opendss import connect
from contextlib import closing
import studio,powerzoo.backends
assert Path(studio.__file__).is_relative_to({str(client)!r})
assert Path(powerzoo.backends.__file__).is_relative_to({str(physical)!r})
with closing(connect(data_root=Path("platform").resolve())) as p:
    pool=Sessions(p.create,p.networks,p.diagnose)
    try:
        for name in p.networks:
            a=pool.handle("open",wind=False,network=name,mode="native")
            b=pool.handle("controller",a["token"],1,mode="manual")
            assert a["frame"]["readings"]==b["frame"]["readings"]
            assert pool.handle("step",a["token"],2)["frame"]["seconds"]==3600
    finally:pool.expire(0)
print("COMPAT_OK legacy_client={old_client}")
""",
        )


def browser_check(work, viewer):
    """Chrome 在开发环境运行，提供网页的进程仅能从安装目录导入两个包。"""
    from playwright.sync_api import expect, sync_playwright

    if __package__:
        from .check_studio_feeder_map import check as feeder_check
        from .check_studio_paired_plot import check as plot_check
        from .check_studio_visualization import check as visualization_check
    else:
        from check_studio_feeder_map import check as feeder_check
        from check_studio_paired_plot import check as plot_check
        from check_studio_visualization import check as visualization_check

    command = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
        "runpy.run_module('studio',run_name='__main__')",
        str(viewer),
        "--offline",
        "--port",
        "0",
    ]
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, text=True) as proc:
        try:
            timeout = Timer(30, proc.kill)
            timeout.start()
            try:
                line = proc.stdout.readline().strip()
            finally:
                timeout.cancel()
            if not line.startswith("PowerZoo Studio http://127.0.0.1:"):
                raise RuntimeError(f"独立播放器启动失败 {line!r}")
            base = line.removeprefix("PowerZoo Studio ")
            with (
                sync_playwright() as pw,
                pw.chromium.launch(channel="chrome") as browser,
            ):
                errors = []

                def monitor(page):
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.on(
                        "response",
                        lambda r: errors.append(r.url) if r.status >= 400 else None,
                    )
                    page.on(
                        "requestfailed", lambda r: errors.append((r.url, r.failure))
                    )
                    page.on(
                        "request",
                        lambda r: errors.append(r.url)
                        if r.url.startswith(("http:", "https:"))
                        and not r.url.startswith(base)
                        else None,
                    )

                page = browser.new_page()
                monitor(page)
                page.goto(base)
                expect(page.locator("#topoCard .topo-bus").first).to_be_visible()
                before = page.inner_text("#time")
                page.click("#next")
                expect(page.locator("#time")).not_to_have_text(before)
                page.goto(base + "multifeeder")
                expect(page.locator("#zoneSource")).to_contain_text("合成情景")
                page.click("#showCatalog")
                expect(page.locator("#layoutControls")).to_be_visible()
                feeder_check(browser, base + "multifeeder", monitor=monitor)
                plot_check(browser, base + "multifeeder", monitor=monitor)
                visualization_check(browser, base + "multifeeder", monitor=monitor)
                assert not errors, errors
                print("VIEWER_CHROME_OK")
        finally:
            proc.terminate()


def check(work, compat_ref=None, *, viewer_only=False, chrome=False):
    # 在全新目录模拟分别发布。绝不移动开发目录，不触碰当前解释器的 site-packages。
    source, dist = work / "platform", work / "wheels"
    files = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        .decode("utf-8")
        .split("\0")
    )
    for file in files:
        if viewer_only and not file.startswith(("studio/", "powerzoo/contracts/")):
            continue
        path = ROOT / file
        if not path.is_file():
            continue
        top = file.partition("/")[0]
        if top == "studio":
            if file.startswith("studio/adapters/"):
                continue
            dest = work / file
        elif (
            file.endswith(".py")
            or file.startswith(
                (
                    "configs/",
                    "node_systems/13Bus/",
                    "node_systems/34Bus/",
                    "node_systems/123Bus/",
                    "node_systems/34Bus_PV/",
                )
            )
            or file.endswith("pyproject.toml")
            or file.startswith("requirements")
        ):
            if top in (
                "tests",
                "research",
                "templates",
                "archive",
                "docs",
                "huggingface_spaces",
            ):
                continue
            dest = source / file
        else:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    assert not (source / "studio").exists()
    folders = (
        source / "powerzoo/contracts",
        source / "powerzoo/core",
        source / "powerzoo/backends",
        source,
        work / "studio",
    )
    if viewer_only:
        folders = (source / "powerzoo/contracts", work / "studio")
    for folder in folders:
        run(
            work,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "-w",
            str(dist),
            str(folder),
        )
    wheels = list(dist.glob("*.whl"))
    assert len(wheels) == (2 if viewer_only else 5)
    offline = work / "viewer"
    install(
        work,
        offline,
        [
            w
            for w in wheels
            if w.name.startswith(("powerzoo_studio-", "powerzoo_contracts-"))
        ],
    )
    run(
        work,
        "-S",
        "-c",
        f"""
import sys
sys.path.insert(0,{str(offline)!r})
from pathlib import Path
from importlib.util import find_spec
import studio, powerzoo.contracts
from studio.backend import ASSETS, WEB, LocalServer
from studio.providers import connect
root = Path({str(offline)!r}).resolve()
for package in (studio, powerzoo.contracts):
    assert Path(package.__file__).resolve().is_relative_to(root)
for module in ("studio.adapters", "powerzoo.api", "powerzoo.core", "powerzoo.backends", "envs", "torch", "dss"):
    assert find_spec(module) is None, module
for route, filename in ASSETS.items():
    path = (WEB / filename).resolve()
    assert path.is_relative_to(root / "studio") and path.is_file() and path.stat().st_size, route
from powerzoo.contracts.visualization import validate_visualization
import json
example = json.loads((WEB / ASSETS["/visualization.json"]).read_text(encoding="utf-8"))
assert validate_visualization(example) is example
print("VIEWER_ASSETS", len(ASSETS))
assert connect("auto") is None
with LocalServer(0, None, ()) as server:
    assert server.recording()["alternate"]
assert not {{"envs","dss","torch","powerzoo.core"}}.intersection(sys.modules)
""",
    )
    if chrome:
        browser_check(work, offline)
    if viewer_only:
        return
    training = work / "training"
    install(
        work, training, [w for w in wheels if not w.name.startswith("powerzoo_studio-")]
    )
    assert not (training / "studio").exists()
    # 独立示例只安装 Contracts 和 Studio，不借助训练平台或原生库。
    run(
        work,
        "-m",
        "pip",
        "wheel",
        "--no-deps",
        "--no-build-isolation",
        "-w",
        str(dist),
        str(source / "examples/radial_backend"),
    )
    install(work, offline, list(dist.glob("studio_radial_example-*.whl")))
    run(
        work,
        "-S",
        "-c",
        f"""
import sys
sys.path.insert(0,{str(offline)!r})
from studio.providers import connect
from studio.backend import Sessions
b=connect("radial")
s=Sessions(b.create,b.networks)
p=s.handle("open",wind=False,network="Radial")
q=s.handle("preview",p["token"],1,key="Load.*",value=1.5)
assert q["frame"]["losses"][0]>p["frame"]["losses"][0]
assert not {{"envs","dss","torch","powerzoo.core","powerzoo.backends"}}.intersection(sys.modules)
s.expire(0)
b.close()
""",
    )
    # 平台不带任何 Studio 源文件。验证合成数据、更新、冻结权重、配对评估与回放录制。
    config = "configs/experiments/vvc_13bus_smoke.yaml"
    run(
        source,
        "scripts/train.py",
        "--config",
        config,
        "--set",
        "train.num_env_steps=24",
        "--set",
        "train.save_interval=1",
        "--exp-name",
        "isolated",
    )
    checkpoint = next(
        source.glob("results/vvc/13Bus/happo/isolated/*/models/checkpoint_episode_1")
    )
    run(
        source,
        "scripts/eval.py",
        "--config",
        config,
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        "1",
        "--compare-baseline",
        "hold",
        "--sandbox",
        "--output",
        "results/frozen",
    )
    run(
        work,
        "-c",
        f"""
from pathlib import Path
import sys
sys.path.insert(0,{str(training)!r})
from powerzoo.api import open_distribution
from powerzoo.contracts.replay import load_recording
from contextlib import closing
assert load_recording(Path("platform/results/frozen/sandbox.json.gz"))["candidate"]
assert "studio" not in sys.modules
sys.path.insert(1,{str(offline)!r})
from studio.providers import connect
from studio.backend import Sessions
from importlib.util import find_spec
assert find_spec("studio.adapters") is None
with closing(connect("opendss", data_root=Path("platform").resolve())) as p:
    pool = Sessions(p.create, p.networks, p.diagnose)
    for network in p.networks:
        d = pool.handle("open",network=network,mode="native",wind=False)
        f = pool.handle("step",token=d["token"],version=1)["frame"]
        assert f["converged"] and f["seconds"] == d["model"]["step"]
        print(network,f["indicators"],flush=True)
    pool.expire(0)
import studio, envs
assert Path(studio.__file__).is_relative_to({str(offline)!r})
assert Path(envs.__file__).is_relative_to({str(training)!r})
assert "torch" not in sys.modules
""",
    )

    if compat_ref:
        compat(work, compat_ref, training, offline)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--compat-ref", help="受信任的旧版提交，省略时只运行当前组件")
    parser.add_argument(
        "--viewer-only",
        action="store_true",
        help="只构建与验证 Studio 和 Contracts，不运行训练或仿真",
    )
    parser.add_argument(
        "--chrome",
        action="store_true",
        help="与 --viewer-only 一起使用，以本机 Chrome 验证安装版回放与多配网交互",
    )
    args = parser.parse_args()
    if args.chrome and not args.viewer_only:
        parser.error("浏览器独立验收请同时指定 --viewer-only --chrome")
    if args.viewer_only and args.compat_ref:
        parser.error("--viewer-only 不包含物理后端，不能同时使用 --compat-ref")
    with TemporaryDirectory() as folder:
        check(
            Path(folder),
            args.compat_ref,
            viewer_only=args.viewer_only,
            chrome=args.chrome,
        )
        print(
            "独立播放器、协议与网页资源校验通过"
            if args.viewer_only
            else "六个 wheel、独立平衡后端、无 Studio 短训与回放、独立安装和三馈线校验通过"
        )
