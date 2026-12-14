"""本地参数文件只允许服务端选定目录、已知网络和版本。"""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def file(self, network, edition, preset):
        if not all(
            isinstance(s, str) and re.fullmatch("[a-zA-Z0-9_-]+", s)
            for s in (network, edition, preset)
        ):
            raise ValueError("无效的参数文件标识")
        return self.root / f"{network}-{edition}-{preset}.json"

    def read(self, path):
        if path.is_symlink():
            raise ValueError("参数文件不能是符号链接")
        if not path.exists():
            return None, None
        if path.stat().st_size > 65536:
            raise ValueError("参数文件超出 64 KiB")
        raw = path.read_bytes()
        plan = json.loads(raw)
        if not isinstance(plan, dict):
            raise ValueError("参数文件必须是建模方案")
        return plan, sha256(raw).hexdigest()

    def write(self, path, version, plan):
        raw = (
            json.dumps(plan, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        ).encode()
        if len(raw) > 65536:
            raise ValueError("参数文件超出 64 KiB")
        with NamedTemporaryFile(dir=self.root, delete=False) as out:
            temp = Path(out.name)
            out.write(raw)
        try:
            if self.read(path)[1] != version:
                raise ValueError("参数文件已变更，请先重新读取")
            # 保存实际被替换的完整字节，按散列去重，供恢复和外部改写核对。
            if version:
                archive = self.root / "history"
                archive.mkdir(exist_ok=True)
                prior = path.read_bytes()
                if sha256(prior).hexdigest() != version:
                    raise ValueError("参数文件已变更，请重新读取")
                revision = archive / (path.stem + "-" + version + ".json")
                if not revision.exists():
                    revision.write_bytes(prior)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        return sha256(raw).hexdigest()
