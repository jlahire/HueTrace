import hashlib
import os
import urllib.request
from pathlib import Path


def fetch(name, url, sha256):
    root = Path(os.environ.get("HUETRACE_CACHE", Path.home() / ".cache" / "huetrace"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if path.exists():
        return path
    print(f"downloading {name} -> {path}", flush=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    got = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if got != sha256:
        tmp.unlink()
        raise RuntimeError(f"bad checksum for {name}: {got}")
    tmp.rename(path)
    return path
