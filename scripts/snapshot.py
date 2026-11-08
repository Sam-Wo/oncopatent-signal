"""Dated Parquet snapshots for data versioning (lightweight alternative to DVC).

    python scripts/snapshot.py                       # snapshot data/{dataset}/processed
    python scripts/snapshot.py --set project.dataset=real
    python scripts/snapshot.py --list

Copies every processed parquet to data/{dataset}/snapshots/YYYY-MM-DD[-n]/ and writes a
manifest with SHA-256 hashes, row counts, the git commit (if any) and the resolved config,
so any reported number can be traced back to the exact inputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oncopatent.config import REPO_ROOT, load_config  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfg = load_config(overrides=args.set)
    paths = cfg.paths
    root = paths.data / "snapshots"
    if args.list:
        for d in sorted(root.glob("*")):
            m = json.loads((d / "manifest.json").read_text())
            print(d.name, m["created"], len(m["files"]), "files", m.get("git_commit"))
        return 0
    stamp = dt.date.today().isoformat()
    dest = root / stamp
    n = 1
    while dest.exists():
        n += 1
        dest = root / f"{stamp}-{n}"
    dest.mkdir(parents=True)
    files = {}
    for p in sorted(paths.processed.glob("*.parquet")):
        shutil.copy2(p, dest / p.name)
        files[p.name] = {"sha256": sha256(p), "rows": pq.ParquetFile(p).metadata.num_rows, "bytes": p.stat().st_size}
    manifest = {"created": dt.datetime.now().isoformat(timespec="seconds"), "dataset": cfg.dataset,
                "as_of": str(cfg.as_of), "git_commit": git_commit(), "files": files, "config": dict(cfg)}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"snapshot -> {dest} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
