"""Shared helpers: settings, seeds, paths, CSV logs and plain-English messages."""
from __future__ import annotations

import csv
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
WATERMARK = "SYNTHETIC DEMO DATA - not a result"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Read the one settings file. Every script calls this first."""
    p = Path(path) if path else ROOT / "03_configs" / "config.yaml"
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        sys.exit(f"Settings file not found: {p}. Run scripts from the repository folder.")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))


def derived_seed(master: int, *parts) -> int:
    """A stable seed for one clip, run or bootstrap, built from the master seed and its labels."""
    h = hashlib.sha256(("|".join([str(master)] + [str(x) for x in parts])).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def write_csv(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {p}")
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(p: Path) -> list[dict]:
    if not Path(p).exists():
        sys.exit(f"Missing file: {p}. Run the earlier step first (see README step table).")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_demo(cfg: dict) -> bool:
    return cfg.get("mode", "demo") == "demo"


def done(msg: str, next_cmd: str | None = None) -> None:
    print(f"[done] {msg}")
    if next_cmd:
        print(f"[next] {next_cmd}")
