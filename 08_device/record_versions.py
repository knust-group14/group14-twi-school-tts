"""Record the exact software and model versions on the device, phase-tagged (Appendix B, form A7).

Run on the Pi:  python 08_device/record_versions.py --phase measure
Writes one row per item to 05_experiments/logs/versions_<phase>.csv: board, OS, kernel, Python, key packages,
the git commit of this repository, and the SHA-256 of every model file in models/. Run it at every gate and
again whenever anything is installed or updated. Never edit the file by hand.
"""
import argparse
import csv
import hashlib
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["numpy", "onnxruntime", "sherpa-onnx", "soundfile", "psutil", "gpiozero", "lgpio", "torch", "transformers"]


def read(path):
    try:
        return Path(path).read_bytes().decode(errors="ignore").strip("\x00").strip()
    except OSError:
        return "n/a"


def os_name():
    for line in read("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip('"')
    return platform.platform()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or "no git"
    except Exception:
        return "no git"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect():
    rows = [("board", read("/proc/device-tree/model")), ("os", os_name()), ("kernel", platform.release()),
            ("python", platform.python_version()), ("git_commit", git_commit())]
    for pkg in PACKAGES:
        try:
            rows.append((f"package:{pkg}", metadata.version(pkg)))
        except metadata.PackageNotFoundError:
            rows.append((f"package:{pkg}", "not installed"))
    for m in sorted((ROOT / "models").rglob("*")) if (ROOT / "models").exists() else []:
        if m.is_file() and m.suffix in {".onnx", ".pth", ".safetensors", ".bin"}:
            rows.append((f"model:{m.relative_to(ROOT).as_posix()}", sha256(m)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="alpha", choices=["alpha", "beta", "measure", "demo"])
    a = ap.parse_args()
    out = ROOT / "05_experiments" / "logs" / f"versions_{a.phase}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    stamp = datetime.now().isoformat(timespec="seconds")
    rows = collect()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "phase", "item", "value"])
        for item, value in rows:
            w.writerow([stamp, a.phase, item, value])
    print(f"[done] {len(rows)} version lines appended to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
