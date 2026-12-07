"""Check the machine before any run.
Run: python 04_src/00_check_env.py
Prints Python and package versions, RAM, disk, GPU, whether this is a Raspberry Pi 5, and which keys are set
(never their values)."""
import importlib
import os
import platform
import shutil
import sys

from common import ROOT, done

CORE = ["numpy", "scipy", "yaml", "matplotlib", "pytest"]
EXTRA = ["torch", "transformers", "TTS", "onnxruntime", "sherpa_onnx", "datasets", "accelerate"]


def version(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None


def main():
    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed. Install it, then try again.")
    missing = []
    for m in CORE:
        v = version(m)
        print(f"  core  {m:12s} {v or 'MISSING'}")
        if not v:
            missing.append(m)
    for m in EXTRA:
        print(f"  extra {m:12s} {version(m) or 'not installed (only needed for real runs)'}")
    total, used, free = shutil.disk_usage(ROOT)
    print(f"Disk free: {free / 1e9:.1f} GB")
    try:
        import psutil  # optional
        print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
    except Exception:
        if os.path.exists("/proc/meminfo"):
            kb = int(open("/proc/meminfo").readline().split()[1])
            print(f"RAM: {kb / 1e6:.1f} GB")
    model = "/proc/device-tree/model"
    if os.path.exists(model):
        print("Board:", open(model, "rb").read().decode(errors="ignore").strip("\x00"))
    try:
        import torch
        print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    except Exception:
        print("GPU: not checked (torch not installed)")
    for key in ["HF_TOKEN"]:
        print(f"Key {key}: {'set' if os.environ.get(key) else 'not set (not needed for the demo)'}")
    if missing:
        sys.exit(f"Missing core packages: {', '.join(missing)}. Run: pip install -r requirements.txt")
    done("Environment ready", "python 04_src/make_demo_data.py   (demo)   or   python 04_src/01_get_data.py   (real)")


if __name__ == "__main__":
    main()
