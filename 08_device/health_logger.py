"""Device health logger for the Pi 5: temperature, throttle flags, CPU load and memory. No user data.

Run on the Pi:  python 08_device/health_logger.py --phase alpha --seconds 1800 --every 5
Every row carries the phase tag (alpha, beta or measure). Only 'measure' rows can ever reach results.
Output: 05_experiments/logs/health_<phase>.csv
"""
import argparse
import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("alpha", "beta", "measure", "demo")


def read(path, default=""):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def sample():
    temp = read("/sys/class/thermal/thermal_zone0/temp")
    try:
        thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip().split("=")[-1]
    except Exception:
        thr = "n/a"
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else ""
    mem = {}
    for line in read("/proc/meminfo").splitlines():
        k, v = line.split(":", 1)
        mem[k] = int(v.split()[0])
    used_mb = (mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) / 1024 if mem else ""
    return {"time": datetime.now().isoformat(timespec="seconds"), "soc_temp_c": int(temp) / 1000 if temp else "",
            "throttled": thr, "load1": load1, "mem_used_mb": round(used_mb, 1) if used_mb != "" else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=PHASES)
    ap.add_argument("--seconds", type=int, default=1800)
    ap.add_argument("--every", type=float, default=5.0)
    a = ap.parse_args()
    out = ROOT / "05_experiments" / "logs" / f"health_{a.phase}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    end = time.time() + a.seconds
    with open(out, "a", newline="") as f:
        w = None
        while time.time() < end:
            row = dict(sample(), phase=a.phase)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            time.sleep(a.every)
    print(f"[done] Health log written to {out}")


if __name__ == "__main__":
    main()
