"""Measure device cost per sentence: repeated runs, warm-up discarded, quality beside cost (RD6).

Run on the Pi 5 (real):  python 04_src/05_device_cost.py --voices MAIN_school140,L6_nanotwi --phase measure
Run (demo):              python 04_src/05_device_cost.py
For every voice x precision x threads setting in config.device, each school test sentence is spoken
warmup_runs + kept_runs times. Warm-up rows are logged with warmup=1 and never enter tables.
Each row records latency, real-time factor, peak memory, SoC temperature and the throttle flags.
Energy per sentence comes from the inline USB-C meter (logged by hand in 08_device/energy_log.csv).
Every row carries the phase tag. Only rows whose phase is in results_phases reach any table.
Output: 05_experiments/logs/device.csv
"""
from __future__ import annotations

import argparse
import os
import subprocess
try:
    import resource          # Linux and macOS only. The real device runs are on the Pi (Linux)
except ImportError:
    resource = None

import numpy as np

import mock
from common import ROOT, derived_seed, done, is_demo, load_config, path, read_csv, write_csv
from normalise import apply
from scorer import rtf
from tts_backends import Voice


def soc_temp_c():
    p = "/sys/class/thermal/thermal_zone0/temp"
    return int(open(p).read()) / 1000 if os.path.exists(p) else None


def throttled():
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return out.strip().split("=")[-1]
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default="L3_mms,L4_bibletts,L5_matched,MAIN_school140,L6_simba,L6_nanotwi,L6_stabletwi,L1_espeak")
    ap.add_argument("--phase", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    dev = cfg["device"]
    phase = a.phase or cfg["phase"]
    sents = [r for r in read_csv(path(cfg, "sentences")) if r["side"] == "school" and r["split"] == "test"]
    if a.limit:
        sents = sents[: a.limit]
    rows = []
    for name in a.voices.split(","):
        spec = cfg["voices"][name]
        for prec in dev["precisions"]:
            if prec == "int8" and spec["backend"] != "hf_vits":
                continue        # INT8 copies exist only for the MMS-family voices exported to ONNX
            for th in dev["threads"]:
                v = Voice(name, spec, cfg["mode"], precision=prec, threads=th)
                v.load()
                for r in sents:
                    text = apply(r["text_full"], spec.get("input_variant", "full"))
                    for rep in range(dev["warmup_runs"] + dev["kept_runs"]):
                        seed = derived_seed(cfg["seed"], "clip", r["sentence_id"])
                        if is_demo(cfg):
                            audio = mock.mock_duration(text)
                            lat = mock.mock_latency(name, prec, th, audio, derived_seed(seed, rep, prec, th))
                            temp = 55 + 10 * np.random.default_rng(rep).random()
                            mem = 700 + (300 if prec == "fp32" else 0)
                            thr = "0x0"
                        else:
                            audio, lat = v.synth(text, seed)
                            temp = soc_temp_c()
                            mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else 0
                            thr = throttled()
                        rows.append({"system": name, "precision": prec, "threads": th, "sentence_id": r["sentence_id"],
                                     "rep": rep, "warmup": int(rep < dev["warmup_runs"]), "audio_sec": round(audio, 3),
                                     "latency_sec": round(lat, 4), "rtf": round(rtf(lat, audio), 4),
                                     "peak_mem_mb": round(mem, 1), "soc_temp_c": round(temp, 1) if temp else "",
                                     "throttled": thr, "phase": phase})
    write_csv(ROOT / cfg["paths"]["logs"] / "device.csv", rows)
    done(f"{len(rows)} device runs logged ({sum(r['warmup'] for r in rows)} warm-up rows kept apart)",
         "python 04_src/06_machine_cer.py")


if __name__ == "__main__":
    main()
