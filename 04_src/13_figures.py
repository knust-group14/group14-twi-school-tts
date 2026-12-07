"""Figures from the logs. Greyscale with one olive highlight (#556B2F). PNG for drafts, PDF for the journal.

Run: python 04_src/13_figures.py
Figure 1  Learning curve: machine CER on the school test against school sentences used (0 = matched comparator,
          14, 35, 140), mean and seed interval, human reading as a dashed line           -> RQ1
Figure 2  Quality against cost on the Pi 5: machine CER (school) against real-time factor, FP32 and INT8 -> RQ2
Demo figures carry the watermark.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, WATERMARK, done, is_demo, load_config

OLIVE, GREY = "#556B2F", "#7F7F7F"


def mark(fig, demo):
    if demo:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", fontsize=16, color="#BFBFBF", alpha=0.6, rotation=20)


def main():
    cfg = load_config()
    demo = is_demo(cfg)
    an = json.loads((ROOT / cfg["paths"]["logs"] / "analysis.json").read_text(encoding="utf-8"))
    lad = an["ladder"]
    out = ROOT / cfg["paths"]["figures"]
    out.mkdir(parents=True, exist_ok=True)

    pts = [(0, "L5_matched"), (14, "MAIN_school14"), (35, "MAIN_school35"), (140, "MAIN_school140")]
    xs, ms, lo, hi = [], [], [], []
    for x, n in pts:
        ci = lad[n].get("seed_ci_school") or {}
        xs.append(x)
        ms.append(ci.get("mean", lad[n].get("machine_cer_school")))
        lo.append(ci.get("low") if ci.get("low") is not None else ms[-1])
        hi.append(ci.get("high") if ci.get("high") is not None else ms[-1])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(xs, lo, hi, color=GREY, alpha=0.25, label="seed interval (5 seeds)")
    ax.plot(xs, ms, "-o", color=OLIVE, label="fine-tuned on school sentences")
    if "L2_human" in lad and lad["L2_human"].get("machine_cer_school") is not None:
        ax.axhline(lad["L2_human"]["machine_cer_school"], ls="--", color="black", lw=1, label="human reading")
    ax.set_xlabel("School training sentences (0 = matched comparator trained on Bible sentences)")
    ax.set_ylabel("Machine CER on 40 school test sentences (points)")
    ax.set_xticks(xs)
    ax.legend(frameon=False, fontsize=8)
    mark(fig, demo)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure1_learning_curve.{ext}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for k, v in an["device"].items():
        s, prec, th = k.split("|")
        if th != "4" or lad.get(s, {}).get("machine_cer_school") is None:
            continue
        if prec == "int8" and s not in an["int8_rule"]:
            continue        # no INT8 quality measured for this voice
        y = lad[s]["machine_cer_school"] + (an["int8_rule"].get(s, {}).get("diff_int8_minus_fp32", 0) if prec == "int8" else 0)
        c = OLIVE if s == "MAIN_school140" else GREY
        ax.scatter(v["rtf_mean"], y, marker="o" if prec == "fp32" else "^", color=c, s=40)
        ax.annotate(f"{s} {prec}", (v["rtf_mean"], y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axvline(cfg["device"]["rtf_limit"], ls="--", color="black", lw=1)
    ax.set_xlabel("Real-time factor on Pi 5, 4 threads (below 1 = faster than speech)")
    ax.set_ylabel("Machine CER, school test (points)")
    mark(fig, demo)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure2_quality_vs_cost.{ext}", dpi=200)
    plt.close(fig)
    done("Figures 1 and 2 written to 06_results/figures", "python 04_src/14_integrity_report.py")


if __name__ == "__main__":
    main()
