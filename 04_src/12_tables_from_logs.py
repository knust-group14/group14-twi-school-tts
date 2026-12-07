"""Make every table in the proposal from the logs. No number is typed by hand.

Run: python 04_src/12_tables_from_logs.py
Table 1  Full ladder (machine CER school and Bible, relative to human, listener CER and MOS)  -> RQ2
Table 2  Domain loss, recovery and the primary test with its outcome class                 -> RQ1
Table 3  Rebuild check (MCD) and spelling test                                             -> RQ1
Table 4  Device cost per voice, precision and threads, plus the INT8 rule                  -> RQ2
Each table is written as CSV and Markdown in 06_results/tables. Demo tables carry the watermark.
"""
import json
from collections import defaultdict

import numpy as np

from common import ROOT, WATERMARK, done, is_demo, load_config, read_csv, write_csv


def fmt(x, d=1):
    return "" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def md(rows, title, demo):
    keys = list(rows[0].keys())
    lines = [f"# {title}", ""]
    if demo:
        lines += [f"**{WATERMARK}**", ""]
    lines += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def save(cfg, name, title, rows, demo):
    d = ROOT / cfg["paths"]["tables"]
    if demo:
        rows = [dict(r, note=WATERMARK) for r in rows]
    write_csv(d / f"{name}.csv", rows)
    (d / f"{name}.md").write_text(md(rows, title, demo), encoding="utf-8")


def main():
    cfg = load_config()
    demo = is_demo(cfg)
    an = json.loads((ROOT / cfg["paths"]["logs"] / "analysis.json").read_text(encoding="utf-8"))
    dic = read_csv(ROOT / "02_data" / "processed" / "dictations_clean.csv")
    mos = read_csv(ROOT / "02_data" / "processed" / "ratings_clean.csv")

    def listener(rows, s, side, key):
        v = [float(r[key]) for r in rows if r["system"] == s and r["side"] == side]
        return float(np.mean(v)) if v else None

    t1 = []
    for n, r in an["ladder"].items():
        ci = r.get("seed_ci_school") or {}
        t1.append({"voice": n, "rung": r["rung"], "machine_cer_school": fmt(r.get("machine_cer_school")),
                   "seed_ci_school": f"{fmt(ci.get('low'))} to {fmt(ci.get('high'))}" if ci.get("low") is not None else "",
                   "machine_cer_bible": fmt(r.get("machine_cer_bible")),
                   "rel_human_school": fmt(r.get("machine_cer_rel_human_school")),
                   "listener_cer_school": fmt(listener(dic, n, "school", "cer")),
                   "mos_school": fmt(listener(mos, n, "school", "score"), 2),
                   "strongest_fair_rung": "yes" if n == an["strongest_fair_rung"] else ""})
    save(cfg, "table1_ladder", "Table 1. Benchmark ladder on the 40 school test sentences", t1, demo)

    p = an["primary"]
    t2 = [{"quantity": "Domain loss, listener CER points (L5 school minus Bible, relative to human)",
           "estimate": fmt(an["domain_loss"]["listener_cer_points"]),
           "ci95": f"{fmt(an['domain_loss']['ci95'][0])} to {fmt(an['domain_loss']['ci95'][1])}", "p": fmt(an["domain_loss"]["p_welch"], 4)},
          {"quantity": "Recovery at 140 school sentences, listener CER points (L5 minus main)",
           "estimate": fmt(an["recovery"]["points"]), "ci95": "", "p": ""},
          {"quantity": "Share of the domain loss recovered", "estimate": fmt(an["recovery"]["share_of_domain_loss"], 2), "ci95": "", "p": ""},
          {"quantity": f"Primary: main minus {p['comparator']}, listener CER (n = {p['n_sentences']} sentences)",
           "estimate": fmt(p["diff_main_minus_comparator"]), "ci95": f"{fmt(p['ci95'][0])} to {fmt(p['ci95'][1])}",
           "p": fmt(p["p_wilcoxon"], 4)},
          {"quantity": f"TOST at +-{an['margins']['cer_points']} points (90% CI)", "estimate": fmt(p["tost"]["mean"]),
           "ci95": f"{fmt(p['tost']['ci_low'])} to {fmt(p['tost']['ci_high'])}", "p": fmt(p["tost"]["p_tost"], 4)},
          {"quantity": "Pre-committed outcome class", "estimate": p["outcome"], "ci95": "", "p": ""}]
    for fam, res in an["families"].items():
        for r in res:
            label = "domain loss (L5 school vs Bible, relative to human)" if r["versus"] == "domain_loss" else f"main vs {r['versus']}"
            t2.append({"quantity": f"Family {fam}: {label}", "estimate": fmt(r.get("diff_b_minus_a")),
                       "ci95": f"{fmt(r['ci95'][0])} to {fmt(r['ci95'][1])}" if "ci95" in r else "",
                       "p": f"raw {fmt(r['p_raw'], 4)}, Holm {fmt(r['p_holm'], 4)}"})
    save(cfg, "table2_loss_recovery", "Table 2. Domain loss, recovery and test families", t2, demo)

    rb = an["rebuild"]
    t3 = [{"check": "Mean MCD, released voice, stripped input (dB)", "value": fmt(rb["mean_mcd_primary"], 2),
           "rule": f"reported {rb['reported']} +- {rb['tolerance']}", "result": "close enough" if rb["close_enough"] else "outside tolerance"}]
    if "spelling_test_L4" in an:
        s = an["spelling_test_L4"]
        t3.append({"check": "Spelling test: L4 full minus stripped input, machine CER points", "value": fmt(s["diff_b_minus_a"]),
                   "rule": "paired Wilcoxon", "result": f"p = {fmt(s['p_raw'], 4)}"})
    save(cfg, "table3_rebuild_spelling", "Table 3. Rebuild check and spelling test", t3, demo)

    t4 = []
    for k, v in sorted(an["device"].items()):
        s, prec, th = k.split("|")
        ship = an["int8_rule"].get(s, {}).get("ship_int8", "") if prec == "int8" else ""
        t4.append({"voice": s, "precision": prec, "threads": th, "rtf_mean": fmt(v["rtf_mean"], 3), "rtf_p95": fmt(v["rtf_p95"], 3),
                   "latency_s": fmt(v["latency_mean"], 2), "peak_mem_mb": fmt(v["peak_mem_mb"], 0), "max_temp_c": fmt(v["max_temp_c"]),
                   "meets_rtf_limit": v["meets_rtf"], "int8_rule_pass": ship})
    save(cfg, "table4_device_cost", "Table 4. Cost per sentence on the Raspberry Pi 5 (warm-up runs excluded)", t4, demo)
    done("Tables 1 to 4 written to 06_results/tables", "python 04_src/13_figures.py")


if __name__ == "__main__":
    main()
