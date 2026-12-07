"""Run the benchmark ladder and the pre-registered statistics. Every number comes from the logs.

Run: python 04_src/10_ladder.py
Reads: clips, machine_cer, device, rebuild logs and the cleaned ratings and dictations.
Uses only rows whose phase is in config results_phases. Never re-tunes anything.
Steps:
 1. Machine CER per voice (seed-level intervals for fine-tuned voices), read relative to the human reading.
 2. Strongest fair rung: the non-human, non-main rung with the lowest VALIDATION machine CER.
 3. Primary test: listener CER, main model vs matched comparator, school side (paired Wilcoxon on
    per-sentence means, two-way bootstrap CI, TOST, outcome class).
 4. Families A (MOS), B (listener CER, with the domain loss) and C (machine CER), Holm within each.
 5. Spelling test (L4 full vs stripped), INT8 rule, device cost, listener-machine agreement.
Output: 05_experiments/logs/analysis.json
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from scipy import stats as st

import stats as S
from common import ROOT, derived_seed, done, is_demo, load_config, read_csv


def phase_ok(cfg, rows):
    return [r for r in rows if r.get("phase", cfg["results_phases"][0]) in cfg["results_phases"]]


def per_sentence(rows, system, side, split="test", key="cer", variant=None, precision="fp32"):
    acc = defaultdict(list)
    for r in rows:
        if r["system"] == system and r["side"] == side and r.get("split", "test") == split \
                and r.get("precision", "fp32") == precision and (variant is None or r.get("input_variant") == variant):
            acc[r["sentence_id"]].append(float(r[key]))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def paired(a: dict, b: dict):
    ids = sorted(set(a) & set(b))
    return ids, [a[i] for i in ids], [b[i] for i in ids]


def seed_interval(rows, system, side, split):
    by = defaultdict(list)
    for r in rows:
        if r["system"] == system and r["side"] == side and r["split"] == split and r["precision"] == "fp32":
            by[r["train_seed"]].append(float(r["cer"]))
    means = [float(np.mean(v)) for v in by.values()]
    if len(means) < 2:
        return {"mean": means[0] if means else None, "low": None, "high": None, "n_seeds": len(means)}
    m, se = float(np.mean(means)), float(np.std(means, ddof=1) / np.sqrt(len(means)))
    t = st.t.ppf(0.975, len(means) - 1)
    return {"mean": m, "low": m - t * se, "high": m + t * se, "n_seeds": len(means)}


def compare(rows_a: dict, rows_b: dict):
    ids, a, b = paired(rows_a, rows_b)
    p = S.paired_wilcoxon(a, b)
    return {"n_sentences": len(ids), "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
            "diff_b_minus_a": float(np.mean(np.array(b) - np.array(a))), "p_raw": p}


def main():
    cfg = load_config()
    stc = cfg["statistics"]
    logs = ROOT / cfg["paths"]["logs"]
    reps = stc["demo_bootstrap_reps"] if is_demo(cfg) else stc["bootstrap_reps"]
    mc = phase_ok(cfg, read_csv(logs / "machine_cer.csv"))
    dev = phase_ok(cfg, read_csv(logs / "device.csv"))
    dic = read_csv(ROOT / "02_data" / "processed" / "dictations_clean.csv")
    mos = read_csv(ROOT / "02_data" / "processed" / "ratings_clean.csv")
    voices = cfg["voices"]
    main_name = stc["primary"]["b"]
    fair_variant = {n: ("stripped" if n == "L4_bibletts" else voices[n].get("input_variant", "full")) for n in voices}
    out = {"demo": is_demo(cfg), "margins": {"cer_points": stc["margin_cer_points"], "mos": stc["margin_mos"]}}

    # 1. machine CER per voice and side
    ladder = {}
    for n in voices:
        row = {"rung": voices[n]["rung"]}
        for side in ("school", "bible"):
            ps = per_sentence(mc, n, side, "test", variant=fair_variant[n])
            if ps:
                row[f"machine_cer_{side}"] = float(np.mean(list(ps.values())))
                row[f"seed_ci_{side}"] = seed_interval([r for r in mc if r["input_variant"] == fair_variant[n]], n, side, "test")
        val = per_sentence(mc, n, "school", "val", variant=fair_variant[n])
        row["machine_cer_val"] = float(np.mean(list(val.values()))) if val else None
        hum = per_sentence(mc, "L2_human", "school", "test")
        if n != "L2_human" and hum and per_sentence(mc, n, "school", "test", variant=fair_variant[n]):
            _, a, b = paired(hum, per_sentence(mc, n, "school", "test", variant=fair_variant[n]))
            row["machine_cer_rel_human_school"] = float(np.mean(np.array(b) - np.array(a)))
        ladder[n] = row
    out["ladder"] = ladder

    # 2. strongest fair rung, chosen on validation only
    cands = {n: r["machine_cer_val"] for n, r in ladder.items()
             if voices[n]["rung"] not in ("MAIN", "CURVE", "L2") and r["machine_cer_val"] is not None}
    out["strongest_fair_rung"] = min(cands, key=cands.get)

    # 3. primary test
    pa = per_sentence(dic, stc["primary"]["a"], "school")
    pb = per_sentence(dic, main_name, "school")
    ids, a, b = paired(pa, pb)
    diffs = list(np.array(b) - np.array(a))                     # main minus comparator, lower is better
    boot = S.crossed_bootstrap_diff([r for r in dic if r["side"] == "school"], "cer", stc["primary"]["a"], main_name,
                                    reps, derived_seed(cfg["seed"], "primary"))
    tost = S.tost_paired(diffs, stc["margin_cer_points"], stc["tost_ci"])
    out["primary"] = {"measure": "listener_cer", "comparator": stc["primary"]["a"], "main": main_name,
                      "n_sentences": len(ids), "mean_comparator": float(np.mean(a)), "mean_main": float(np.mean(b)),
                      "diff_main_minus_comparator": boot["diff"], "ci95": [boot["ci_low"], boot["ci_high"]],
                      "p_wilcoxon": S.paired_wilcoxon(a, b), "tost": tost,
                      "outcome": S.classify_outcome((boot["ci_low"], boot["ci_high"]), tost, stc["margin_cer_points"], True)}

    # 4a. domain loss with the speaker held constant, read relative to the human reading on each side
    def rel(side):
        h = per_sentence(dic, "L2_human", side)
        c = per_sentence(dic, stc["primary"]["a"], side)
        _, x, y = paired(h, c)
        return np.array(y) - np.array(x)
    ds, db = rel("school"), rel("bible")
    rng = np.random.default_rng(derived_seed(cfg["seed"], "domain"))
    bs = [rng.choice(ds, len(ds)).mean() - rng.choice(db, len(db)).mean() for _ in range(reps)]
    dom = float(ds.mean() - db.mean())
    out["domain_loss"] = {"listener_cer_points": dom, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                          "p_welch": float(st.ttest_ind(ds, db, equal_var=False).pvalue)}
    rec = float(np.mean(a) - np.mean(b))
    out["recovery"] = {"points": rec, "share_of_domain_loss": rec / dom if dom > 0 else None}

    # 4b. families with Holm
    fams = {}
    for fname, f in stc["families"].items():
        data = {"mos": mos, "listener_cer": dic, "machine_cer": mc}[f["measure"]]
        key = "score" if f["measure"] == "mos" else "cer"
        res = []
        for vs in f["versus"]:
            ra = per_sentence(data, vs, f["side"], key=key, variant=fair_variant[vs] if f["measure"] == "machine_cer" else None)
            rb = per_sentence(data, f["main"], f["side"], key=key, variant="full" if f["measure"] == "machine_cer" else None)
            if not ra or not rb:
                continue
            c = compare(ra, rb)
            c["versus"] = vs
            if f["measure"] != "machine_cer":
                bt = S.crossed_bootstrap_diff([r for r in data if r["side"] == f["side"]], key, vs, f["main"], reps,
                                              derived_seed(cfg["seed"], fname, vs))
                c["ci95"] = [bt["ci_low"], bt["ci_high"]]
            res.append(c)
        if fname == "B_listener_cer":
            res.append({"versus": "domain_loss", "p_raw": out["domain_loss"]["p_welch"]})
        adj = S.holm([r["p_raw"] for r in res])
        for r, p in zip(res, adj):
            r["p_holm"] = p
        fams[fname] = res
    out["families"] = fams

    # 5a. spelling test on L4 (machine CER, school test)
    full = per_sentence(mc, "L4_bibletts", "school", variant="full")
    strp = per_sentence(mc, "L4_bibletts", "school", variant="stripped")
    if full and strp:
        out["spelling_test_L4"] = compare(strp, full)
    rb = read_csv(logs / "rebuild.csv")
    prim = [float(r["mcd_primary"]) for r in rb if r["variant"] == "stripped"]
    out["rebuild"] = {"mean_mcd_primary": float(np.mean(prim)), "reported": cfg["mcd"]["reported_value_db"],
                      "tolerance": cfg["mcd"]["tolerance_db"],
                      "close_enough": abs(float(np.mean(prim)) - cfg["mcd"]["reported_value_db"]) <= cfg["mcd"]["tolerance_db"]}

    # 5b. INT8 rule on validation sentences
    int8 = {}
    for n in voices:
        f32 = per_sentence(mc, n, "school", "val", precision="fp32", variant=fair_variant[n])
        i8 = per_sentence(mc, n, "school", "val", precision="int8", variant=fair_variant[n])
        if f32 and i8:
            _, x, y = paired(f32, i8)
            t = S.tost_paired(list(np.array(y) - np.array(x)), stc["int8_margin_cer_points"], stc["tost_ci"])
            int8[n] = {"diff_int8_minus_fp32": t["mean"], "ci90": [t["ci_low"], t["ci_high"]], "ship_int8": t["equivalent"]}
    out["int8_rule"] = int8

    # 5c. device cost (warm-up rows never used)
    cost = {}
    for r in dev:
        if r["warmup"] == "1":
            continue
        k = f"{r['system']}|{r['precision']}|{r['threads']}"
        cost.setdefault(k, {"rtf": [], "lat": [], "mem": [], "temp": [], "thr": set()})
        c = cost[k]
        c["rtf"].append(float(r["rtf"]))
        c["lat"].append(float(r["latency_sec"]))
        c["mem"].append(float(r["peak_mem_mb"] or 0))
        c["temp"].append(float(r["soc_temp_c"] or 0))
        c["thr"].add(r["throttled"])
    out["device"] = {k: {"rtf_mean": float(np.mean(v["rtf"])), "rtf_p95": float(np.quantile(v["rtf"], .95)),
                         "latency_mean": float(np.mean(v["lat"])), "peak_mem_mb": float(np.max(v["mem"])),
                         "max_temp_c": float(np.max(v["temp"])), "throttle_flags": sorted(v["thr"]),
                         "meets_rtf": float(np.quantile(v["rtf"], .95)) < cfg["device"]["rtf_limit"]} for k, v in cost.items()}

    # 5d. listener vs machine agreement across core voices (school)
    core = sorted({r["system"] for r in dic})
    lm = [np.mean([float(r["cer"]) for r in dic if r["system"] == s and r["side"] == "school"]) for s in core]
    mm = [ladder[s].get("machine_cer_school") for s in core]
    if all(x is not None for x in mm) and len(core) >= 3:
        out["listener_machine_spearman"] = float(st.spearmanr(lm, mm).statistic)

    (logs / "analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    done(f"Analysis written. Primary outcome class: {out['primary']['outcome']}. Strongest fair rung: {out['strongest_fair_rung']}",
         "python 04_src/11_positive_control.py")


if __name__ == "__main__":
    main()
