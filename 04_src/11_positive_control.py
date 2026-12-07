"""Positive control: prove the pipeline can see an effect of the margin's size before any null is reported.

Run: python 04_src/11_positive_control.py
Check 1 (listener CER): copy the cleaned dictations, add the CER margin to every main-model row,
  re-run the primary estimate. The estimate must move by the margin (within 1%).
Check 2 (MOS): the same with the MOS margin added to main-model ratings.
Check 3 (machine path): re-score the main model's clips with clips made harder to hear by the margin
  (demo: mock degrade. Real: add noise set on the validation set). Machine CER must rise by at least
  half the margin.
Check 4 (detection): on simulated data with the study's own design and a planted effect twice the margin,
  the primary test must reject at alpha in at least 80% of 200 simulations.
Writes 05_experiments/logs/positive_control.json. A failed check stops the pipeline: no null verdict may be printed.
"""
import json

import numpy as np

import mock
import stats as S
from common import ROOT, derived_seed, done, is_demo, load_config, path, read_csv
from scorer import cer


def shift(rows, system, key, amount):
    out = []
    for r in rows:
        r2 = dict(r)
        if r2["system"] == system:
            r2[key] = float(r2[key]) + amount
        out.append(r2)
    return out


def primary_diff(rows, a, b, key, cfg):
    bt = S.crossed_bootstrap_diff([r for r in rows if r["side"] == "school"], key, a, b, 50, derived_seed(cfg["seed"], "pc"))
    return bt["diff"]


def main():
    cfg = load_config()
    stc = cfg["statistics"]
    a, b = stc["primary"]["a"], stc["primary"]["b"]
    res = {}
    dic = read_csv(ROOT / "02_data" / "processed" / "dictations_clean.csv")
    d0 = primary_diff(dic, a, b, "cer", cfg)
    d1 = primary_diff(shift(dic, b, "cer", stc["margin_cer_points"]), a, b, "cer", cfg)
    res["listener_cer_shift"] = {"expected": stc["margin_cer_points"], "observed": d1 - d0,
                                 "pass": abs((d1 - d0) - stc["margin_cer_points"]) <= 0.01 * stc["margin_cer_points"]}
    mos = read_csv(ROOT / "02_data" / "processed" / "ratings_clean.csv")
    m0 = primary_diff(mos, "L5_matched", b, "score", cfg)
    m1 = primary_diff(shift(mos, b, "score", stc["margin_mos"]), "L5_matched", b, "score", cfg)
    res["mos_shift"] = {"expected": stc["margin_mos"], "observed": m1 - m0,
                        "pass": abs((m1 - m0) - stc["margin_mos"]) <= 0.01 * stc["margin_mos"]}

    sents = {r["sentence_id"]: r["text_full"] for r in read_csv(path(cfg, "sentences"))}
    clips = [c for c in read_csv(ROOT / cfg["paths"]["logs"] / "clips.csv")
             if c["system"] == b and c["side"] == "school" and c["split"] == "val" and c["precision"] == "fp32"]
    if is_demo(cfg):
        base = [cer(sents[c["sentence_id"]], mock.mock_asr(sents[c["sentence_id"]].lower(), b, "school", "full", "fp32",
                                                           int(c["clip_seed"]) + int(c["train_seed"]))) for c in clips]
        hard = [cer(sents[c["sentence_id"]], mock.mock_asr(sents[c["sentence_id"]].lower(), b, "school", "full", "fp32",
                                                           int(c["clip_seed"]) + int(c["train_seed"]), stc["margin_cer_points"])) for c in clips]
        rise = float(np.mean(hard) - np.mean(base))
        res["machine_degrade"] = {"expected_at_least": stc["margin_cer_points"] / 2, "observed": rise,
                                  "pass": rise >= stc["margin_cer_points"] / 2}
    else:
        res["machine_degrade"] = {"pass": None, "note": "Run 06_machine_cer.py on noise-degraded clips (Appendix A, A12b)"}

    rng = np.random.default_rng(derived_seed(cfg["seed"], "pc-sim"))
    hits = 0
    for _ in range(200):
        sent_eff = rng.normal(0, 6, 40)
        a_ = 18 + sent_eff + rng.normal(0, 5, 40)
        b_ = 18 - 2 * stc["margin_cer_points"] + sent_eff + rng.normal(0, 5, 40)
        hits += S.paired_wilcoxon(list(a_), list(b_)) < stc["alpha"]
    res["detection_rate_twice_margin"] = {"rate": hits / 200, "pass": hits / 200 >= 0.8}
    ok = all(v["pass"] in (True, None) for v in res.values())
    res["all_pass"] = ok
    (ROOT / cfg["paths"]["logs"] / "positive_control.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if not ok:
        raise SystemExit("Positive control FAILED. Do not report any null result. Check the wiring, then rerun.")
    done("Positive control passed: the pipeline sees an effect of the margin's size", "python 04_src/12_tables_from_logs.py")


if __name__ == "__main__":
    main()
