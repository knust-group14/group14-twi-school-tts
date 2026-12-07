"""Import listener exports and apply the screening rules, consent first.

Run: python 04_src/09_import_ratings.py
Rule 0 (consent): a row stays only if all five required consent boxes (consent1 to consent5) are 'yes'.
  If any of the five columns is missing from the export, the import refuses to run.
  Box 6 (share6) is kept as a sharing flag only. It never removes a row.
Then: attention clips (Panel M) must get score 1, sessions faster than listening.min_session_sec are flagged,
straight-lining (one score for every clip) is flagged, exact duplicate rows are dropped.
Flagged listeners are reported for the supervisor. Their rows are excluded only by the rules above,
never because their answers look inconvenient.
Dictations are scored here by the one scorer (CER and merged CER).
Outputs: 02_data/processed/ratings_clean.csv, dictations_clean.csv, 05_experiments/logs/screening.csv
"""
from collections import defaultdict

from common import ROOT, done, load_config, path, read_csv, write_csv
from scorer import cer

CONSENT = ["consent1", "consent2", "consent3", "consent4", "consent5"]


def consent_filter(rows):
    if rows:
        missing = [c for c in CONSENT if c not in rows[0]]
        if missing:
            raise SystemExit(f"Export lacks required consent columns {missing}. Fix the survey export. Nothing imported.")
    keep = [r for r in rows if all(r[c].strip().lower() == "yes" for c in CONSENT)]
    return keep, len(rows) - len(keep)


def screen(cfg, rows, panel):
    flags = []
    by_l = defaultdict(list)
    for r in rows:
        by_l[r["listener_id"]].append(r)
    bad = set()
    for l, rs in by_l.items():
        if float(rs[0]["session_sec"]) < cfg["listening"]["min_session_sec"]:
            flags.append({"panel": panel, "listener_id": l, "flag": "speeding", "action": "excluded"})
            bad.add(l)
        if panel == "M":
            att = [r for r in rs if r["item_type"] == "attention"]
            if any(int(float(r["score"])) != 1 for r in att):
                flags.append({"panel": panel, "listener_id": l, "flag": "attention check failed", "action": "excluded"})
                bad.add(l)
            scores = {r["score"] for r in rs if r["item_type"] == "test"}
            if len(scores) == 1:
                flags.append({"panel": panel, "listener_id": l, "flag": "straight-lining", "action": "excluded"})
                bad.add(l)
    seen, out = set(), []
    for r in rows:
        key = tuple(sorted(r.items()))
        if key in seen:
            flags.append({"panel": panel, "listener_id": r["listener_id"], "flag": "duplicate row", "action": "dropped"})
            continue
        seen.add(key)
        if r["listener_id"] not in bad:
            out.append(r)
    return out, flags


def main():
    cfg = load_config()
    sents = {r["sentence_id"]: r for r in read_csv(path(cfg, "sentences"))}
    plans = {p: {(r["listener_id"], r["clip_id"], r["item_type"]): r for r in read_csv(ROOT / cfg["paths"]["logs"] / f"plan_panel_{p}.csv")}
             for p in ("d", "m")}
    flags = []
    # Panel M
    m, dropped = consent_filter(read_csv(path(cfg, "ratings_raw")))
    flags.append({"panel": "M", "listener_id": "-", "flag": f"{dropped} rows without all five consents", "action": "dropped"})
    m, f = screen(cfg, m, "M")
    flags += f
    clean_m = []
    for r in m:
        if r["item_type"] != "test":
            continue
        p = plans["m"][(r["listener_id"], r["clip_id"], "test")]
        clean_m.append({"listener_id": r["listener_id"], "clip_id": r["clip_id"], "system": p["system"],
                        "sentence_id": p["sentence_id"], "side": p["side"], "score": int(float(r["score"])),
                        "share6": r.get("share6", "no")})
    # Panel D
    d, dropped = consent_filter(read_csv(path(cfg, "dictations_raw")))
    flags.append({"panel": "D", "listener_id": "-", "flag": f"{dropped} rows without all five consents", "action": "dropped"})
    d, f = screen(cfg, d, "D")
    flags += f
    clean_d = []
    for r in d:
        p = plans["d"][(r["listener_id"], r["clip_id"], "test")]
        ref = sents[p["sentence_id"]]["text_full"]
        clean_d.append({"listener_id": r["listener_id"], "clip_id": r["clip_id"], "system": p["system"],
                        "sentence_id": p["sentence_id"], "side": p["side"], "typed_text": r["typed_text"],
                        "cer": round(cer(ref, r["typed_text"]), 3), "cer_merged": round(cer(ref, r["typed_text"], True), 3),
                        "plays": r.get("plays", ""), "share6": r.get("share6", "no")})
    out = ROOT / "02_data" / "processed"
    write_csv(out / "ratings_clean.csv", clean_m)
    write_csv(out / "dictations_clean.csv", clean_d)
    write_csv(ROOT / cfg["paths"]["logs"] / "screening.csv", flags)
    done(f"Kept {len(clean_m)} ratings and {len(clean_d)} dictations. {len(flags)} screening lines logged",
         "python 04_src/10_ladder.py")


if __name__ == "__main__":
    main()
