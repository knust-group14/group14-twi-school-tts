"""Check the 380-sentence set before any recording or training.
Run: python 04_src/02_check_sentence_set.py
Rules (from config.yaml sentence_set): set sizes, nested 14 and 35 inside 140, length match between sides,
expected speech length 1 to 14 s, no digits (write numbers as words), and no near-duplicates across sets
(shared character 5-grams). Writes 05_experiments/logs/sentence_checks.csv. Stops with a clear message on failure.
"""
from collections import Counter

from common import ROOT, done, load_config, path, read_csv, write_csv
from mock import mock_duration
from normalise import full


def ngrams(t, n):
    t = full(t)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def check(cfg, rows):
    problems = []
    ss = cfg["sentence_set"]
    count = Counter((r["side"], r["split"]) for r in rows)
    for side in ("school", "bible"):
        for split, n in ss[side].items():
            if split in ("train", "val", "test") and count[(side, split)] != n:
                problems.append(f"{side} {split}: {count[(side, split)]} sentences, expected {n}")
    tr = [r for r in rows if r["side"] == "school" and r["split"] == "train"]
    if sum(int(r["in14"]) for r in tr) != 14 or sum(int(r["in35"]) for r in tr) != 35:
        problems.append("Nested sets must hold exactly 14 and 35 school training sentences")
    if any(int(r["in14"]) and not int(r["in35"]) for r in tr):
        problems.append("Every sentence in the 14-set must also be in the 35-set")
    for r in rows:
        sec = mock_duration(full(r["text_full"]))
        if not (ss["min_speech_sec"] <= sec <= ss["max_speech_sec"]):
            problems.append(f"{r['sentence_id']}: expected speech {sec:.1f} s is outside 1 to 14 s")
        if any(ch.isdigit() for ch in r["text_full"]):
            problems.append(f"{r['sentence_id']}: contains digits. Write numbers as Twi words")
    school = sorted(len(full(r["text_full"])) for r in rows if r["side"] == "school" and r["split"] in ("train", "test"))
    bible = sorted(len(full(r["text_full"])) for r in rows if r["side"] == "bible")
    if school and bible:
        ms, mb = sum(school) / len(school), sum(bible) / len(bible)
        if abs(ms - mb) / ms > ss["length_match_tolerance"]:
            problems.append(f"Mean length differs by more than {ss['length_match_tolerance']:.0%} between sides ({ms:.0f} vs {mb:.0f})")
    n = ss["overlap_ngram"]
    grams = {r["sentence_id"]: ngrams(r["text_full"], n) for r in rows}
    groups = {}
    for r in rows:
        groups.setdefault((r["side"], r["split"]), []).append(r["sentence_id"])
    flagged = []
    test_ids = groups.get(("school", "test"), []) + groups.get(("bible", "test"), [])
    other = [r["sentence_id"] for r in rows if r["split"] != "test"]
    for a in test_ids:
        for b in other:
            ga, gb = grams[a], grams[b]
            share = len(ga & gb) / max(1, min(len(ga), len(gb)))
            if share > ss["overlap_max_share"]:
                flagged.append({"test_sentence": a, "other_sentence": b, "shared_5gram_share": round(share, 3)})
    if flagged:
        write_csv(ROOT / cfg["paths"]["logs"] / "overlap_flags.csv", flagged)
        problems.append(f"{len(flagged)} test sentences overlap a training or validation sentence. See overlap_flags.csv")
    return problems


def main():
    cfg = load_config()
    rows = read_csv(path(cfg, "sentences"))
    problems = check(cfg, rows)
    write_csv(ROOT / cfg["paths"]["logs"] / "sentence_checks.csv",
              [{"check": "all", "status": "PASS" if not problems else "FAIL", "detail": " | ".join(problems) or "none"}])
    if problems:
        print("\n".join("  - " + p for p in problems))
        raise SystemExit("Sentence set failed its checks. Fix the sentences, then run this step again.")
    done(f"Sentence set passed all checks ({len(rows)} sentences)", "python 04_src/03_synthesise.py")


if __name__ == "__main__":
    main()
