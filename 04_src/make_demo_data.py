"""Make synthetic demo data with the same columns as the real data, plus a hidden truth for the mocks.

Stages:
  python 04_src/make_demo_data.py               sentences, loanwords, Colossians demo verses, hidden truth
  python 04_src/make_demo_data.py --stage ratings   synthetic panel exports, after 08_listening_assign.py

Everything here is SYNTHETIC DEMO DATA - not a result. The sentences are random Twi-like syllables,
not real school text. Delete demo outputs before the real run (see Appendix A).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta

import numpy as np

import mock
from common import ROOT, done, load_config, path, read_csv, seed_all, write_csv, derived_seed

SYLL = ["a", "ba", "bo", "da", "de", "fi", "fo", "ka", "kɔ", "kyɛ", "ma", "mɛ", "na", "nɔ", "pa", "pɛ", "sa", "sɛ",
        "ta", "tɔ", "wa", "wɔ", "ya", "yɛ", "ho", "hwɛ", "nti", "nsu", "dwu", "kwan"]
LOANS = {"computer": "kɔmputa", "science": "saense", "pencil": "pɛnsere", "teacher": "tikya", "football": "bɔɔlo", "radio": "redio"}

TRUTH = {
    "cer_points": {
        "L1_espeak": {"school": 45, "bible": 44}, "L2_human": {"school": 4, "bible": 4},
        "L2b_respell": {"school": 22, "bible": 20}, "L3_mms": {"school": 26, "bible": 18},
        "L4_bibletts": {"school": 30, "bible": 14}, "L5_matched": {"school": 18, "bible": 9},
        "MAIN_school140": {"school": 12, "bible": 11}, "MAIN_school35": {"school": 15, "bible": 12},
        "MAIN_school14": {"school": 17, "bible": 12}, "L6_simba": {"school": 20, "bible": 15},
        "L6_nanotwi": {"school": 16, "bible": 14}, "L6_stabletwi": {"school": 21, "bible": 19},
    },
    "mos": {
        "L2_human": {"school": 4.5, "bible": 4.5}, "L4_bibletts": {"school": 2.6, "bible": 3.1},
        "L5_matched": {"school": 3.2, "bible": 3.9}, "MAIN_school140": {"school": 3.6, "bible": 3.7},
        "L6_simba": {"school": 3.1, "bible": 3.3}, "L6_nanotwi": {"school": 3.4, "bible": 3.5},
    },
    "noise_level": {"L2_human": 0.02, "L4_bibletts": 0.15, "BIBLICA_reader": 0.02},
    "rtf": {"L1_espeak": 0.05, "L2_human": 1.0, "L2b_respell": 0.45, "L3_mms": 0.45, "L4_bibletts": 0.7,
            "L5_matched": 0.45, "MAIN_school140": 0.45, "MAIN_school35": 0.45, "MAIN_school14": 0.45,
            "L6_simba": 0.45, "L6_nanotwi": 0.25, "L6_stabletwi": 0.2},
    "spelling_penalty_points": 6.0,
    "int8_penalty_points": {"MAIN_school140": 1.0, "L5_matched": 1.0, "L3_mms": 1.2},
}


def word(rng):
    return "".join(rng.choice(SYLL, size=rng.integers(1, 4)))


def sentence(rng, n_words, loans=False):
    ws = [word(rng) for _ in range(n_words)]
    if loans:
        ws[rng.integers(len(ws))] = rng.choice(list(LOANS))
    s = " ".join(ws)
    return s[0].upper() + s[1:] + "."


def stage_base(cfg):
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    ss = cfg["sentence_set"]
    k = 0
    for side, spec in (("school", ss["school"]), ("bible", ss["bible"])):
        for split in ("train", "val", "test"):
            for i in range(spec.get(split, 0)):
                k += 1
                n_words = int(rng.integers(8, 16))
                text = sentence(rng, n_words, loans=(side == "school" and rng.random() < 0.4))
                row = {"sentence_id": f"{side[0].upper()}{k:03d}", "side": side, "split": split, "text_full": text,
                       "chars": len(text), "source": "SYNTHETIC DEMO" if side == "school" else "SYNTHETIC DEMO (Ezra slot)"}
                if side == "school" and split == "train":
                    row["in14"] = int(i < 14)
                    row["in35"] = int(i < 35)
                else:
                    row["in14"] = row["in35"] = 0
                rows.append(row)
    # keep the demo honest: regenerate any test sentence that overlaps a training or validation sentence
    from normalise import full as _full
    n = cfg["sentence_set"]["overlap_ngram"]
    lim = cfg["sentence_set"]["overlap_max_share"]
    grams = lambda t: {_full(t)[i:i + n] for i in range(max(0, len(_full(t)) - n + 1))}
    other = [grams(r["text_full"]) for r in rows if r["split"] != "test"]
    for r in rows:
        if r["split"] != "test":
            continue
        for _ in range(200):
            g = grams(r["text_full"])
            if all(len(g & o) / max(1, min(len(g), len(o))) <= lim for o in other):
                break
            r["text_full"] = sentence(rng, int(rng.integers(8, 16)), loans=False)
            r["chars"] = len(r["text_full"])
    write_csv(path(cfg, "sentences"), rows)
    write_csv(path(cfg, "loanwords"), [{"source": s, "respelling": r, "checked_by": "DEMO"} for s, r in LOANS.items()])

    truth_p = ROOT / "02_data" / "interim" / "demo_truth.json"
    truth_p.parent.mkdir(parents=True, exist_ok=True)
    truth_p.write_text(json.dumps(TRUTH, indent=2, ensure_ascii=False), encoding="utf-8")

    # Colossians demo verses with mock reference audio from the corpus reader
    col = []
    ref_dir = ROOT / "02_data" / "interim" / "colossians_ref"
    for i in range(8):
        text = sentence(rng, int(rng.integers(5, 8)))
        vid = f"COL_1_{i + 1}"
        ref = ref_dir / f"{vid}.wav"
        mock.write_wav(ref, mock.mock_waveform(text.lower(), "BIBLICA_reader", derived_seed(cfg["seed"], "ref", vid)))
        col.append({"verse_id": vid, "text_full": text, "ref_wav": str(ref.relative_to(ROOT))})
    p = path(cfg, "colossians")
    p.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in col) + "\n", encoding="utf-8")
    done(f"Demo sentences ({len(rows)}), loanwords, 8 Colossians demo verses and hidden truth written",
         "python 04_src/01_get_data.py")


def stage_ratings(cfg):
    """Synthetic listeners answer from the hidden truth, with listener and sentence effects."""
    rng = np.random.default_rng(derived_seed(cfg["seed"], "ratings"))
    brng = np.random.default_rng(derived_seed(cfg["seed"], "bands"))     # separate stream: background bands never shift the demo numbers
    sents = {r["sentence_id"]: r for r in read_csv(path(cfg, "sentences"))}
    logs = ROOT / cfg["paths"]["logs"]
    t0 = datetime(2027, 3, 15, 9, 0)
    for panel, out_key in (("D", "dictations_raw"), ("M", "ratings_raw")):
        plan = read_csv(logs / f"plan_panel_{panel.lower()}.csv")
        listeners = sorted({r["listener_id"] for r in plan})
        l_eff = {l: rng.normal(0, 0.4 if panel == "M" else 2.5) for l in listeners}
        s_eff = {s: rng.normal(0, 0.3 if panel == "M" else 4.0) for s in sents}
        rows = []
        for li, l in enumerate(listeners):
            start = t0 + timedelta(days=li // 6, hours=li % 6)
            dur = int(rng.normal(1150, 120))
            base = {"listener_id": l, "consent1": "yes", "consent2": "yes", "consent3": "yes", "consent4": "yes",
                    "consent5": "yes", "share6": "yes" if rng.random() < 0.6 else "no",
                    "started_at": start.isoformat(), "session_sec": dur, "age_band": rng.choice(["18-24", "25-34", "35-49"]),
                    "region_band": rng.choice(["Ashanti", "Another region of Ghana"]),
                    "gender_band": brng.choice(["Woman", "Man"]), "twi_reading_band": brng.choice(["Daily", "Weekly", "Monthly"])}
            if li == 3:
                base["consent5"] = "no"                       # demo: a row the consent rule must drop
            if li == 5:
                base["session_sec"] = 200                     # demo: a speeder the screen must flag
            for r in [x for x in plan if x["listener_id"] == l]:
                sid, sysname, side = r["sentence_id"], r["system"], r["side"]
                row = dict(base, clip_id=r["clip_id"], item_type=r["item_type"])
                if panel == "M":
                    if r["item_type"] == "attention":
                        row["score"] = 1 if not (li == 7) else 4      # demo: one listener fails attention
                    else:
                        m = TRUTH["mos"][sysname][side] + l_eff[l] + s_eff[sid] + rng.normal(0, 0.7)
                        row["score"] = int(np.clip(np.round(m), 1, 5))
                else:
                    ref = sents[sid]["text_full"].lower()
                    rate = max(0.0, TRUTH["cer_points"][sysname][side] + l_eff[l] + s_eff[sid] + rng.normal(0, 4))
                    row["typed_text"] = mock.corrupt(ref, rate, derived_seed(cfg["seed"], "dict", l, r["clip_id"]))
                    row["plays"] = int(rng.integers(1, 3))
                rows.append(row)
        write_csv(path(cfg, out_key), rows)
    done("Synthetic Panel D and Panel M exports written (with one consent fail, one speeder, one attention fail)",
         "python 04_src/09_import_ratings.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--stage", default="base", choices=["base", "ratings"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_all(cfg["seed"])
    (stage_base if a.stage == "base" else stage_ratings)(cfg)
