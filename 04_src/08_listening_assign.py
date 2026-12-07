"""Build the listening plans for Panel D (dictation) and Panel M (opinion scores).

Run: python 04_src/08_listening_assign.py
Step 1. For each fine-tuned voice, choose the training seed whose validation machine CER is the median of
        the 5 seeds (rule fixed in advance). Only that seed's clips go to listeners.
Step 2. Sentence-disjoint plan: no listener hears any test sentence twice, in any voice. Voices rotate so
        every voice gets the same number of clips (within one). Order is random per listener.
        Panel M adds 2 attention clips and 2 hidden repeats (a clip played again, to measure listener noise).
        Repeats are the only planned second hearing and never enter the means.
Outputs: 05_experiments/logs/plan_panel_d.csv, plan_panel_m.csv, listener_models.json
"""
import json
from collections import defaultdict
from statistics import median

import numpy as np

from common import ROOT, derived_seed, done, load_config, path, read_csv, write_csv

FINE_TUNED = ("L5_matched", "MAIN_school140")


def choose_seeds(cfg):
    mc = read_csv(ROOT / cfg["paths"]["logs"] / "machine_cer.csv")
    out = {}
    for name in FINE_TUNED:
        by_seed = defaultdict(list)
        for r in mc:
            if r["system"] == name and r["split"] == "val" and r["precision"] == "fp32":
                by_seed[r["train_seed"]].append(float(r["cer"]))
        means = {s: float(np.mean(v)) for s, v in by_seed.items()}
        med = median(means.values())
        out[name] = min(means, key=lambda s: (abs(means[s] - med), s))
    return out


def clip_id(name, sid, seeds):
    variant = "stripped" if name == "L4_bibletts" else "full"
    return f"{name}|fp32|t{seeds.get(name, '0')}|{variant}|{sid}"


def plan(cfg, panel, spec, school_ids, bible_ids, seeds):
    rows = []
    n_l = spec["listeners"]
    for l in range(n_l):
        lid = f"{panel}{l + 1:02d}"
        items = []
        for j in range(spec["school_clips"]):
            sid = school_ids[(l * spec["school_clips"] + j) % len(school_ids)]
            name = spec["school_systems"][(l + j) % len(spec["school_systems"])]
            items.append((clip_id(name, sid, seeds), name, sid, "school", "test"))
        for j in range(spec["bible_clips"]):
            sid = bible_ids[(l * spec["bible_clips"] + j) % len(bible_ids)]
            name = spec["bible_systems"][(l + j) % len(spec["bible_systems"])]
            items.append((clip_id(name, sid, seeds), name, sid, "bible", "test"))
        rng = np.random.default_rng(derived_seed(cfg["seed"], "order", lid))
        order = list(rng.permutation(len(items)))
        items = [items[i] for i in order]
        if panel == "M":
            for k in range(spec.get("hidden_repeats", 0)):
                items.insert(len(items) - 3 * k - 1, (items[k][0], items[k][1], items[k][2], items[k][3], "repeat"))
            for k in range(spec.get("attention_clips", 0)):
                items.insert((k + 1) * len(items) // 3, (f"ATTN{k + 1}", "attention", f"ATTN{k + 1}", "none", "attention"))
        for o, (cid, name, sid, side, itype) in enumerate(items):
            rows.append({"listener_id": lid, "order": o + 1, "clip_id": cid, "system": name, "sentence_id": sid,
                         "side": side, "item_type": itype})
    return rows


def check_disjoint(rows):
    seen = defaultdict(set)
    for r in rows:
        if r["item_type"] == "test":
            assert r["sentence_id"] not in seen[r["listener_id"]], f"{r['listener_id']} hears {r['sentence_id']} twice"
            seen[r["listener_id"]].add(r["sentence_id"])


def main():
    cfg = load_config()
    sents = read_csv(path(cfg, "sentences"))
    school = [r["sentence_id"] for r in sents if r["side"] == "school" and r["split"] == "test"]
    bible = [r["sentence_id"] for r in sents if r["side"] == "bible" and r["split"] == "test"]
    seeds = choose_seeds(cfg)
    lst = cfg["listening"]
    for panel, key in (("D", "panel_d"), ("M", "panel_m")):
        rows = plan(cfg, panel, lst[key], school, bible, seeds)
        check_disjoint(rows)
        write_csv(ROOT / cfg["paths"]["logs"] / f"plan_panel_{panel.lower()}.csv", rows)
    (ROOT / cfg["paths"]["logs"] / "listener_models.json").write_text(json.dumps(seeds, indent=2), encoding="utf-8")
    done(f"Plans written. Listener model seeds: {seeds}",
         "python 04_src/make_demo_data.py --stage ratings   (demo)   or run the sessions   (real)")


if __name__ == "__main__":
    main()
