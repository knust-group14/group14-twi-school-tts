"""Machine character error rate: the pinned recogniser transcribes every clip, the one scorer scores it.

Run (demo):  python 04_src/06_machine_cer.py
Run (real, Colab or laptop):  python 04_src/06_machine_cer.py --asr primary     (then --asr sensitivity)
Options: --degrade POINTS (positive control: make clips harder to hear), --limit N.
The recogniser may itself favour Bible-style speech, so tables read every voice relative to the human
reading on the same side (config asr.read_relative_to_human).
Output: 05_experiments/logs/machine_cer.csv
"""
from __future__ import annotations

import argparse

import mock
from common import ROOT, done, is_demo, load_config, path, read_csv, write_csv
from scorer import cer


def recogniser(cfg, which):
    """NOT TESTED HERE: needs transformers and access to the model hub (Colab)."""
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=cfg["asr"][which])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="primary", choices=["primary", "sensitivity"])
    ap.add_argument("--degrade", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="machine_cer.csv")
    a = ap.parse_args()
    cfg = load_config()
    sents = {r["sentence_id"]: r for r in read_csv(path(cfg, "sentences"))}
    clips = read_csv(ROOT / cfg["paths"]["logs"] / "clips.csv")
    if a.limit:
        clips = clips[: a.limit]
    asr = None if is_demo(cfg) else recogniser(cfg, a.asr)
    rows = []
    for c in clips:
        ref = sents[c["sentence_id"]]["text_full"]
        if asr is None:
            hyp = mock.mock_asr(ref.lower(), c["system"], c["side"], c["input_variant"], c["precision"],
                                int(c["clip_seed"]) + int(c["train_seed"]), a.degrade)
        else:
            hyp = asr(str(ROOT / c["wav"]))["text"]
        rows.append({"clip_id": c["clip_id"], "system": c["system"], "precision": c["precision"],
                     "train_seed": c["train_seed"], "input_variant": c["input_variant"], "sentence_id": c["sentence_id"],
                     "side": c["side"], "split": c["split"], "asr": cfg["asr"][a.asr], "hyp": hyp,
                     "cer": round(cer(ref, hyp), 3), "cer_merged": round(cer(ref, hyp, merge_special=True), 3),
                     "phase": c["phase"]})
    write_csv(ROOT / cfg["paths"]["logs"] / a.out, rows)
    done(f"Machine CER for {len(rows)} clips", "python 04_src/07_rebuild_check.py")


if __name__ == "__main__":
    main()
