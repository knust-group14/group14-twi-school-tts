"""Synthesise every evaluation clip for every voice, with one fixed seed per sentence.

Run (demo):  python 04_src/03_synthesise.py
Run (real, on the Pi 5):  python 04_src/03_synthesise.py --voices L4_bibletts,MAIN_school140 --precision fp32 --threads 4
Options: --limit N (first N sentences), --dry-run (print one input and stop), --write-audio (keep WAV files).

Rules: the same sentences and the same clip seed for every voice (identical instances, tested in tests/).
Fine-tuned voices are run for each of their 5 training seeds. L4 gets two input variants (stripped and full).
Human readings are not synthesised: their clips come from 02_data/recordings (real) or the mock (demo).
Output: 05_experiments/logs/clips.csv (one row per clip).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import ROOT, derived_seed, done, is_demo, load_config, path, read_csv, write_csv
from normalise import apply
from tts_backends import Voice

FINE_TUNED = ("L5_matched", "MAIN_school140", "MAIN_school35", "MAIN_school14")
INT8_DEMO = ("MAIN_school140", "L5_matched", "L3_mms")


def eval_sentences(rows):
    return [r for r in rows if r["split"] == "test" or (r["side"] == "school" and r["split"] == "val")]


def variants_for(name, spec):
    if name == "L4_bibletts":
        return ["stripped", "full"]
    return [spec.get("input_variant", "full")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default="all")
    ap.add_argument("--precision", default=None, help="fp32 or int8. Default: fp32, plus int8 copies in demo")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-audio", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    sents = eval_sentences(read_csv(path(cfg, "sentences")))
    if a.limit:
        sents = sents[: a.limit]
    lex = {r["source"]: r["respelling"] for r in read_csv(path(cfg, "loanwords"))}
    names = list(cfg["voices"]) if a.voices == "all" else a.voices.split(",")
    clips = []
    for name in names:
        spec = cfg["voices"][name]
        if spec["backend"] == "human" and not is_demo(cfg):
            continue        # real human clips are logged by the recording script in 08_device/record_readings.md
        precisions = [a.precision] if a.precision else (["fp32", "int8"] if (is_demo(cfg) and name in INT8_DEMO) else ["fp32"])
        train_seeds = cfg["finetune"]["seeds"] if name in FINE_TUNED else [0]
        for prec in precisions:
            for ts in train_seeds:
                model_dir = ROOT / "02_data" / "processed" / "models" / f"{name}_seed{ts}" if name in FINE_TUNED else None
                v = Voice(name, spec, cfg["mode"], model_dir=model_dir, precision=prec, threads=a.threads)
                load_sec = v.load()
                for variant in variants_for(name, spec):
                    for r in sents:
                        text = apply(r["text_full"], variant, lex)
                        clip_seed = derived_seed(cfg["seed"], "clip", r["sentence_id"])   # same for every voice
                        if a.dry_run:
                            print(f"{name} [{variant}] seed {clip_seed}: {text}")
                            return
                        cid = f"{name}|{prec}|t{ts}|{variant}|{r['sentence_id']}"
                        wav = (ROOT / cfg["paths"]["clips_dir"] / f"{cid.replace('|', '_')}.wav") if a.write_audio else None
                        audio_sec, synth_sec = v.synth(text, clip_seed, wav)
                        clips.append({"clip_id": cid, "system": name, "rung": spec["rung"], "precision": prec,
                                      "threads": a.threads, "train_seed": ts, "input_variant": variant,
                                      "sentence_id": r["sentence_id"], "side": r["side"], "split": r["split"],
                                      "text_in": text, "clip_seed": clip_seed, "audio_sec": round(audio_sec, 3),
                                      "synth_sec": round(synth_sec, 4), "load_sec": round(load_sec, 3),
                                      "wav": str(wav.relative_to(ROOT)) if wav else "", "phase": cfg["phase"]})
    write_csv(ROOT / cfg["paths"]["logs"] / "clips.csv", clips)
    done(f"{len(clips)} clips logged for {len(names)} voices", "python 04_src/04_finetune_configs.py   (then 05_device_cost.py on the Pi)")


if __name__ == "__main__":
    main()
