"""Rebuild check of the released BibleTTS voice (L4) on the Colossians test (tests T2, T3, T4).

Run (demo):  python 04_src/07_rebuild_check.py
Run (real, Colab):  python 04_src/07_rebuild_check.py --model-dir 02_data/raw/tw_asante_vits/asante-twi
Primary MCD in real runs: pymcd in dtw mode (pip install pymcd), the common Kominek-style implementation.
The numpy version in 04_src/mcd.py is logged beside it and is the fallback (CHECK which one the supervisor fixes).
For each verse: synthesise with stripped input (the fair rung) and full spelling (the spelling test), fixed seed.
Score MCD at the primary setting and the two sensitivity settings (config mcd), and machine CER.
'Close enough' = primary MCD within reported_value_db +- tolerance_db, fixed before this run.
Output: 05_experiments/logs/rebuild.csv and 01_audit/rebuild_summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import mock
from common import ROOT, derived_seed, done, is_demo, load_config, path, write_csv
from mcd import mcd_dtw
from normalise import apply
from scorer import cer
from tts_backends import Voice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="02_data/raw/tw_asante_vits/asante-twi")
    a = ap.parse_args()
    cfg = load_config()
    m = cfg["mcd"]
    verses = [json.loads(l) for l in path(cfg, "colossians").read_text(encoding="utf-8").splitlines() if l.strip()]
    v = Voice("L4_bibletts", cfg["voices"]["L4_bibletts"], cfg["mode"], model_dir=ROOT / a.model_dir)
    v.load()
    rows = []
    out_dir = ROOT / "02_data" / "interim" / "rebuild"
    for vs in verses:
        seed = derived_seed(cfg["seed"], "clip", vs["verse_id"])
        ref_x, ref_sr = mock.read_wav(ROOT / vs["ref_wav"])
        for variant in ("stripped", "full"):
            text = apply(vs["text_full"], variant)
            wav = out_dir / f"{vs['verse_id']}_{variant}.wav"
            if is_demo(cfg):   # demo: the 'voice' is the reference plus noise, more noise for unseen spelling
                rng = np.random.default_rng(seed)
                level = 0.0024 if variant == "stripped" else 0.004
                mock.write_wav(wav, ref_x + level * rng.standard_normal(len(ref_x)).astype(np.float32), ref_sr)
            else:
                v.synth(text, seed, wav)
            x, sr = mock.read_wav(wav)
            row = {"verse_id": vs["verse_id"], "variant": variant, "seed": seed,
                   "mcd_primary": round(mcd_dtw(x, sr, ref_x, ref_sr, **m), 3), "mcd_impl": "numpy-dtw (04_src/mcd.py)"}
            for k, s in enumerate(m["sensitivity"]):
                row[f"mcd_sens{k + 1}"] = round(mcd_dtw(x, sr, ref_x, ref_sr, **{**m, **s}), 3)
            if not is_demo(cfg):
                try:   # cross-check with the widely used pymcd implementation (Kominek-style, dtw mode). CHECK
                    from pymcd.mcd import Calculate_MCD
                    val = round(Calculate_MCD(MCD_mode="dtw").calculate_mcd(str(ROOT / vs["ref_wav"]), str(wav)), 3)
                    row["mcd_numpy"] = row["mcd_primary"]
                    row["mcd_primary"], row["mcd_impl"] = val, "pymcd dtw (primary in real runs)"
                except Exception as e:
                    print(f"  pymcd not available ({e.__class__.__name__}). Primary MCD uses 04_src/mcd.py. Tell your supervisor.")
            hyp = mock.mock_asr(vs["text_full"].lower(), "L4_bibletts", "bible", variant, "fp32", seed) if is_demo(cfg) else ""
            row["machine_cer"] = round(cer(vs["text_full"], hyp), 3) if hyp else ""
            row["phase"] = cfg["phase"]
            rows.append(row)
    write_csv(ROOT / cfg["paths"]["logs"] / "rebuild.csv", rows)
    prim = [r["mcd_primary"] for r in rows if r["variant"] == "stripped"]
    mean = sum(prim) / len(prim)
    ok = abs(mean - m["reported_value_db"]) <= m["tolerance_db"]
    tag = "SYNTHETIC DEMO DATA - not a result. " if is_demo(cfg) else ""
    (ROOT / "01_audit" / "rebuild_summary.md").write_text(
        f"# Rebuild check (T2 to T4)\n\n{tag}Verses: {len(verses)}. Mean primary MCD (stripped input): {mean:.2f} dB. "
        f"Reported: {m['reported_value_db']} dB. Tolerance fixed before the run: +-{m['tolerance_db']} dB. "
        f"Close enough: {'YES' if ok else 'NO'}.\n", encoding="utf-8")
    done(f"Rebuild check on {len(verses)} verses. Mean primary MCD {mean:.2f} dB (close enough: {ok})",
         "python 04_src/08_listening_assign.py")


if __name__ == "__main__":
    main()
