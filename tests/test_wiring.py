"""Wiring tests: each claimed component must change the output when removed or perturbed."""
import importlib.util
import json
from pathlib import Path

import numpy as np

import mock
from normalise import apply

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "04_src" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_truth(tmp_path, monkeypatch):
    t = {"cer_points": {"X": {"school": 10, "bible": 5}, "L4_bibletts": {"school": 10, "bible": 5}},
         "noise_level": {"X": 0.1}, "rtf": {"X": 0.5}, "spelling_penalty_points": 6.0, "int8_penalty_points": {"X": 5.0}}
    p = tmp_path / "truth.json"
    p.write_text(json.dumps(t))
    monkeypatch.setattr(mock, "TRUTH", p)


def test_input_variant_changes_text():
    assert apply("Yɛ kɔ", "stripped") != apply("Yɛ kɔ", "full")


def test_int8_and_spelling_change_mock_hearing(tmp_path, monkeypatch):
    write_truth(tmp_path, monkeypatch)
    ref = "onyankopɔn yɛ kɛse " * 5
    a = mock.mock_asr(ref, "X", "school", "full", "fp32", 1)
    b = mock.mock_asr(ref, "X", "school", "full", "int8", 1)
    c = mock.mock_asr(ref, "L4_bibletts", "school", "stripped", "fp32", 1)
    d = mock.mock_asr(ref, "L4_bibletts", "school", "full", "fp32", 1)
    assert a != b and c != d


def test_seed_changes_waveform(tmp_path, monkeypatch):
    write_truth(tmp_path, monkeypatch)
    assert not np.allclose(mock.mock_waveform("abc", "X", 1), mock.mock_waveform("abc", "X", 2))


def test_clip_seed_depends_on_sentence_not_voice():
    """Identical instances: every voice gets the same seed for the same sentence."""
    from common import derived_seed
    s1 = derived_seed(5, "clip", "S001")
    assert s1 == derived_seed(5, "clip", "S001")
    assert s1 != derived_seed(5, "clip", "S002")


def test_eval_sentences_exclude_training():
    syn = load("03_synthesise")
    rows = [{"split": "train", "side": "school"}, {"split": "val", "side": "school"},
            {"split": "test", "side": "bible"}, {"split": "train", "side": "bible"}]
    out = syn.eval_sentences(rows)
    assert all(r["split"] in ("val", "test") for r in out) and len(out) == 2


def test_phase_filter_and_warmup_excluded():
    lad = load("10_ladder")
    cfg = {"results_phases": ["measure"]}
    rows = [{"phase": "alpha"}, {"phase": "beta"}, {"phase": "measure"}]
    assert lad.phase_ok(cfg, rows) == [{"phase": "measure"}]
