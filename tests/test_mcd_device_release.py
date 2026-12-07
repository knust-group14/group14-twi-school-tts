import importlib.util
from pathlib import Path

import numpy as np

from mcd import mcd_dtw
from reader_app import Reader

ROOT = Path(__file__).resolve().parents[1]


def test_mcd_zero_for_identical_and_positive_for_noise():
    sr = 22050
    t = np.arange(int(0.5 * sr)) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert mcd_dtw(x, sr, x, sr) < 1e-6
    y = x + 0.01 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    assert mcd_dtw(y, sr, x, sr) > 1.0


def test_reader_next_and_repeat(tmp_path):
    played = []
    r = Reader(["a.wav", "b.wav"], "alpha", tmp_path / "log.csv", player=played.append)
    assert r.press("repeat") is None            # nothing to repeat before Next
    r.press("next"); r.press("repeat"); r.press("next"); r.press("next")
    assert played == ["a.wav", "a.wav", "b.wav", "b.wav"]
    assert (tmp_path / "log.csv").read_text().count("alpha") == 4


def test_no_email_blocked_file_types_in_repository():
    spec = importlib.util.spec_from_file_location("mr", ROOT / "release" / "make_release.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    skip = (".venv", ".git", "venv")
    bad = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in mr.BLOCKED_EXT
           and not any(part in skip for part in p.relative_to(ROOT).parts)]
    assert not bad, bad


def test_one_scorer_is_used():
    for name in ("06_machine_cer.py", "09_import_ratings.py", "07_rebuild_check.py"):
        src = (ROOT / "04_src" / name).read_text(encoding="utf-8")
        assert "from scorer import" in src and "def cer(" not in src


def test_reader_voice_filter_and_versions(tmp_path, monkeypatch):
    import csv
    import reader_app
    import record_versions
    for n in ["MAIN_school140_int8_t4_full_S002.wav", "MAIN_school140_int8_t4_full_S001.wav", "L5_matched_fp32_t4_full_S001.wav"]:
        (tmp_path / n).write_bytes(b"")
    picked = reader_app.select_clips(tmp_path, "MAIN_school140_int8")
    assert [p.name[-8:] for p in picked] == ["S001.wav", "S002.wav"]
    assert len(reader_app.select_clips(tmp_path)) == 3
    rows = dict(record_versions.collect())
    assert {"board", "os", "kernel", "python", "git_commit", "package:numpy"} <= set(rows)
    assert rows["python"].count(".") == 2


def test_device_forms_present_and_free_of_personal_columns():
    import csv
    t = ROOT / "08_device" / "templates"
    names = sorted(p.name for p in t.glob("A*.csv"))
    assert len(names) == 10
    for p in t.glob("*.csv"):
        head = next(csv.reader(open(p, encoding="utf-8")))
        assert not {"name", "phone", "email", "student_id"} & {h.lower() for h in head}
    dd = list(csv.DictReader(open(t / "A3_data_dictionary.csv", encoding="utf-8")))
    assert all(r["personal_data"] == "no" for r in dd)
