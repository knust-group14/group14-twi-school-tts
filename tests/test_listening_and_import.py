import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "04_src" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_plan_is_sentence_disjoint_and_balanced():
    a = load("08_listening_assign")
    cfg = {"seed": 1}
    spec = {"listeners": 24, "school_clips": 14, "bible_clips": 6, "school_systems": ["H", "L5", "MAIN"], "bible_systems": ["H", "L5"]}
    school = [f"S{i}" for i in range(40)]
    bible = [f"B{i}" for i in range(40)]
    rows = a.plan(cfg, "D", spec, school, bible, {})
    a.check_disjoint(rows)
    counts = Counter(r["system"] for r in rows if r["side"] == "school")
    assert max(counts.values()) - min(counts.values()) <= 24
    assert len({r["sentence_id"] for r in rows if r["side"] == "school"}) == 40


def test_consent_rule_zero():
    imp = load("09_import_ratings")
    ok = {f"consent{i}": "yes" for i in range(1, 6)}
    rows = [dict(ok, share6="no"), dict(ok, consent3="no"), dict(ok, share6="yes")]
    kept, dropped = imp.consent_filter(rows)
    assert len(kept) == 2 and dropped == 1               # box 6 never removes a row
    with pytest.raises(SystemExit):
        imp.consent_filter([{"consent1": "yes", "consent2": "yes"}])   # partial set refused


def test_merge_routes_files_by_panel(tmp_path, monkeypatch):
    lp = load("15_listening_pages")
    (tmp_path / "D01.csv").write_text("listener_id,clip_id,typed_text\nD01,x,abc\n", encoding="utf-8")
    (tmp_path / "M01.csv").write_text("listener_id,clip_id,score\nM01,x,4\n", encoding="utf-8")
    written = {}
    monkeypatch.setattr(lp, "write_csv", lambda p, rows: written.__setitem__(Path(p).name, rows))
    cfg = {"paths": {"dictations_raw": "02_data/listening/panel_d_export.csv", "ratings_raw": "02_data/listening/panel_m_export.csv"}}
    lp.merge(cfg, tmp_path)
    assert written["panel_d_export.csv"][0]["typed_text"] == "abc"
    assert written["panel_m_export.csv"][0]["score"] == "4"


def test_instrument_text_complete_and_matches_config():
    import json, re
    import yaml
    t = json.loads((ROOT / "07_docs" / "instruments" / "listening_page_text.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "03_configs" / "config.yaml").read_text(encoding="utf-8"))
    assert len(t["consent"]) == 6 and t["consent"][5].startswith("Optional")
    assert [o["label"] for o in t["scale"]] == ["Excellent", "Good", "Fair", "Poor", "Bad"]          # ITU-T P.800 ACR
    assert [o["value"] for o in t["scale"]] == [5, 4, 3, 2, 1]
    d, m = cfg["listening"]["panel_d"], cfg["listening"]["panel_m"]
    n_d = d["school_clips"] + d["bible_clips"]
    n_m = m["school_clips"] + m["bible_clips"] + m["attention_clips"] + m["hidden_repeats"]
    assert f"{n_d} short sentences" in t["task"]["D"]["text"]
    assert f"{n_m} short clips" in t["task"]["M"]["text"]
    assert f"{cfg['listening']['calibration_clips']} clips are practice" in " ".join(p["text"] for p in t["information"])
    assert t["task_after"] in {p["id"] for p in t["information"]}
    banned = re.compile(r"\b(however|moreover|furthermore|additionally|consequently|therefore|ultimately|ensure|significant)\b", re.I)
    flat = json.dumps(t, ensure_ascii=False)
    assert ";" not in flat and "—" not in flat and not banned.search(flat)


def test_page_shows_every_instrument_string(tmp_path, monkeypatch):
    import html, json
    lp = load("15_listening_pages")
    t = json.loads(lp.TEXT.read_text(encoding="utf-8"))
    for panel in ("D", "M"):
        info = lp.info_html(t, panel)
        for para in t["information"] + [t["task"][panel]]:
            assert html.escape(para["text"]) in info
        other = "M" if panel == "D" else "D"
        assert html.escape(t["task"][other]["text"]) not in info


def test_real_mode_refuses_draft_wording(tmp_path, monkeypatch):
    lp = load("15_listening_pages")
    draft = tmp_path / "text.json"
    draft.write_text('{"title": "x (CHECK: wording)"}', encoding="utf-8")
    monkeypatch.setattr(lp, "TEXT", draft)
    with pytest.raises(SystemExit):
        lp.load_text({"mode": "real"})
    assert lp.load_text({"mode": "demo"})["title"].startswith("x")


def test_replacement_listener_takes_same_plan(tmp_path, monkeypatch):
    import csv
    lp = load("15_listening_pages")
    logs = tmp_path / "logs"
    logs.mkdir()
    with open(logs / "plan_panel_d.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["listener_id", "clip_id", "item_type"])
        w.writeheader()
        w.writerows([{"listener_id": "D07", "clip_id": "a", "item_type": "test"}, {"listener_id": "D08", "clip_id": "b", "item_type": "test"}])
    monkeypatch.setattr(lp, "ROOT", tmp_path)
    monkeypatch.setattr(lp, "build", lambda cfg: None)
    cfg = {"paths": {"logs": "logs"}}
    lp.replace(cfg, "D07")
    rows = list(csv.DictReader(open(logs / "plan_panel_d.csv", encoding="utf-8")))
    assert [r["clip_id"] for r in rows if r["listener_id"] == "D07R"] == ["a"]
    with pytest.raises(SystemExit):
        lp.replace(cfg, "D07")          # once only
    with pytest.raises(SystemExit):
        lp.replace(cfg, "D99")
