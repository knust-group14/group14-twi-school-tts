"""Integrity report for the supervisor: makes fabrication visible.

Run: python 04_src/14_integrity_report.py
Reads the raw panel exports (before screening) and the device log. Reports submissions per day and hour,
session lengths, exact duplicate rows, identical answer patterns across listeners, straight-lining,
attention failures, dictations copied word for word from the reference (too perfect), and device rows
without a phase tag. Output: 06_results/tables/integrity_report.md
"""
from collections import Counter, defaultdict

from common import ROOT, WATERMARK, done, is_demo, load_config, path, read_csv


def main():
    cfg = load_config()
    lines = ["# Integrity report", ""]
    if is_demo(cfg):
        lines += [f"**{WATERMARK}**", ""]
    sents = {r["sentence_id"]: r["text_full"].lower() for r in read_csv(path(cfg, "sentences"))}
    for panel, key in (("M", "ratings_raw"), ("D", "dictations_raw")):
        rows = read_csv(path(cfg, key))
        by_l = defaultdict(list)
        for r in rows:
            by_l[r["listener_id"]].append(r)
        days = Counter(r["started_at"][:10] for r in rows)
        hours = Counter(r["started_at"][11:13] for r in rows)
        secs = sorted(float(v[0]["session_sec"]) for v in by_l.values())
        dup = len(rows) - len({tuple(sorted(r.items())) for r in rows})
        lines += [f"## Panel {panel}", f"- Listeners: {len(by_l)}. Rows: {len(rows)}. Exact duplicate rows: {dup}.",
                  f"- Rows per day: {dict(sorted(days.items()))}", f"- Rows per hour: {dict(sorted(hours.items()))}",
                  f"- Session seconds: min {secs[0]:.0f}, median {secs[len(secs) // 2]:.0f}, max {secs[-1]:.0f}"]
        if panel == "M":
            patt = Counter(tuple(r["score"] for r in sorted(v, key=lambda x: x["clip_id"])) for v in by_l.values())
            same = sum(c for c in patt.values() if c > 1)
            flat = [l for l, v in by_l.items() if len({r["score"] for r in v if r["item_type"] == "test"}) == 1]
            att = [l for l, v in by_l.items() if any(r["item_type"] == "attention" and r["score"] != "1" for r in v)]
            lines += [f"- Listeners sharing an identical answer pattern: {same}", f"- Straight-lining: {flat or 'none'}",
                      f"- Attention failures: {att or 'none'}"]
        else:
            plan = {(r["listener_id"], r["clip_id"]): r["sentence_id"] for r in read_csv(ROOT / cfg["paths"]["logs"] / "plan_panel_d.csv")}
            perfect = sum(1 for r in rows if r["typed_text"].strip().lower() == sents.get(plan.get((r["listener_id"], r["clip_id"])), "#"))
            lines += [f"- Dictations identical to the reference text: {perfect} of {len(rows)} (very high counts need a look)"]
        lines.append("")
    dev = read_csv(ROOT / cfg["paths"]["logs"] / "device.csv")
    no_phase = sum(1 for r in dev if not r.get("phase"))
    lines += ["## Device log", f"- Rows: {len(dev)}. Rows without a phase tag: {no_phase}. Phases: {dict(Counter(r['phase'] for r in dev))}", ""]
    out = ROOT / cfg["paths"]["tables"] / "integrity_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    done("Integrity report written to 06_results/tables/integrity_report.md", "Demo complete. Open 06_results/.")


if __name__ == "__main__":
    main()
