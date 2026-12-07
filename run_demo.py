"""Run the whole pipeline on synthetic data. No keys, no downloads, no cost. Works on Windows, macOS and Linux.
Run: python run_demo.py
Everything it makes is SYNTHETIC DEMO DATA - not a result. Delete demo outputs before the real run:
python run_demo.py --clean"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ["04_src/00_check_env.py"],
    ["04_src/make_demo_data.py"],
    ["04_src/01_get_data.py"],
    ["04_src/02_check_sentence_set.py"],
    ["04_src/03_synthesise.py"],
    ["04_src/04_finetune_configs.py"],
    ["04_src/05_device_cost.py", "--limit", "10"],
    ["04_src/06_machine_cer.py"],
    ["04_src/07_rebuild_check.py"],
    ["04_src/08_listening_assign.py"],
    ["04_src/15_listening_pages.py", "--build"],
    ["04_src/make_demo_data.py", "--stage", "ratings"],
    ["04_src/09_import_ratings.py"],
    ["04_src/10_ladder.py"],
    ["04_src/11_positive_control.py"],
    ["04_src/12_tables_from_logs.py"],
    ["04_src/13_figures.py"],
    ["04_src/14_integrity_report.py"],
]
DEMO_OUTPUTS = ["02_data/text/sentences.csv", "02_data/text/loanwords.csv", "02_data/interim", "02_data/raw/bibletts_asante",
                "02_data/processed", "02_data/listening/panel_m_export.csv", "02_data/listening/panel_d_export.csv",
                "03_configs/finetune", "02_data/listening/sessions", "01_audit/t1_summary.md", "01_audit/rebuild_summary.md"]


def clean():
    for rel in DEMO_OUTPUTS:
        p = ROOT / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for d in ("05_experiments/logs", "06_results/tables", "06_results/figures"):
        for f in (ROOT / d).glob("*"):
            if f.name != ".gitkeep":
                f.unlink()
    print("[done] Demo outputs deleted. Set mode: real and phase in 03_configs/config.yaml before the real study.")


def main():
    if "--clean" in sys.argv:
        return clean()
    t0 = time.time()
    for step in STEPS:
        print(f"\n=== {' '.join(step)}")
        r = subprocess.run([sys.executable] + step, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"Step failed: {' '.join(step)}. Read the message above, fix it, then run python run_demo.py again.")
    m, s = divmod(int(time.time() - t0), 60)
    print(f"\n[done] Demo finished in {m:02d}:{s:02d}. Open 06_results/tables and 06_results/figures.")
    print("Remember: SYNTHETIC DEMO DATA - not a result.")


if __name__ == "__main__":
    main()
