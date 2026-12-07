# Scripture-to-School Transfer of Asante Twi VITS Text-to-Speech

Group 14 project repository: speaker-matched adaptation of Asante Twi voices to school text, rated by Ghanaian
listeners, with every voice measured on an offline Raspberry Pi 5.

Read your pack files in order (00 to the last file) before running anything. Then follow Appendix A: Testbed Guide.

## Quick start (demo, no keys, no cost)

```
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python run_demo.py            # or ./run_demo.sh on macOS/Linux
```

Everything the demo makes is **SYNTHETIC DEMO DATA - not a result**. Delete it before the real study:
`python run_demo.py --clean`, then set `mode: real` and the `phase` in `03_configs/config.yaml`.

## Step table

| Step | Script | What it does | Feeds | RQ |
|---|---|---|---|---|
| 0 | `04_src/00_check_env.py` | Checks Python, packages, RAM, disk, GPU, board | - | - |
| 1 | `04_src/01_get_data.py` | Streams OpenSLR 129, keeps transcripts and the Colossians test, runs test T1 | `01_audit/t1_summary.md` | RQ1 |
| 2 | `04_src/02_check_sentence_set.py` | Checks the 380 sentences: sizes, nesting, lengths, digits, overlap | - | - |
| 3 | `04_src/03_synthesise.py` | Speaks every evaluation sentence with every voice, one fixed seed per sentence | `clips.csv` | RQ1, RQ2 |
| 4 | `04_src/04_finetune_configs.py` | Writes the 20 fine-tuning jobs (4 models x 5 seeds) for Colab | `03_configs/finetune/` | RQ1 |
| 5 | `04_src/05_device_cost.py` | Repeated runs on the Pi 5, warm-up discarded, phase-tagged | `device.csv`, Table 4 | RQ2 |
| 6 | `04_src/06_machine_cer.py` | Pinned recogniser transcribes every clip, one scorer scores it | `machine_cer.csv`, Table 1 | RQ1, RQ2 |
| 7 | `04_src/07_rebuild_check.py` | Released BibleTTS voice on Colossians: MCD and the spelling test (T2 to T4) | Table 3 | RQ1 |
| 8 | `04_src/08_listening_assign.py` | Sentence-disjoint plans for Panel D (dictation) and Panel M (opinion scores) | plans | RQ1, RQ2 |
| 8b | `04_src/15_listening_pages.py --build` / `--merge FOLDER` | Offline listening page per listener, then merges saved answers | panel exports | RQ1, RQ2 |
| 9 | `04_src/09_import_ratings.py` | Consent rule first, then attention, speed, straight-lining, duplicates | clean ratings | RQ1, RQ2 |
| 10 | `04_src/10_ladder.py` | Ladder, primary test, families with Holm, TOST, INT8 rule, device cost | `analysis.json` | RQ1, RQ2 |
| 11 | `04_src/11_positive_control.py` | Planted effects of the margin's size must be detected | `positive_control.json` | - |
| 12 | `04_src/12_tables_from_logs.py` | Tables 1 to 4 from the logs | `06_results/tables` | RQ1, RQ2 |
| 13 | `04_src/13_figures.py` | Figure 1 (learning curve), Figure 2 (quality against cost) | `06_results/figures` | RQ1, RQ2 |
| 14 | `04_src/14_integrity_report.py` | Makes fabrication visible for the supervisor | `integrity_report.md` | - |

Shared modules: `common.py` (settings, seeds), `normalise.py` (one text normaliser), `scorer.py` (the one scorer),
`stats.py` (bootstrap, Wilcoxon, TOST, Holm), `mcd.py`, `tts_backends.py` (one voice client), `mock.py` (demo only).

## Instruments (listening study and speaker)

`07_docs/instruments/` holds the Survey Kit (file 06), the listening instrument (file 07), the speaker consent form (file 08),
`listening_page_text.json` (file 07 word for word, read by `15_listening_pages.py`), `survey_items.csv` and `codebook.md`.
Change file 07 and the JSON file together, then run `python -m pytest -q`. In real mode the pages are not built while any
CHECK remains in the JSON file. To replace an excluded listener with the same plan: `python 04_src/15_listening_pages.py --replace D07`.

## Rules

- One settings file: `03_configs/config.yaml`. No script hard-codes a setting.
- Margins (5 CER points, 0.5 MOS), test families and the outcome table are frozen before real data. See `01_audit/falsification_log.md`.
- The 40 school test sentences are never used for tuning, checkpoint choice or the INT8 decision.
- Only rows whose `phase` is in `results_phases` reach any table. Alpha and beta logs never enter results.
- Never commit recordings, listener exports, consent forms, keys or third-party data. `.gitignore` blocks them.
- Never send recordings, ratings or dictations to any AI service. Log every AI-assistant use in `07_docs/AI_USE_LOG.md`.
- Never invent, copy, edit or top up any rating, dictation, recording or device log.

## Data and model licences

| Item | Licence | Where it comes from |
|---|---|---|
| BibleTTS Asante Twi (OpenSLR 129) | CC BY-SA 4.0 | Fetched at run time, never redistributed |
| Released BibleTTS voice (Coqui v0.6.2) | CC BY-SA 4.0 | Fetched at run time, SHA-256 in config |
| facebook/mms-tts-aka and every voice fine-tuned from it | CC-BY-NC 4.0 | Hugging Face |
| UBC-NLP/Simba-TTS-twi-asanti | CC-BY-4.0 | Hugging Face |
| nano-twi | MIT (repository). Model files keep their own licences (VERIFY) | GitHub release v1.0 |
| stable-twi-tts voices | CC-BY-NC 4.0 | GitHub, Hugging Face |
| Team-written school and Ezra sentences | CC BY 4.0 (CHECK with supervisor) | `02_data/text` |
| This code | MIT | This repository |

## Repository visibility

Public while the project is set up, tested and analysed. Private once the results are final and writing starts.
Public again with a Zenodo release when the editor asks or at acceptance.
