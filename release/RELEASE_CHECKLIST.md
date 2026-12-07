# Release checklist

- [ ] `python -m pytest -q` passes
- [ ] `mode: real`, `phase: measure` and `results_phases: [measure]` in the settings file
- [ ] Every table and figure rebuilt from the logs by `12_tables_from_logs.py` and `13_figures.py`
- [ ] `python release/make_release.py --tag vX.Y` passes (no private files, no audio or weights, no blocked file types)
- [ ] Licence line for every included data file (README table)
- [ ] Speaker recordings and fine-tuned voices included only if the speaker ticked release (CC-BY-NC 4.0)
- [ ] Rater-level files only in the restricted archive, box-6 rows only (Tier 2). Never on GitHub
- [ ] README maps every table and figure to its script and log
- [ ] Git tag pushed. Zenodo archive and DOI at acceptance
