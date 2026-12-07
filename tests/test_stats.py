import numpy as np
import pytest
from scipy import stats as st

import stats as S


def test_holm_textbook():
    # p = (0.01, 0.04, 0.03, 0.005): sorted 0.005*4, 0.01*3, 0.03*2, 0.04*1 with monotone step-down
    assert S.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_wilcoxon_exact_small_sample():
    a = [10] * 8
    b = [10 - d for d in range(1, 9)]          # all eight differences positive
    assert S.paired_wilcoxon(a, b) == pytest.approx(2 / 256)


def test_tost_matches_manual_t():
    d = np.array([0.5, -0.3, 0.2, 0.1, -0.4, 0.3, 0.0, -0.1, 0.2, -0.2])
    r = S.tost_paired(list(d), margin=1.0)
    se = d.std(ddof=1) / np.sqrt(len(d))
    p_low = 1 - st.t.cdf((d.mean() + 1.0) / se, len(d) - 1)
    p_up = st.t.cdf((d.mean() - 1.0) / se, len(d) - 1)
    assert r["p_tost"] == pytest.approx(max(p_low, p_up))
    assert r["equivalent"] is True
    assert S.tost_paired(list(d), margin=0.05)["equivalent"] is False


def test_crossed_bootstrap_recovers_planted_shift():
    rng = np.random.default_rng(0)
    rows = []
    for l in range(12):
        for s in range(20):
            base = rng.normal(20, 3)
            rows.append({"listener_id": f"L{l}", "sentence_id": f"S{s}", "system": "A", "v": base})
            rows.append({"listener_id": f"L{l}", "sentence_id": f"S{s}", "system": "B", "v": base - 5})
    r = S.crossed_bootstrap_diff(rows, "v", "A", "B", reps=200, seed=1)
    assert r["diff"] == pytest.approx(-5)
    assert r["ci_low"] <= -5 <= r["ci_high"]


def test_outcome_classes():
    eq = {"equivalent": True}
    neq = {"equivalent": False}
    assert S.classify_outcome((-8, -2), neq, 5, True) == "gain"
    assert S.classify_outcome((1, 4), neq, 5, True) == "worse"
    assert S.classify_outcome((-1, 1), eq, 5, True) == "equivalence"
    assert S.classify_outcome((-6, 2), neq, 5, True) == "inconclusive"
