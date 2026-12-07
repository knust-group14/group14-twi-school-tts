"""Statistics for the study: crossed bootstrap, paired tests, equivalence (TOST) and Holm.

Every function is tested against textbook values in tests/test_stats.py.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import stats as st


def holm(pvalues: list[float]) -> list[float]:
    """Holm (1979) step-down adjusted p-values, in the original order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def paired_wilcoxon(a: list[float], b: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired values (a - b)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(st.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def tost_paired(diffs: list[float], margin: float, ci: float = 0.90) -> dict:
    """Two one-sided t-tests on paired differences (Schuirmann, 1987. Lakens, 2017).
    Equivalent when both one-sided p-values are below alpha, which matches a (ci) interval inside +-margin."""
    d = np.asarray(diffs, float)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    t_low = (m + margin) / se
    t_up = (m - margin) / se
    p_low = 1 - st.t.cdf(t_low, df)
    p_up = st.t.cdf(t_up, df)
    tcrit = st.t.ppf(1 - (1 - ci) / 2, df)
    lo, hi = m - tcrit * se, m + tcrit * se
    return {"mean": float(m), "ci_low": float(lo), "ci_high": float(hi), "p_tost": float(max(p_low, p_up)),
            "equivalent": bool(lo > -margin and hi < margin)}


def crossed_bootstrap_diff(rows: list[dict], value_key: str, sys_a: str, sys_b: str,
                           reps: int, seed: int, ci: float = 0.95) -> dict:
    """Two-way (listener, sentence) bootstrap of mean(sys_b) - mean(sys_a).
    Listeners and sentences are resampled independently. Each observation is weighted by the product
    of its listener's and its sentence's resample counts."""
    rng = np.random.default_rng(seed)
    obs = [r for r in rows if r["system"] in (sys_a, sys_b)]
    listeners = sorted({r["listener_id"] for r in obs})
    sentences = sorted({r["sentence_id"] for r in obs})
    li = {x: i for i, x in enumerate(listeners)}
    si = {x: i for i, x in enumerate(sentences)}
    L = np.array([li[r["listener_id"]] for r in obs])
    S = np.array([si[r["sentence_id"]] for r in obs])
    V = np.array([float(r[value_key]) for r in obs])
    B = np.array([r["system"] == sys_b for r in obs])

    def stat(wl, ws):
        w = wl[L] * ws[S]
        wa, wb = w[~B], w[B]
        if wa.sum() == 0 or wb.sum() == 0:
            return np.nan
        return (w[B] * V[B]).sum() / wb.sum() - (w[~B] * V[~B]).sum() / wa.sum()

    point = stat(np.ones(len(listeners)), np.ones(len(sentences)))
    boots = []
    for _ in range(reps):
        wl = rng.multinomial(len(listeners), np.ones(len(listeners)) / len(listeners)).astype(float)
        ws = rng.multinomial(len(sentences), np.ones(len(sentences)) / len(sentences)).astype(float)
        boots.append(stat(wl, ws))
    boots = np.array([b for b in boots if not np.isnan(b)])
    a = (1 - ci) / 2
    return {"diff": float(point), "ci_low": float(np.quantile(boots, a)), "ci_high": float(np.quantile(boots, 1 - a)),
            "reps": int(len(boots))}


def paired_by_sentence(rows: list[dict], value_key: str, sys_a: str, sys_b: str):
    """Per-sentence means for two systems on the sentences both have. Returns (ids, a, b)."""
    acc = defaultdict(list)
    for r in rows:
        if r["system"] in (sys_a, sys_b):
            acc[(r["system"], r["sentence_id"])].append(float(r[value_key]))
    ids = sorted({s for (_, s) in acc if (sys_a, s) in acc and (sys_b, s) in acc})
    a = [float(np.mean(acc[(sys_a, s)])) for s in ids]
    b = [float(np.mean(acc[(sys_b, s)])) for s in ids]
    return ids, a, b


def classify_outcome(diff_ci: tuple[float, float], tost: dict, margin: float, better_is_lower: bool) -> str:
    """Pre-committed outcome classes: gain, equivalence, inconclusive, worse.
    diff = main minus comparator. For CER lower is better."""
    lo, hi = diff_ci
    if better_is_lower:
        if hi < 0:
            return "gain"
        if lo > 0:
            return "worse"
    else:
        if lo > 0:
            return "gain"
        if hi < 0:
            return "worse"
    if tost["equivalent"]:
        return "equivalence"
    return "inconclusive"
