"""Classification metrics (in %) and the subject-level bootstrap used by analyze.py."""
from __future__ import annotations

import numpy as np


def confusion(y, p, K) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def f1_from_cm(cm):
    """Per-class F1 and the classes present in y_true or y_pred. Works on [..., K, K]."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    present = (cm.sum(-2) + cm.sum(-1)) > 0
    return f1, present


def macro_f1_from_cm(cm):
    """Macro-F1 (%) over classes present in y_true or y_pred (sklearn's default label set)."""
    f1, present = f1_from_cm(cm)
    return 100.0 * (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1)


def classification_metrics(y, p, label_names) -> dict:
    K = len(label_names)
    cm = confusion(y, p, K)
    f1, present = f1_from_cm(cm)
    support = cm.sum(1)
    return {
        "accuracy": 100.0 * float(np.trace(cm)) / max(1, cm.sum()),
        "macro_f1": float(macro_f1_from_cm(cm)),
        "weighted_f1": 100.0 * float((f1 * support).sum() / max(1, support.sum())),
        "per_class_f1": {label_names[k]: (100.0 * float(f1[k]) if present[k] else None) for k in range(K)},
        "support": {label_names[k]: int(support[k]) for k in range(K)},
        "confusion": cm.tolist(),
    }


def paired_bootstrap(pairs, K, n_boot=2000, seed=0, min_subjects=5):
    """Paired bootstrap of the macro-F1 difference A - B (in points), seeds averaged.

    pairs: list over seeds of (y, pred_a, pred_b, subject), aligned on the same test windows.
    Resamples test SUBJECTS (windows of one subject are correlated). With fewer than
    `min_subjects` test subjects a subject bootstrap is meaningless, so it resamples
    windows instead (anti-conservative: CIs too narrow); `method` says which was used.
    """
    S, N = len(pairs), len(pairs[0][0])
    subj = pairs[0][3]
    subjects = np.unique(subj)
    by_subject = len(subjects) >= min_subjects
    KK = K * K

    def onehot(which):  # [N, S*K*K]: per window, its confusion-matrix cell for every seed
        M = np.zeros((N, S * KK), np.float64)
        for s, (y, pa, pb, _) in enumerate(pairs):
            p = pa if which == 0 else pb
            M[np.arange(N), s * KK + np.asarray(y) * K + np.asarray(p)] = 1.0
        return M

    MA, MB = onehot(0), onehot(1)
    if by_subject:
        G = (subj[None, :] == subjects[:, None]).astype(np.float64)  # [U, N]
        MA, MB = G @ MA, G @ MB
    U = MA.shape[0]

    def f1(M):  # [..., S*K*K] -> macro-F1 averaged over seeds
        return macro_f1_from_cm(M.reshape(*M.shape[:-1], S, K, K)).mean(-1)

    obs = float(f1(MA.sum(0)) - f1(MB.sum(0)))
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, U))
    draws = rng.integers(0, U, size=(n_boot, U))
    np.add.at(counts, (np.repeat(np.arange(n_boot), U), draws.ravel()), 1.0)
    deltas = f1(counts @ MA) - f1(counts @ MB)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    if hi - lo < 1e-9:  # degenerate resampling distribution (e.g. a single test subject)
        p = float("nan")
    return {"delta": obs, "ci_low": float(lo), "ci_high": float(hi), "p": float(p),
            "n_subjects": int(len(subjects)), "method": "subjects" if by_subject else "windows"}
