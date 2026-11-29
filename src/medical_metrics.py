"""Clinical, calibration and agreement metrics for Workshop 6.

All functions take integer labels in the fixed order (0 = sustain/negative, 1 = neutral,
2 = change/positive) and, where needed, an (n, 3) matrix of class probabilities.

Clinical vocabulary (one-vs-rest for each class c):
    sensitivity (recall, TPR) = TP / (TP + FN)   "of the true c utterances, how many we catch"
    specificity (TNR)         = TN / (TN + FP)   "of the non-c utterances, how many we leave alone"
    PPV (precision)           = TP / (TP + FP)   "when we flag c, how often we are right"
    NPV                       = TN / (TN + FN)   "when we do not flag c, how often that is right"
PPV and NPV depend on prevalence; sensitivity and specificity do not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, f1_score,
                             roc_auc_score)

CLASS_NAMES = ("sustain", "neutral", "change")


# ------------------------------------------------------------------ agreement
def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa for an (items x categories) matrix of rating counts.

    Every row must sum to the same number of raters n >= 2.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    if not np.allclose(n, n[0]) or n[0] < 2:
        raise ValueError("every item needs the same number (>= 2) of ratings")
    n = n[0]
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = (np.square(counts).sum(axis=1) - n) / (n * (n - 1))
    p_bar, p_e = p_i.mean(), np.square(p_j).sum()
    return float((p_bar - p_e) / (1 - p_e))


def fleiss_kappa_per_category(counts: np.ndarray) -> np.ndarray:
    """Category-wise Fleiss' kappa (agreement on "this category vs the rest")."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)[0]
    m = counts.shape[0]
    p_j = counts.sum(axis=0) / (m * n)
    num = (counts * (n - counts)).sum(axis=0)
    return 1 - num / (m * n * (n - 1) * p_j * (1 - p_j))


# ------------------------------------------------------------------ clinical
def binary_clinical(y_true: np.ndarray, y_flag: np.ndarray) -> dict[str, float]:
    """Sensitivity, specificity, PPV, NPV, F1 and counts for one binary decision."""
    y_true, y_flag = np.asarray(y_true, bool), np.asarray(y_flag, bool)
    tp = int(np.sum(y_true & y_flag))
    fp = int(np.sum(~y_true & y_flag))
    fn = int(np.sum(y_true & ~y_flag))
    tn = int(np.sum(~y_true & ~y_flag))

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    sens, ppv = ratio(tp, tp + fn), ratio(tp, tp + fp)
    return {
        "sensitivity": sens,
        "specificity": ratio(tn, tn + fp),
        "ppv": ppv,
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * sens * ppv, sens + ppv) if tp else 0.0,
        "flag_rate": ratio(tp + fp, tp + fp + tn + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def per_class_clinical(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None) -> pd.DataFrame:
    """One row per class: one-vs-rest clinical metrics, prevalence and (if probabilities) AUCs."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        row = {"class": name, "prevalence": float(np.mean(y_true == c)),
               **binary_clinical(y_true == c, y_pred == c)}
        if proba is not None and 0 < np.sum(y_true == c) < len(y_true):
            row["roc_auc"] = float(roc_auc_score(y_true == c, proba[:, c]))
            row["pr_auc"] = float(average_precision_score(y_true == c, proba[:, c]))
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE: weighted gap between confidence and accuracy over equal-width bins."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == np.asarray(y_true)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict[str, float]:
    """Headline numbers: macro-F1, accuracy, kappa, per-class F1/sensitivity and (if proba) AUC and ECE."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2], zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    clin = per_class_clinical(y_true, y_pred, proba)
    for name in CLASS_NAMES:
        for k in ("f1", "sensitivity", "specificity", "ppv", "npv"):
            out[f"{name}_{k}"] = float(clin.loc[name, k])
    if proba is not None:
        out["macro_roc_auc"] = float(clin["roc_auc"].mean())
        out["macro_pr_auc"] = float(clin["pr_auc"].mean())
        out["ece"] = expected_calibration_error(y_true, proba)
        eps = 1e-12
        out["nll"] = float(-np.mean(np.log(proba[np.arange(len(y_true)), y_true] + eps)))
    return out


# ------------------------------------------------------------------ thresholds
def threshold_sweep(y_true: np.ndarray, scores: np.ndarray, target: int,
                    thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """Flag class ``target`` when its probability >= t, for each threshold t."""
    thresholds = np.linspace(0.02, 0.98, 49) if thresholds is None else thresholds
    y = np.asarray(y_true) == target
    rows = [{"threshold": float(t), **binary_clinical(y, scores >= t)} for t in thresholds]
    return pd.DataFrame(rows)


def operating_points(sweep: pd.DataFrame, min_sensitivity: float = 0.80,
                     min_specificity: float = 0.90) -> pd.DataFrame:
    """Pick clinically meaningful thresholds from a sweep.

    * high-sensitivity: the largest threshold whose sensitivity is still >= ``min_sensitivity``
      (screening: miss few true cases).
    * high-specificity: the smallest threshold whose specificity is >= ``min_specificity``
      (confirmation: few false alarms).
    * Youden: the threshold maximising sensitivity + specificity - 1.
    * best-F1: the threshold maximising F1.
    """
    picks = {}
    ok = sweep[sweep.sensitivity >= min_sensitivity]
    if len(ok):
        picks[f"sensitivity>={min_sensitivity:.2f}"] = ok.iloc[-1]
    ok = sweep[sweep.specificity >= min_specificity]
    if len(ok):
        picks[f"specificity>={min_specificity:.2f}"] = ok.iloc[0]
    youden = sweep.sensitivity + sweep.specificity - 1
    picks["youden"] = sweep.loc[youden.idxmax()]
    picks["best_f1"] = sweep.loc[sweep.f1.idxmax()]
    return pd.DataFrame(picks).T


# ------------------------------------------------------------------ uncertainty
def cluster_bootstrap(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, metric=None,
                      n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling whole groups (transcripts).

    Utterances of one session are correlated, so resampling utterances would give
    intervals that are too narrow.
    """
    metric = metric or (lambda t, p: f1_score(t, p, average="macro", labels=[0, 1, 2], zero_division=0))
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    stats_ = []
    for _ in range(n_boot):
        pick = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        stats_.append(metric(y_true[pick], y_pred[pick]))
    lo, hi = np.percentile(stats_, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, y_pred)), float(lo), float(hi)


def paired_bootstrap_delta(y_true, pred_a, pred_b, groups, metric=None, n_boot: int = 1000,
                           seed: int = 42) -> dict[str, float]:
    """Cluster-bootstrap distribution of metric(a) - metric(b) on the same items."""
    metric = metric or (lambda t, p: f1_score(t, p, average="macro", labels=[0, 1, 2], zero_division=0))
    y_true, pred_a, pred_b, groups = map(np.asarray, (y_true, pred_a, pred_b, groups))
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        pick = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        deltas.append(metric(y_true[pick], pred_a[pick]) - metric(y_true[pick], pred_b[pick]))
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(metric(y_true, pred_a) - metric(y_true, pred_b)), "ci_low": float(lo),
            "ci_high": float(hi), "p_le_0": float(np.mean(deltas <= 0))}


# ------------------------------------------------------------------ subgroups
def subgroup_metrics(frame: pd.DataFrame, group_col: str, y_col: str = "y_true",
                     pred_col: str = "y_pred", min_size: int = 30) -> pd.DataFrame:
    """Macro-F1 and per-class sensitivity for each subgroup with at least ``min_size`` rows."""
    rows = []
    for g, part in frame.groupby(group_col, observed=True):
        if len(part) < min_size:
            continue
        y, p = part[y_col].to_numpy(), part[pred_col].to_numpy()
        clin = per_class_clinical(y, p)
        rows.append({group_col: g, "n": len(part),
                     "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)),
                     **{f"{c}_sensitivity": float(clin.loc[c, "sensitivity"]) for c in CLASS_NAMES},
                     **{f"{c}_prevalence": float(clin.loc[c, "prevalence"]) for c in CLASS_NAMES}})
    return pd.DataFrame(rows).set_index(group_col)
