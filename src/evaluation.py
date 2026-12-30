"""Metrics focused on the minority (illicit) class."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def compute_metrics(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "illicit_precision": precision_score(y, pred, zero_division=0),
        "illicit_recall": recall_score(y, pred, zero_division=0),
        "illicit_f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, prob),          # threshold-free
        "roc_auc": roc_auc_score(y, prob),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y, pred),                  # reference only
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def tune_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Threshold maximising illicit F1 on the validation set."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def per_timestep(y, prob, time_step, threshold) -> pd.DataFrame:
    """Illicit precision / recall / F1 for every time step."""
    rows = []
    for t in np.unique(time_step):
        m = time_step == t
        yt, pt = y[m], (prob[m] >= threshold).astype(int)
        rows.append({
            "time_step": int(t),
            "n_illicit": int(yt.sum()), "n_licit": int((yt == 0).sum()),
            "illicit_precision": precision_score(yt, pt, zero_division=0),
            "illicit_recall": recall_score(yt, pt, zero_division=0),
            "illicit_f1": f1_score(yt, pt, zero_division=0),
            "fn": int(((pt == 0) & (yt == 1)).sum()),
            "fp": int(((pt == 1) & (yt == 0)).sum()),
        })
    return pd.DataFrame(rows)


def threshold_sweep(y, prob, thresholds=None) -> pd.DataFrame:
    """Missed illicit (FN) vs false alarms (FP) across decision thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.05), 2)
    rows = []
    for t in thresholds:
        m = compute_metrics(y, prob, t)
        rows.append({"threshold": t, "fn_missed_illicit": m["fn"],
                     "fp_false_alarms": m["fp"], "illicit_precision": m["illicit_precision"],
                     "illicit_recall": m["illicit_recall"], "illicit_f1": m["illicit_f1"]})
    return pd.DataFrame(rows)
