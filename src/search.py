"""Worker functions for parallel training (must live in an importable module
so that Windows 'spawn' processes can find them)."""
import json

from .data import load_elliptic, prepare_splits
from .evaluation import compute_metrics, tune_threshold
from .models import describe
from .training import fit_mlp, fit_rf, limit_threads

_DATA = None


def init_worker(n_features=None, scaler_kind="standard"):
    """Runs once per worker process: 1 torch thread, load data into memory.

    n_features : keep only the first n feature columns (93 = local features
                 only). Both scalers work column by column, so slicing after
                 scaling equals scaling the subset.
    scaler_kind: 'standard' or 'quantile' (see data.make_scaler).
    """
    global _DATA
    limit_threads(1)
    _DATA, _ = prepare_splits(load_elliptic(), scaler_kind)
    if n_features is not None:
        for part in _DATA.values():
            part.X = part.X[:, :n_features]


def cfg_to_json(cfg: dict) -> str:
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(cfg.items())})


def cfg_from_json(s: str) -> dict:
    d = json.loads(s)
    if "units" in d:
        d["units"] = tuple(d["units"])
    return d


def _val_scores(predict):
    va = _DATA["val"]
    p = predict(va.X)
    thr = tune_threshold(va.y, p)
    m = compute_metrics(va.y, p, thr)
    return {"val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"],
            "val_f1_tuned": m["illicit_f1"], "val_threshold": thr}


def search_job(job: dict) -> dict:
    """job = {family, stage, cfg, seed}  ->  validation scores of one training run."""
    cfg = job["cfg"]
    if job["family"] == "RF":
        predict, hist, info = fit_rf(cfg, _DATA, job["seed"])
        label = " | ".join(f"{k}={v}" for k, v in sorted(cfg.items()))
        train_pr = None
    else:
        predict, hist, info = fit_mlp(cfg, _DATA, job["seed"])
        label = describe(cfg)
        train_pr = hist["pr_auc"][info["best_epoch"] - 1]
    return {"family": job["family"], "stage": job["stage"], "config": label,
            "cfg_json": cfg_to_json(cfg), "seed": job["seed"],
            **_val_scores(predict), "train_pr_auc_at_best": train_pr, **info}


def final_job(job: dict) -> dict:
    """job = {model, kind, cfg, seed}  ->  probabilities on val / test / unknown."""
    if job["kind"] == "rf":
        predict, hist, info = fit_rf(job["cfg"], _DATA, job["seed"])
    else:
        predict, hist, info = fit_mlp(job["cfg"], _DATA, job["seed"], name=job["model"])
    return {**job, "p_val": predict(_DATA["val"].X), "p_test": predict(_DATA["test"].X),
            "p_unknown": predict(_DATA["unknown"].X), "history": hist, "info": info}
