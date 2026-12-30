"""Shared training routines, used by both the search and the final evaluation."""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import time  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402
from .data import class_weights  # noqa: E402
from .models import build_mlp, build_random_forest, compile_mlp  # noqa: E402


def fit_mlp(cfg: dict, data: dict, seed: int, name: str = "MLP"):
    """Train one MLP with early stopping on validation PR-AUC.

    Returns (predict_fn, history_dict, info_dict).
    """
    tr, va = data["train"], data["val"]
    keras.utils.set_random_seed(seed)
    model = compile_mlp(build_mlp(tr.X.shape[1], cfg, name), cfg)
    stop = keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max",
                                         patience=C.EARLY_STOP_PATIENCE,
                                         restore_best_weights=True)
    cw = class_weights(tr.y) if cfg["imbalance"] == "weighted_bce" else None
    t0 = time.time()
    hist = model.fit(tr.X, tr.y, validation_data=(va.X, va.y),
                     epochs=C.MAX_EPOCHS, batch_size=cfg["batch_size"],
                     class_weight=cw, callbacks=[stop], shuffle=True, verbose=0).history
    info = {"params": model.count_params(), "epochs": len(hist["loss"]),
            "best_epoch": int(np.argmax(hist["val_pr_auc"])) + 1,
            "train_sec": time.time() - t0}
    return (lambda X: model.predict(X, batch_size=8192, verbose=0).ravel()), hist, info


def fit_rf(cfg: dict, data: dict, seed: int):
    tr = data["train"]
    t0 = time.time()
    model = build_random_forest(seed, cfg).fit(tr.X, tr.y)
    info = {"params": sum(e.tree_.node_count for e in model.estimators_),  # = tree nodes
            "epochs": None, "best_epoch": None, "train_sec": time.time() - t0}
    return (lambda X: model.predict_proba(X)[:, 1]), None, info


def limit_threads(n: int = 1):
    """Small MLPs are overhead-bound: 1 thread per process is fastest, so we
    parallelise across processes instead of inside PyTorch."""
    import torch
    torch.set_num_threads(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
