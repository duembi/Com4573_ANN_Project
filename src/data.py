"""Loading, merging, temporal splitting and scaling of the Elliptic dataset.

Notes
-----
* The models use only the 165 per-transaction feature columns. The transaction
  graph (edge list) is NOT used: the aggregated features summarise one-hop
  neighbours, but no model learns the graph structure explicitly.
* The time-step column is used only to build the split; it is not a model input.
* The scaler is fitted on labelled training transactions only (no leakage).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from . import config as C

LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}   # 1 = illicit, 0 = licit, -1 = unknown


def load_elliptic(use_cache: bool = True) -> pd.DataFrame:
    """Return one row per transaction: txId, time_step, 165 features, label."""
    if use_cache and C.CACHE_PKL.exists():
        return pd.read_pickle(C.CACHE_PKL)

    feats = pd.read_csv(C.FEATURES_CSV, header=None)
    feats.columns = ["txId", "time_step"] + C.FEATURE_COLS
    feats[C.FEATURE_COLS] = feats[C.FEATURE_COLS].astype("float32")

    classes = pd.read_csv(C.CLASSES_CSV, dtype={"class": str})
    classes["label"] = classes["class"].map(LABEL_MAP).astype("int8")

    df = feats.merge(classes[["txId", "label"]], on="txId",
                     how="left", validate="one_to_one")
    if df["label"].isna().any():
        raise ValueError("Some transactions have no class entry.")

    if use_cache:
        df.to_pickle(C.CACHE_PKL)
    return df


def assign_split(time_step: pd.Series) -> pd.Series:
    """Map each time step to 'train' / 'val' / 'test'."""
    split = pd.Series("test", index=time_step.index)
    split[time_step <= C.VAL_STEPS[1]] = "val"
    split[time_step <= C.TRAIN_STEPS[1]] = "train"
    return split


@dataclass
class SplitData:
    X: np.ndarray          # (n, 165) standardised features
    y: np.ndarray          # 1 illicit / 0 licit / -1 unknown
    time_step: np.ndarray
    tx_id: np.ndarray


def make_scaler(kind: str = "standard"):
    """'standard': z-score (default, used for all main results).
    'quantile': map each feature through its training-set quantiles to N(0, 1).
    Values outside the training range are clipped to the extreme quantiles, so
    a drifting feature cannot push an MLP's input far outside what it saw in
    training (robustness experiment, 06_robustness.py)."""
    if kind == "standard":
        return StandardScaler()
    if kind == "quantile":
        return QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                   subsample=1_000_000, random_state=0)
    raise ValueError(f"unknown scaler {kind!r}")


def prepare_splits(df: pd.DataFrame, scaler_kind: str = "standard"):
    """Return ({'train','val','test','unknown'} -> SplitData, fitted scaler).

    'unknown' holds every unlabelled transaction (all time steps); it is never
    used for training or metrics, only to analyse what the models predict on
    the excluded ~77 % of the data.
    """
    df = df.copy()
    df["split"] = assign_split(df["time_step"])

    labelled = df[df["label"] >= 0]
    train_mask = labelled["split"] == "train"
    scaler = make_scaler(scaler_kind).fit(labelled.loc[train_mask, C.FEATURE_COLS].values)

    def _make(part: pd.DataFrame) -> SplitData:
        return SplitData(
            X=scaler.transform(part[C.FEATURE_COLS].values).astype("float32"),
            y=part["label"].values.astype("int32"),
            time_step=part["time_step"].values.astype("int32"),
            tx_id=part["txId"].values,
        )

    splits = {name: _make(labelled[labelled["split"] == name])
              for name in ("train", "val", "test")}
    splits["unknown"] = _make(df[df["label"] < 0])
    return splits, scaler


def class_weights(y: np.ndarray) -> dict:
    """Balanced class weights n / (2 * n_c), same rule as class_weight='balanced'."""
    n = len(y)
    return {c: n / (2.0 * np.sum(y == c)) for c in (0, 1)}
