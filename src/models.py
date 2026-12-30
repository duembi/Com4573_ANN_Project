"""Model definitions.

All MLPs take the 165 standardised transaction features as input and end in a
single sigmoid unit giving P(illicit). A model is fully described by a config
dict (architecture + training settings), so the proposal models and the
hyper-parameter search use exactly the same code path.

Config keys
-----------
units       tuple of hidden-layer widths, e.g. (256, 128, 64)
dropout     dropout rate after every hidden layer (0 = off)
l2          L2 weight decay on hidden Dense kernels (0 = off)
batchnorm   BatchNorm between Dense and ReLU
lr          Adam learning rate
batch_size  mini-batch size
imbalance   'weighted_bce' (BCE + balanced class weights),
            'bce'          (plain BCE, no re-weighting),
            'focal'        (binary focal loss, gamma = 2, no class weights)
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402
from keras import layers, regularizers  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from . import config as C  # noqa: E402

TRAIN_DEFAULTS = dict(lr=C.LEARNING_RATE, batch_size=C.BATCH_SIZE, imbalance="weighted_bce")

# Configurations exactly as written in the (revised) proposal
MLP_A_CFG = dict(units=(C.MLP_A_UNITS,), dropout=0.0, l2=0.0, batchnorm=False, **TRAIN_DEFAULTS)
MLP_B_CFG = dict(units=C.MLP_B_UNITS, dropout=C.MLP_B_DROPOUT, l2=C.MLP_B_L2,
                 batchnorm=True, **TRAIN_DEFAULTS)

RF_CFG = dict(n_estimators=C.RF_N_ESTIMATORS, max_features="sqrt",
              min_samples_leaf=1, class_weight="balanced")


def build_mlp(n_features: int, cfg: dict, name: str = "MLP") -> keras.Model:
    """165 -> [Dense -> (BatchNorm) -> ReLU -> (Dropout)] x len(units) -> Dense(1, Sigmoid)."""
    inp = keras.Input(shape=(n_features,), name="features")
    x = inp
    reg = regularizers.L2(cfg["l2"]) if cfg["l2"] > 0 else None
    for i, units in enumerate(cfg["units"], start=1):
        x = layers.Dense(units, use_bias=not cfg["batchnorm"],  # bias is redundant before BN
                         kernel_regularizer=reg, name=f"hidden_{i}")(x)
        if cfg["batchnorm"]:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        if cfg["dropout"] > 0:
            x = layers.Dropout(cfg["dropout"], name=f"dropout_{i}")(x)
    out = layers.Dense(1, activation="sigmoid", name="p_illicit")(x)
    return keras.Model(inp, out, name=name.replace("-", "_").replace("*", "_tuned"))


def compile_mlp(model: keras.Model, cfg: dict) -> keras.Model:
    if cfg["imbalance"] == "focal":
        loss = keras.losses.BinaryFocalCrossentropy(gamma=2.0)
    else:
        loss = "binary_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg["lr"]),
                  loss=loss, metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def build_random_forest(seed: int, cfg: dict = RF_CFG) -> RandomForestClassifier:
    return RandomForestClassifier(n_jobs=-1, random_state=seed, **cfg)


def describe(cfg: dict) -> str:
    """Short human-readable label of an MLP config."""
    arch = "-".join(map(str, cfg["units"]))
    parts = [arch]
    if cfg["batchnorm"]:
        parts.append("BN")
    if cfg["dropout"]:
        parts.append(f"do{cfg['dropout']}")
    if cfg["l2"]:
        parts.append(f"L2={cfg['l2']:g}")
    parts += [f"lr={cfg['lr']:g}", f"bs={cfg['batch_size']}", cfg["imbalance"]]
    return " | ".join(parts)
