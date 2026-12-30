"""Step 1 - Exploratory analysis that answers two revision points:

(R2) Do the validation and test partitions contain enough labelled illicit
     transactions?  -> per-split and per-time-step label counts.
(R3) How representative are the labelled transactions, given that ~77 % are
     unknown and excluded?  -> (a) standardised mean differences of every
     feature between labelled and unknown transactions, and (b) a "domain
     classifier" that tries to tell labelled from unknown transactions. A
     ROC-AUC near 0.5 would mean they are indistinguishable in feature space;
     a high AUC means the labelled subset is a biased sample.

Run:  python 01_eda.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import config as C
from src import plots
from src.data import assign_split, load_elliptic


def main():
    df = load_elliptic()
    df["split"] = assign_split(df["time_step"])
    print(f"Transactions: {len(df):,}   features: {len(C.FEATURE_COLS)}")

    # ----------------------------------------------------------- (R2) counts
    lab = df["label"].map({1: "illicit", 0: "licit", -1: "unknown"})
    per_step = (pd.crosstab(df["time_step"], lab)
                .reindex(columns=["illicit", "licit", "unknown"], fill_value=0)
                .reset_index())
    per_step["split"] = assign_split(per_step["time_step"])
    per_step["illicit_share_labelled"] = per_step["illicit"] / (per_step["illicit"] + per_step["licit"])
    per_step["labelled_share"] = (per_step["illicit"] + per_step["licit"]) / per_step[["illicit", "licit", "unknown"]].sum(axis=1)
    per_step.to_csv(C.TABLE_DIR / "eda_labels_per_timestep.csv", index=False)

    per_split = per_step.groupby("split", sort=False)[["illicit", "licit", "unknown"]].sum()
    per_split = per_split.loc[["train", "val", "test"]]
    per_split.insert(0, "time_steps", [f"{a}-{b}" for a, b in (C.TRAIN_STEPS, C.VAL_STEPS, C.TEST_STEPS)])
    per_split["illicit_share_labelled"] = per_split["illicit"] / (per_split["illicit"] + per_split["licit"])
    per_split["min_illicit_in_a_step"] = per_step.groupby("split")["illicit"].min()
    per_split.to_csv(C.TABLE_DIR / "eda_labels_per_split.csv")
    print("\nLabels per split:\n", per_split.to_string())

    plots.plot_labels_per_timestep(per_step)
    plots.plot_labelled_fraction(per_step)

    # ------------------------------------------- (R3a) standardised mean diff
    X = df[C.FEATURE_COLS].values.astype("float64")
    is_lab = (df["label"] >= 0).values
    m1, m0 = X[is_lab].mean(0), X[~is_lab].mean(0)
    s = np.sqrt((X[is_lab].var(0) + X[~is_lab].var(0)) / 2) + 1e-12
    smd = (m1 - m0) / s
    smd_df = pd.DataFrame({"feature": C.FEATURE_COLS, "smd": smd, "abs_smd": np.abs(smd)}) \
        .sort_values("abs_smd", ascending=False)
    smd_df.to_csv(C.TABLE_DIR / "eda_labelled_vs_unknown_smd.csv", index=False)
    plots.plot_smd_hist(smd)

    # -------------------------------------------- (R3b) domain classifier
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), size=min(60_000, len(df)), replace=False)   # subsample for speed
    clf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=0)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    aucs = cross_val_score(clf, X[idx], is_lab[idx].astype(int), cv=cv, scoring="roc_auc", n_jobs=1)

    rep = pd.DataFrame([
        {"check": "features with |SMD| > 0.1", "value": int((np.abs(smd) > 0.1).sum())},
        {"check": "features with |SMD| > 0.2", "value": int((np.abs(smd) > 0.2).sum())},
        {"check": "median |SMD|", "value": round(float(np.median(np.abs(smd))), 4)},
        {"check": "domain classifier ROC-AUC (labelled vs unknown, 3-fold)",
         "value": f"{aucs.mean():.3f} ± {aucs.std():.3f}"},
    ])
    rep.to_csv(C.TABLE_DIR / "eda_representativeness.csv", index=False)
    print("\nLabelled vs. unknown representativeness:\n", rep.to_string(index=False))
    print("\nTop-10 features by |SMD|:\n", smd_df.head(10).to_string(index=False))
    print(f"\nTables -> {C.rel(C.TABLE_DIR)}\nFigures -> {C.rel(C.FIG_DIR)}")


if __name__ == "__main__":
    main()
