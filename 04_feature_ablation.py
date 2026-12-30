"""Step 4 - Feature ablation: local features only (LF, 93) vs. all features (AF, 165).

Question: how much do the 72 neighbour-aggregated features contribute?
(Same comparison as Weber et al. 2019, "LF" vs "AF".)

* The tuned models (MLP-A*, MLP-B*, RF*) are retrained on the 93 local
  features only, with the same split, configs, seeds and threshold rule.
* AF results are NOT retrained: they are read from results/predictions/
  (written by 03_train_evaluate.py), so AF and LF share seeds 0-4 exactly.

Outputs (results/):
  tables/feature_ablation_runs.csv      every model x features x seed x test period
  tables/feature_ablation_summary.csv   mean ± std over seeds
  figures/feature_ablation.png
  predictions/<model>_LF_seed<k>.npz

Run:  python 04_feature_ablation.py
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src import config as C
from src import plots
from src.data import load_elliptic, prepare_splits
from src.evaluation import compute_metrics, tune_threshold
from src.search import cfg_from_json, final_job, init_worker

MODELS = ["MLP-A*", "MLP-B*", "RF*"]
KEYS = ["pr_auc", "illicit_f1", "illicit_precision", "illicit_recall", "roc_auc", "fn", "fp"]


def pred_path(name, feats, seed):
    tag = name.replace("*", "_tuned") + ("_LF" if feats == "LF" else "")
    return C.PRED_DIR / f"{tag}_seed{seed}.npz"


def evaluate(name, feats, seed, p_val, p_test, va, te):
    thr = tune_threshold(va.y, p_val)
    pre = te.time_step < C.DARK_MARKET_STEP
    rows = []
    for period, m in (("35-49", np.ones_like(pre)), (f"35-{C.DARK_MARKET_STEP - 1}", pre),
                      (f"{C.DARK_MARKET_STEP}-49", ~pre)):
        rows.append({"model": name, "features": feats, "seed": seed, "test_steps": period,
                     "threshold": thr, **compute_metrics(te.y[m], p_test[m], thr)})
    return rows


def main(seeds):
    data, _ = prepare_splits(load_elliptic())
    va, te = data["val"], data["test"]
    best = json.load(open(C.BEST_CONFIGS_JSON))
    cfgs = {"MLP-A*": ("mlp", cfg_from_json(json.dumps(best["MLP-A*"]))),
            "MLP-B*": ("mlp", cfg_from_json(json.dumps(best["MLP-B*"]))),
            "RF*": ("rf", best["RF*"])}

    rows = []
    # AF: reuse stored predictions of the final 165-feature runs
    for name in MODELS:
        for s in seeds:
            z = np.load(pred_path(name, "AF", s))
            rows += evaluate(name, "AF (165)", s, z["p_val"], z["p_test"], va, te)

    # LF: retrain on the first 93 columns (= local features)
    jobs = [{"model": n, "kind": cfgs[n][0], "cfg": cfgs[n][1], "seed": s} for n in MODELS for s in seeds]
    with ProcessPoolExecutor(max_workers=C.N_WORKERS, initializer=init_worker,
                             initargs=(C.N_LOCAL,)) as pool:
        futures = [pool.submit(final_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            print(f"  {i}/{len(jobs)} {r['model']} LF seed {r['seed']} ({r['info']['train_sec']:.0f}s)", flush=True)
            np.savez_compressed(pred_path(r["model"], "LF", r["seed"]), p_val=r["p_val"], p_test=r["p_test"])
            rows += evaluate(r["model"], "LF (93)", r["seed"], r["p_val"], r["p_test"], va, te)

    runs = pd.DataFrame(rows).sort_values(["model", "features", "test_steps", "seed"])
    runs.to_csv(C.TABLE_DIR / "feature_ablation_runs.csv", index=False)
    agg = runs.groupby(["test_steps", "model", "features"], sort=False)[KEYS].agg(["mean", "std"])
    summary = pd.DataFrame({k: [f"{m:.3f} ± {s:.3f}" for m, s in zip(agg[(k, "mean")], agg[(k, "std")])]
                            for k in KEYS}, index=agg.index).reset_index()
    summary.to_csv(C.TABLE_DIR / "feature_ablation_summary.csv", index=False)
    print("\n=== Feature ablation, test set, mean ± std over seeds ===")
    print(summary.to_string(index=False))

    plots.plot_feature_ablation(runs)
    print(f"\nTables -> {C.rel(C.TABLE_DIR)}\nFigure -> {C.rel(C.FIG_DIR / 'feature_ablation.png')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    main(ap.parse_args().seeds)
