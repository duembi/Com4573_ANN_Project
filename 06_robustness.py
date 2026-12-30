"""Step 6 - Robustness to covariate shift: feature set x input scaling x re-tuning.

04_feature_ablation.py showed that the MLPs improve when the drifting
neighbour-aggregated features are removed. This script tests two follow-ups:

  (a) re-tuning on the local features (configs from
      `python 02_tune_mlp.py --features local`  ->  results/tuning_lf/ and
      `python 02_tune_mlp.py --scaler quantile` ->  results/tuning_af_quantile/), and
  (b) a shift-robust input transform: QuantileTransformer to N(0, 1), fitted on
      training data, which clips values outside the training range.

Variants (every one: same split, seeds 0-4, val-tuned threshold)
  AF-z          165 features, z-score,  configs tuned on AF   (= main results)
  LF-z          93 local,     z-score,  configs tuned on AF   (= 04 ablation)
  LF-z-retuned  93 local,     z-score,  configs tuned on LF
  AF-q          165 features, quantile, configs tuned on AF
  AF-q-retuned  165 features, quantile, configs tuned on AF + quantile
  LF-q-retuned  93 local,     quantile, configs tuned on LF

A variant is trained only if its predictions are not stored yet, so the
script can be re-run cheaply; variants whose configs are missing are skipped.

Outputs: tables/robustness_runs.csv, tables/robustness_summary.csv,
         figures/robustness.png, predictions/<model>_<variant>_seed<k>.npz

Run:  python 06_robustness.py
      python 06_robustness.py --variants AF-q --workers 2
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src import config as C
from src import plots
from src.data import load_elliptic, prepare_splits
from sklearn.metrics import precision_recall_curve

from src.evaluation import compute_metrics, per_timestep, tune_threshold
from src.search import cfg_from_json, final_job, init_worker

MODELS = ["MLP-A*", "MLP-B*", "RF*"]
AF_CFGS = C.BEST_CONFIGS_JSON
LF_CFGS = C.RESULTS_DIR / "tuning_lf" / "best_configs.json"
AFQ_CFGS = C.RESULTS_DIR / "tuning_af_quantile" / "best_configs.json"

# name: (n_features, scaler, config file)
VARIANTS = {
    "AF-z": (None, "standard", AF_CFGS),
    "LF-z": (C.N_LOCAL, "standard", AF_CFGS),
    "LF-z-retuned": (C.N_LOCAL, "standard", LF_CFGS),
    "AF-q": (None, "quantile", AF_CFGS),
    "AF-q-retuned": (None, "quantile", AFQ_CFGS),
    "LF-q-retuned": (C.N_LOCAL, "quantile", LF_CFGS),
}
LEGACY = {"AF-z": "", "LF-z": "_LF"}   # file suffixes written by 03 / 04


def pred_path(model, variant, seed):
    tag = model.replace("*", "_tuned")
    suffix = LEGACY.get(variant, f"_{variant}")
    return C.PRED_DIR / f"{tag}{suffix}_seed{seed}.npz"


def load_cfgs(path):
    best = json.load(open(path))
    return {"MLP-A*": ("mlp", cfg_from_json(json.dumps(best["MLP-A*"]))),
            "MLP-B*": ("mlp", cfg_from_json(json.dumps(best["MLP-B*"]))),
            "RF*": ("rf", best["RF*"])}


def train_missing(variant, seeds, workers):
    n_features, scaler, cfg_path = VARIANTS[variant]
    if not cfg_path.exists():
        print(f"[{variant}] skipped: {cfg_path} not found")
        return False
    cfgs = load_cfgs(cfg_path)
    jobs = [{"model": m, "kind": cfgs[m][0], "cfg": cfgs[m][1], "seed": s}
            for m in MODELS for s in seeds if not pred_path(m, variant, s).exists()]
    if not jobs:
        return True
    print(f"[{variant}] training {len(jobs)} runs", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(n_features, scaler)) as pool:
        futures = [pool.submit(final_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            np.savez_compressed(pred_path(r["model"], variant, r["seed"]),
                                p_val=r["p_val"], p_test=r["p_test"])
            print(f"  [{variant}] {i}/{len(jobs)} {r['model']} seed {r['seed']} "
                  f"({r['info']['train_sec']:.0f}s)", flush=True)
    return True


def evaluate(variants, seeds):
    data, _ = prepare_splits(load_elliptic())   # labels / time steps only
    va, te = data["val"], data["test"]
    pre = te.time_step < C.DARK_MARKET_STEP
    rows = []
    for v in variants:
        for m in MODELS:
            for s in seeds:
                p = pred_path(m, v, s)
                if not p.exists():
                    continue
                z = np.load(p)
                thr = tune_threshold(va.y, z["p_val"])
                row = {"variant": v, "model": m, "seed": s, "threshold": thr,
                       "val_pr_auc": compute_metrics(va.y, z["p_val"], thr)["pr_auc"]}
                for period, mask in (("", np.ones_like(pre)), ("_35_42", pre), ("_43_49", ~pre)):
                    met = compute_metrics(te.y[mask], z["p_test"][mask], thr)
                    row.update({f"{k}{period}": met[k] for k in
                                ("pr_auc", "illicit_f1", "illicit_precision", "illicit_recall", "fp", "fn")})
                # DIAGNOSTIC ONLY (uses test labels, never used for any choice): best F1
                # reachable on test with a perfectly chosen threshold. Separates ranking
                # quality from how well the validation threshold transfers to test.
                prec, rec, t = precision_recall_curve(te.y, z["p_test"])
                f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
                row.update(oracle_f1=float(f1.max()), oracle_threshold=float(t[f1.argmax()]))
                rows.append(row)
    return pd.DataFrame(rows), va, te


def per_step_final(va, te, seeds, variant="AF-q-retuned"):
    """Per-time-step illicit F1 of the best robust MLPs vs. the main RF*."""
    rows = []
    for m in MODELS:
        v = "AF-z" if m == "RF*" else variant
        for s in seeds:
            p = pred_path(m, v, s)
            if not p.exists():
                return None
            z = np.load(p)
            st = per_timestep(te.y, z["p_test"], te.time_step, tune_threshold(va.y, z["p_val"]))
            rows.append(st.assign(model=m, seed=s))
    steps = pd.concat(rows, ignore_index=True)
    summ = (steps.groupby(["model", "time_step"], sort=False)["illicit_f1"]
            .agg(f1_mean="mean", f1_std="std").fillna(0).reset_index())
    counts = steps.drop_duplicates("time_step")[["time_step", "n_illicit"]]
    return summ, counts


def main(variants, seeds, workers):
    available = [v for v in variants if train_missing(v, seeds, workers)]
    runs, va, te = evaluate(available, seeds)
    runs.to_csv(C.TABLE_DIR / "robustness_runs.csv", index=False)
    keys = ["val_pr_auc", "pr_auc", "illicit_f1", "illicit_precision", "illicit_recall",
            "pr_auc_35_42", "pr_auc_43_49", "threshold", "oracle_f1", "oracle_threshold"]
    agg = runs.groupby(["model", "variant"], sort=False)[keys].agg(["mean", "std"])
    summary = pd.DataFrame({k: [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[(k, "mean")], agg[(k, "std")])]
                            for k in keys}, index=agg.index).reset_index()
    summary.to_csv(C.TABLE_DIR / "robustness_summary.csv", index=False)
    print("\n=== Robustness variants (test unless noted), mean ± std over seeds ===")
    print(summary.to_string(index=False))
    plots.plot_robustness(runs, [v for v in VARIANTS if v in available])
    ps = per_step_final(va, te, seeds)
    if ps is not None:   # MLPs: 165 features + quantile + re-tuned; RF*: main configuration
        plots.FIG_SUFFIX = "_robust"
        plots.plot_per_timestep(*ps, "threshold=val-tuned")
        plots.FIG_SUFFIX = ""
    print("\nFigures -> results/figures/robustness.png, per_timestep_f1_threshold_val-tuned_robust.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--workers", type=int, default=C.N_WORKERS)
    a = ap.parse_args()
    main(a.variants, a.seeds, a.workers)
