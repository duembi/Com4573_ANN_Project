"""Step 3 - Final training and evaluation of all models on the same temporal split.

Models
  proposal set : MLP-A, MLP-B, RandomForest   (configs exactly as in the proposal)
  tuned set    : MLP-A*, MLP-B*, RF*          (best validation configs from 02_tune_mlp.py)

For every model and seed:
  * train on steps 1-29 (labelled only), early-stop on steps 30-34;
  * evaluate at two decision rules: fixed 0.5 and the threshold that maximises
    illicit F1 on validation (the test set never influences any choice);
  * compute per-time-step metrics on the test set (35-49).

Outputs (results/):
  tables/metrics_all_runs.csv         every model x seed x threshold x split
  tables/metrics_summary.csv          mean ± std over seeds  (main results table)
  tables/per_timestep_test.csv        illicit P/R/F1 per test step
  tables/threshold_tradeoff_test.csv  missed illicit vs false alarms (first seed)
  tables/unknown_predictions.csv      predicted illicit share on unlabelled txs
  tables/model_info.csv               parameters, epochs, training time, thresholds
  figures/*.png       figures for the proposal set; *_tuned.png for the tuned set;
                      before_after_tuning.png compares the two
  predictions/*.npz   raw probabilities

Run:  python 03_train_evaluate.py            (all seeds)
      python 03_train_evaluate.py --seeds 0  (quick run)
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config as C
from src import plots
from src.data import load_elliptic, prepare_splits
from src.evaluation import compute_metrics, per_timestep, threshold_sweep, tune_threshold
from src.models import MLP_A_CFG, MLP_B_CFG, RF_CFG, describe
from src.search import cfg_from_json, final_job, init_worker

PROPOSAL = {"MLP-A": ("mlp", MLP_A_CFG), "MLP-B": ("mlp", MLP_B_CFG),
            "RandomForest": ("rf", RF_CFG)}


def load_tuned():
    if not C.BEST_CONFIGS_JSON.exists():
        print("No tuned configs found (run 02_tune_mlp.py) - evaluating proposal models only.")
        return {}
    best = json.load(open(C.BEST_CONFIGS_JSON))
    return {"MLP-A*": ("mlp", cfg_from_json(json.dumps(best["MLP-A*"]))),
            "MLP-B*": ("mlp", cfg_from_json(json.dumps(best["MLP-B*"]))),
            "RF*": ("rf", best["RF*"])}


def fmt(mean, std):
    return f"{mean:.3f} ± {(0.0 if np.isnan(std) else std):.3f}"


def make_figures(names, te, probs, thr, hists, runs, steps, seed0):
    """All evaluation figures for one set of models (seed0 = run used for curves)."""
    plots.plot_learning_curves({n: hists[n] for n in names if n in hists})

    s0 = runs[(runs["seed"] == seed0) & (runs["split"] == "test") & (runs["threshold_rule"] == "0.5")]
    pts = {n: tuple(s0[s0["model"] == n][["illicit_precision", "illicit_recall"]].iloc[0]) for n in names}
    plots.plot_pr_curves(te.y, {n: probs[n]["test"] for n in names}, pts)

    for rule in ("0.5", "val-tuned"):
        cms = {n: confusion_matrix(te.y, (probs[n]["test"] >= (0.5 if rule == "0.5" else thr[n])).astype(int),
                                   labels=[0, 1]) for n in names}
        plots.plot_confusion_matrices(cms, f"threshold={rule}, seed {seed0}")
        st = steps[(steps["threshold_rule"] == rule) & (steps["model"].isin(names))]
        st_sum = (st.groupby(["model", "time_step"], sort=False)["illicit_f1"]
                  .agg(f1_mean="mean", f1_std="std").fillna(0).reset_index())
        counts = st.drop_duplicates("time_step")[["time_step", "n_illicit"]]
        plots.plot_per_timestep(st_sum, counts, f"threshold={rule}")

    plots.plot_threshold_tradeoff({n: threshold_sweep(te.y, probs[n]["test"]) for n in names})


def main(seeds):
    data, _ = prepare_splits(load_elliptic())
    va, te, unk = data["val"], data["test"], data["unknown"]
    models = {**PROPOSAL, **load_tuned()}
    for n, (_, cfg) in models.items():
        print(f"{n:13s}", describe(cfg) if "units" in cfg else cfg)

    jobs = [{"model": n, "kind": k, "cfg": cfg, "seed": s}
            for n, (k, cfg) in models.items() for s in seeds]
    results = []
    with ProcessPoolExecutor(max_workers=C.N_WORKERS, initializer=init_worker) as pool:
        futures = [pool.submit(final_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            results.append(r)
            print(f"  {i}/{len(jobs)} {r['model']} seed {r['seed']} ({r['info']['train_sec']:.0f}s)", flush=True)
    order = {n: i for i, n in enumerate(models)}
    results.sort(key=lambda r: (order[r["model"]], r["seed"]))

    rows, step_rows, info_rows = [], [], []
    probs0, thr0, hist0 = {}, {}, {}
    for r in results:
        name, seed = r["model"], r["seed"]
        p_val, p_test = r["p_val"], r["p_test"]
        thr_tuned = tune_threshold(va.y, p_val)
        info_rows.append({"model": name, "seed": seed, "tuned_threshold": thr_tuned, **r["info"]})
        for rule, thr in (("0.5", C.DEFAULT_THRESHOLD), ("val-tuned", thr_tuned)):
            for split, y, p in (("val", va.y, p_val), ("test", te.y, p_test)):
                rows.append({"model": name, "seed": seed, "threshold_rule": rule,
                             "threshold": thr, "split": split, **compute_metrics(y, p, thr)})
            ps = per_timestep(te.y, p_test, te.time_step, thr)
            step_rows.append(ps.assign(model=name, seed=seed, threshold_rule=rule))
        np.savez_compressed(C.PRED_DIR / f"{name.replace('*', '_tuned')}_seed{seed}.npz",
                            p_val=p_val, p_test=p_test, p_unknown=r["p_unknown"], tuned_threshold=thr_tuned)
        if seed == seeds[0]:
            probs0[name] = {"test": p_test, "unknown": r["p_unknown"]}
            thr0[name] = thr_tuned
            if r["history"] is not None:
                hist0[name] = r["history"]

    # ----------------------------------------------------------- tables
    runs = pd.DataFrame(rows)
    runs.to_csv(C.TABLE_DIR / "metrics_all_runs.csv", index=False)
    pd.DataFrame(info_rows).to_csv(C.TABLE_DIR / "model_info.csv", index=False)
    steps = pd.concat(step_rows, ignore_index=True)
    steps.to_csv(C.TABLE_DIR / "per_timestep_test.csv", index=False)

    # test period split at the reference step 43 (measured, not assumed)
    pre = te.time_step < C.DARK_MARKET_STEP
    pp = []
    for r in results:
        thr = tune_threshold(va.y, r["p_val"])
        for part, m in ((f"35-{C.DARK_MARKET_STEP - 1}", pre), (f"{C.DARK_MARKET_STEP}-49", ~pre)):
            pp.append({"model": r["model"], "seed": r["seed"], "test_steps": part,
                       "n_illicit": int(te.y[m].sum()),
                       **compute_metrics(te.y[m], r["p_test"][m], thr)})
    (pd.DataFrame(pp).groupby(["test_steps", "model"], sort=False)
     [["n_illicit", "pr_auc", "illicit_f1", "illicit_precision", "illicit_recall"]]
     .agg(["mean", "std"]).round(3).to_csv(C.TABLE_DIR / "test_pre_post_step43.csv"))

    keys = ["illicit_precision", "illicit_recall", "illicit_f1", "pr_auc",
            "roc_auc", "macro_f1", "accuracy", "fn", "fp"]
    agg = runs.groupby(["split", "threshold_rule", "model"], sort=False)[keys].agg(["mean", "std"])
    summary = pd.DataFrame({k: [fmt(m, s) for m, s in zip(agg[(k, "mean")], agg[(k, "std")])]
                            for k in keys}, index=agg.index).reset_index()
    summary.to_csv(C.TABLE_DIR / "metrics_summary.csv", index=False)
    print("\n=== TEST SET, mean ± std over seeds", seeds, "===")
    print(summary[summary["split"] == "test"].drop(columns="split").to_string(index=False))

    # ----------------------------------------------------------- figures
    sets = {"": list(PROPOSAL)}
    tuned = [n for n in models if n not in PROPOSAL]
    if tuned:
        sets["_tuned"] = tuned
    for suffix, names in sets.items():
        plots.FIG_SUFFIX = suffix
        make_figures(names, te, probs0, thr0, hist0, runs, steps, seeds[0])
    plots.FIG_SUFFIX = ""

    if tuned:
        t = runs[runs["split"] == "test"]
        pr = t[t["threshold_rule"] == "0.5"].groupby("model")["pr_auc"].agg(["mean", "std"])
        f1 = t[t["threshold_rule"] == "val-tuned"].groupby("model")["illicit_f1"].agg(["mean", "std"])
        ba = pd.concat([pr.add_prefix("pr_auc_"), f1.add_prefix("illicit_f1_")], axis=1).fillna(0)
        plots.plot_before_after(ba)

    # ---------------------------------- predictions on unlabelled transactions
    lab = pd.concat([pd.DataFrame({"time_step": d.time_step, "y": d.y})
                     for d in (data["train"], va, te)])
    observed = lab.groupby("time_step")["y"].mean().rename("observed_illicit_rate_labelled")
    for suffix, names in sets.items():
        plots.FIG_SUFFIX = suffix
        unk_df = pd.concat([
            pd.DataFrame({"time_step": unk.time_step, "pred": probs0[n]["unknown"] >= 0.5})
            .groupby("time_step")["pred"].mean().rename("pred_illicit_rate_unknown")
            .reset_index().assign(model=n) for n in names]).merge(observed.reset_index(), on="time_step")
        unk_df.to_csv(C.TABLE_DIR / f"unknown_predictions{suffix}.csv", index=False)
        plots.plot_unknown_predictions(unk_df)
    plots.FIG_SUFFIX = ""

    print(f"\nTables -> {C.rel(C.TABLE_DIR)}\nFigures -> {C.rel(C.FIG_DIR)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    main(ap.parse_args().seeds)
