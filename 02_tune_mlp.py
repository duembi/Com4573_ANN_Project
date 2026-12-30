"""Step 2 - Staged hyper-parameter search for the MLPs (+ an equal-effort
search for the Random Forest, so the final comparison is fair).

Two MLP families are searched separately, so that "does depth help?" is still
answered after tuning:
    shallow  = exactly 1 hidden layer   -> best config becomes  MLP-A*
    deep     = 2 or more hidden layers  -> best config becomes  MLP-B*

Stages (greedy / coordinate-wise; each stage starts from the previous winner)
    0  proposal   the original MLP-A and MLP-B configs (reference points)
    1  arch       depth and width, no regularisation
    2  reg        dropout x L2 x BatchNorm
    3  train      learning rate x batch size x imbalance handling
                  (weighted BCE / plain BCE / focal loss)
    RF            n_estimators x max_features x min_samples_leaf x class_weight

Selection criterion: mean VALIDATION PR-AUC over SEARCH_SEEDS. The test set is
not touched here.

Every finished run is appended to results/tuning/search_results.csv, so an
interrupted search resumes where it stopped.

Run:  python 02_tune_mlp.py                       (165 features, z-score: main results)
      python 02_tune_mlp.py --features local      (93 local features -> results/tuning_lf/,
                                                    figures -> results/figures/lf/)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from src import config as C
from src import plots
from src.models import MLP_A_CFG, MLP_B_CFG, TRAIN_DEFAULTS
from src.search import cfg_from_json, cfg_to_json, init_worker, search_job

RESULTS_CSV = C.TUNING_DIR / "search_results.csv"

ARCHS = {
    "shallow": [(32,), (64,), (128,), (256,), (512,)],
    "deep": [(64, 32), (128, 64), (256, 128), (256, 128, 64),
             (512, 256, 128), (512, 256, 128, 64)],
}
PROPOSAL = {"shallow": MLP_A_CFG, "deep": MLP_B_CFG}
REG_GRID = dict(dropout=[0.0, 0.2, 0.4], l2=[0.0, 1e-4, 1e-3], batchnorm=[False, True])
TRAIN_GRID = dict(lr=[3e-4, 1e-3, 3e-3], batch_size=[256, 1024],
                  imbalance=["weighted_bce", "bce", "focal"])
RF_GRID = dict(n_estimators=[100, 300], max_features=["sqrt", 0.3, 50],
               min_samples_leaf=[1, 3], class_weight=["balanced", None])


def grid(base: dict, space: dict):
    cfgs = [dict(base)]
    for key, values in space.items():
        cfgs = [{**c, key: v} for c in cfgs for v in values]
    return cfgs


class Search:
    def __init__(self, pool):
        self.pool = pool
        self.df = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
        if len(self.df):
            print(f"Resuming: {len(self.df)} runs already in {RESULTS_CSV.name}")

    def _done(self, family, cj, seed):
        if self.df.empty:
            return False
        return ((self.df["family"] == family) & (self.df["cfg_json"] == cj)
                & (self.df["seed"] == seed)).any()

    def run_stage(self, stage, cfgs_by_family):
        """Train every (family, cfg, seed) not done yet - all families in parallel.
        Returns {family: per-config summary}."""
        jobs = [{"family": fam, "stage": stage, "cfg": c, "seed": s}
                for fam, cfgs in cfgs_by_family.items() for c in cfgs for s in C.SEARCH_SEEDS
                if not self._done(fam, cfg_to_json(c), s)]
        t0 = time.time()
        futures = [self.pool.submit(search_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            row = f.result()
            self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
            self.df.to_csv(RESULTS_CSV, index=False)
            print(f"  [{stage}] {i}/{len(jobs)}  {row['family']:7s} val PR-AUC={row['val_pr_auc']:.3f}  "
                  f"{row['config']}  ({row['train_sec']:.0f}s)", flush=True)
        if jobs:
            print(f"  stage {stage} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        return {fam: self.summary(fam, cfgs, stage) for fam, cfgs in cfgs_by_family.items()}

    def summary(self, family, cfgs, stage):
        keys = {cfg_to_json(c) for c in cfgs}
        sub = self.df[(self.df["family"] == family) & (self.df["cfg_json"].isin(keys))]
        s = (sub.groupby(["cfg_json", "config"])
             .agg(val_pr_auc=("val_pr_auc", "mean"), val_pr_auc_std=("val_pr_auc", "std"),
                  val_pr_auc_min=("val_pr_auc", "min"), val_pr_auc_max=("val_pr_auc", "max"),
                  val_f1_tuned=("val_f1_tuned", "mean"), epochs=("epochs", "mean"),
                  train_sec=("train_sec", "mean"), params=("params", "mean"))
             .reset_index().sort_values("val_pr_auc", ascending=False))
        s.insert(0, "stage", stage)
        s.insert(0, "family", family)
        return s

    @staticmethod
    def best(summary):
        return cfg_from_json(summary.iloc[0]["cfg_json"])


def configure(features: str, scaler: str):
    """Redirect outputs for non-default variants; return worker init args."""
    global RESULTS_CSV
    tag = ""
    if (features, scaler) != ("all", "standard"):
        tag = ("lf" if features == "local" else "af") + ("_quantile" if scaler == "quantile" else "")
    if tag:
        C.TUNING_DIR = C.RESULTS_DIR / f"tuning_{tag}"
        C.BEST_CONFIGS_JSON = C.TUNING_DIR / "best_configs.json"
        C.FIG_DIR = C.FIG_DIR / tag
        for d in (C.TUNING_DIR, C.FIG_DIR):
            d.mkdir(parents=True, exist_ok=True)
    RESULTS_CSV = C.TUNING_DIR / "search_results.csv"
    n_features = C.N_LOCAL if features == "local" else None
    print(f"features={features} scaler={scaler} -> {C.rel(C.TUNING_DIR)}")
    return (n_features, scaler)


def main(init_args=(None, "standard")):
    fams = ("shallow", "deep")
    stage_tables, best = [], {}
    with ProcessPoolExecutor(max_workers=C.N_WORKERS, initializer=init_worker,
                             initargs=init_args) as pool:
        s = Search(pool)
        base = dict(dropout=0.0, l2=0.0, batchnorm=False, **TRAIN_DEFAULTS)
        t0 = s.run_stage("0-proposal", {f: [PROPOSAL[f]] for f in fams})
        t1 = s.run_stage("1-arch", {f: [{**base, "units": a} for a in ARCHS[f]] for f in fams})
        t2 = s.run_stage("2-reg", {f: grid(Search.best(t1[f]), REG_GRID) for f in fams})
        t3 = s.run_stage("3-train", {f: grid(Search.best(t2[f]), TRAIN_GRID) for f in fams})
        for f in fams:
            stage_tables += [t0[f], t1[f], t2[f], t3[f]]
            # final pick = best over ALL stages (the proposal config may still win)
            everything = pd.concat([t0[f], t1[f], t2[f], t3[f]]).sort_values("val_pr_auc", ascending=False)
            best[f] = Search.best(everything)
            print(f"best {f}: {everything.iloc[0]['config']}  "
                  f"val PR-AUC={everything.iloc[0]['val_pr_auc']:.3f} "
                  f"(proposal: {t0[f].iloc[0]['val_pr_auc']:.3f})")

    # RF uses all cores itself, so run its (fast) grid in a single worker
    print("\n=== RANDOM FOREST ===")
    with ProcessPoolExecutor(max_workers=1, initializer=init_worker, initargs=init_args) as pool:
        s.pool = pool
        rf_base = {"n_estimators": C.RF_N_ESTIMATORS, "max_features": "sqrt",
                   "min_samples_leaf": 1, "class_weight": "balanced"}
        r0 = s.run_stage("0-proposal", {"RF": [rf_base]})["RF"]
        r1 = s.run_stage("RF-grid", {"RF": grid({}, RF_GRID)})["RF"]
        stage_tables += [r0, r1]
        best["RF"] = Search.best(pd.concat([r0, r1]).sort_values("val_pr_auc", ascending=False))

    stages = pd.concat(stage_tables, ignore_index=True)
    stages.to_csv(C.TUNING_DIR / "stage_summaries.csv", index=False)

    best_cfgs = {"MLP-A*": best["shallow"], "MLP-B*": best["deep"], "RF*": best["RF"]}
    with open(C.BEST_CONFIGS_JSON, "w") as f:
        json.dump({k: json.loads(cfg_to_json(v)) for k, v in best_cfgs.items()}, f, indent=2)

    # one-line-per-stage overview: how much each stage improved validation PR-AUC
    overview = (stages.sort_values("val_pr_auc", ascending=False)
                .groupby(["family", "stage"], sort=False).head(1)
                .sort_values(["family", "stage"])
                [["family", "stage", "config", "val_pr_auc", "val_pr_auc_std", "val_f1_tuned", "params"]])
    overview.to_csv(C.TUNING_DIR / "best_per_stage.csv", index=False)
    print("\nBest configuration per stage (validation):\n", overview.to_string(index=False))
    print(f"\nSelected configs -> {C.rel(C.BEST_CONFIGS_JSON)}")

    plots.plot_tuning_arch(stages)
    plots.plot_tuning_heatmaps(stages, "2-reg", rows="dropout", cols="l2", panel="batchnorm",
                               fname="tuning_stage2_regularisation.png",
                               title="Stage 2 - regularisation")
    plots.plot_tuning_heatmaps(stages, "3-train", rows="lr", cols="imbalance", panel="batch_size",
                               fname="tuning_stage3_training.png",
                               title="Stage 3 - training settings")
    plots.plot_tuning_progress(stages)
    plots.plot_tuning_rf(stages)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["all", "local"], default="all")
    ap.add_argument("--scaler", choices=["standard", "quantile"], default="standard")
    a = ap.parse_args()
    main(configure(a.features, a.scaler))
