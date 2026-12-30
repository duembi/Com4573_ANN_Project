"""Step 5 - Build the Overleaf folder: LaTeX tables from results/ CSVs + selected figures.

Every number in the report tables comes from results/ (nothing is typed by hand),
so re-running the pipeline and then this script refreshes the report.

Output: overleaf/figures/*.png and overleaf/tables/*.tex
        (main.tex and refs.bib live in overleaf/ and are not overwritten)

Run:  python 05_build_report_assets.py
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.data import load_elliptic, prepare_splits
from src.evaluation import compute_metrics, tune_threshold

import os  # noqa: E402

OUT = Path(os.environ.get("ANN_REPORT_DIR", C.ROOT / "overleaf"))   # override for smoke tests
FIG_OUT, TAB_OUT = OUT / "figures", OUT / "tables"

# source figure name -> name in the report (no dots / special chars for LaTeX)
FIGURES = {
    "eda_labels_per_timestep.png": "eda_labels_per_timestep.png",
    "eda_labelled_fraction.png": "eda_labelled_fraction.png",
    "eda_labelled_vs_unknown_smd.png": "eda_smd.png",
    "tuning_progress.png": "tuning_progress.png",
    "tuning_stage1_architecture.png": "tuning_stage1.png",
    "tuning_stage2_regularisation.png": "tuning_stage2.png",
    "tuning_stage3_training.png": "tuning_stage3.png",
    "tuning_rf_grid.png": "tuning_rf_grid.png",
    "before_after_tuning.png": "before_after_tuning.png",
    "learning_curves_tuned.png": "learning_curves_tuned.png",
    "learning_curves.png": "learning_curves_proposal.png",
    "pr_curves_test_tuned.png": "pr_curves_tuned.png",
    "pr_curves_test.png": "pr_curves_proposal.png",
    "confusion_matrices_threshold_val-tuned_tuned.png": "cm_valtuned_tuned.png",
    "confusion_matrices_threshold_val-tuned.png": "cm_valtuned_proposal.png",
    "confusion_matrices_threshold_0.5_tuned.png": "cm_05_tuned.png",
    "per_timestep_f1_threshold_val-tuned_tuned.png": "per_timestep_valtuned_tuned.png",
    "per_timestep_f1_threshold_val-tuned.png": "per_timestep_valtuned_proposal.png",
    "threshold_tradeoff_test_tuned.png": "threshold_tradeoff_tuned.png",
    "unknown_predicted_illicit_rate_tuned.png": "unknown_predictions_tuned.png",
    "feature_ablation.png": "feature_ablation.png",
    "robustness.png": "robustness.png",
    "per_timestep_f1_threshold_val-tuned_robust.png": "per_timestep_robust.png",
}

VARIANT_TEX = {"AF-z": "165, z-score", "LF-z": "93, z-score", "LF-z-retuned": "93, z-score, re-tuned",
               "AF-q": "165, quantile", "AF-q-retuned": "165, quantile, re-tuned",
               "LF-q-retuned": "93, quantile, re-tuned"}

ORDER = ["MLP-A", "MLP-B", "RandomForest", "MLP-A*", "MLP-B*", "RF*"]
TEX_NAME = {"MLP-A": "MLP-A", "MLP-B": "MLP-B", "RandomForest": "RF",
            "MLP-A*": "MLP-A$^\\ast$", "MLP-B*": "MLP-B$^\\ast$", "RF*": "RF$^\\ast$"}


def pm(mean, std, d=3, bold=False):
    s = f"{mean:.{d}f} $\\pm$ {std:.{d}f}"
    return f"\\textbf{{{mean:.{d}f}}} $\\pm$ {std:.{d}f}" if bold else s


def write(name, body):
    (TAB_OUT / name).write_text(body, encoding="utf-8")
    print("  table", name)


def tabular(colspec, header, rows, midrules=()):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- tables
def table_split():
    d = pd.read_csv(C.TABLE_DIR / "eda_labels_per_split.csv")
    rows = [[r.split.capitalize(), r.time_steps.replace("-", "--"), f"{r.illicit:,}", f"{r.licit:,}",
             f"{r.unknown:,}", f"{100 * r.illicit_share_labelled:.1f}\\%", str(r.min_illicit_in_a_step)]
            for r in d.itertuples()]
    write("split.tex", tabular("llrrrrr", ["Split", "Steps", "Illicit", "Licit", "Unknown",
                                           "Illicit share", "Min.\\ illicit / step"], rows))


def table_tuning():
    d = pd.read_csv(C.TUNING_DIR / "best_per_stage.csv")
    fam = {"shallow": "Shallow", "deep": "Deep", "RF": "RF"}
    stage = {"0-proposal": "0 proposal", "1-arch": "1 architecture", "2-reg": "2 regularisation",
             "3-train": "3 training", "RF-grid": "grid"}
    d["fo"] = d["family"].map({"shallow": 0, "deep": 1, "RF": 2})
    d = d.sort_values(["fo", "stage"])
    rows, rules, prev = [], [], None
    for i, r in enumerate(d.itertuples()):
        if prev is not None and r.family != prev:
            rules.append(i)
        prev = r.family
        cfg = (r.config.replace("class_weight=", "cw=").replace("max_features=", "mf=")
               .replace("min_samples_leaf=", "leaf=").replace("n_estimators=", "trees=")
               .replace("_", "\\_").replace(" | ", ", "))
        rows.append([fam[r.family], stage[r.stage], f"\\footnotesize {cfg}",
                     pm(r.val_pr_auc, r.val_pr_auc_std), f"{int(r.params):,}"])
    write("tuning_best.tex", tabular("llp{6.6cm}cr", ["Family", "Stage", "Best configuration",
                                                       "Val.\\ PR-AUC", "Params"], rows, rules))


def table_main(runs):
    t = runs[runs["split"] == "test"]
    keys = [("illicit_precision", "max"), ("illicit_recall", "max"), ("illicit_f1", "max"),
            ("pr_auc", "max"), ("roc_auc", "max"), ("macro_f1", "max"), ("fn", "min"), ("fp", "min")]
    rows, rules = [], []
    for b, rule in enumerate(("0.5", "val-tuned")):
        if b:
            rules.append(len(rows))
        g = t[t["threshold_rule"] == rule].groupby("model")[[k for k, _ in keys]].agg(["mean", "std"])
        for i, m in enumerate(ORDER):
            cells = [("0.5" if rule == "0.5" else "val.") if i == 0 else "", TEX_NAME[m]]
            for k, best in keys:
                col = g[(k, "mean")]
                is_best = np.isclose(g.loc[m, (k, "mean")], col.max() if best == "max" else col.min())
                d = 0 if k in ("fn", "fp") else 3
                cells.append(pm(g.loc[m, (k, "mean")], g.loc[m, (k, "std")], d, is_best))
            rows.append(cells)
    write("main_results.tex", tabular(
        "llcccccccc", ["Thr.", "Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC",
                       "Macro-F1", "FN", "FP"], rows, rules))


def table_val_vs_test(runs):
    r = runs[runs["threshold_rule"] == "0.5"].groupby(["model", "split"])["pr_auc"].agg(["mean", "std"])
    rows = []
    for m in ORDER:
        v, te = r.loc[(m, "val")], r.loc[(m, "test")]
        rows.append([TEX_NAME[m], pm(v["mean"], v["std"]), pm(te["mean"], te["std"]),
                     f"${te['mean'] - v['mean']:+.3f}$"])
    write("val_vs_test.tex", tabular("lccc", ["Model", "Val.\\ PR-AUC (30--34)",
                                             "Test PR-AUC (35--49)", "Difference"], rows, [3]))


def table_model_info():
    d = pd.read_csv(C.TABLE_DIR / "model_info.csv")
    g = d.groupby("model", sort=False).agg(params=("params", "mean"), epochs=("epochs", "mean"),
                                           best=("best_epoch", "mean"), sec=("train_sec", "mean"),
                                           thr=("tuned_threshold", "mean"), thr_sd=("tuned_threshold", "std"))
    rows = []
    for m in ORDER:
        r = g.loc[m]
        rf = m in ("RandomForest", "RF*")
        rows.append([TEX_NAME[m], f"{r.params:,.0f}" + ("$^\\dagger$" if rf else ""),
                     "--" if rf else f"{r.epochs:.0f}", "--" if rf else f"{r.best:.0f}",
                     f"{r.sec:.0f}", pm(r.thr, r.thr_sd, 2)])
    write("model_info.tex", tabular("lrrrrc", ["Model", "Parameters", "Epochs run", "Best epoch",
                                              "Train time (s)", "Val-tuned threshold"], rows, [3]))


def table_pre_post():
    data, _ = prepare_splits(load_elliptic())
    va, te = data["val"], data["test"]
    pre = te.time_step < C.DARK_MARKET_STEP
    rows = []
    for m in ORDER:
        for s in C.SEEDS:
            z = np.load(C.PRED_DIR / f"{m.replace('*', '_tuned')}_seed{s}.npz")
            thr = tune_threshold(va.y, z["p_val"])
            for part, mask in (("pre", pre), ("post", ~pre)):
                rows.append({"model": m, "seed": s, "part": part,
                             **compute_metrics(te.y[mask], z["p_test"][mask], thr)})
    d = pd.DataFrame(rows).groupby(["model", "part"])[["pr_auc", "illicit_f1", "illicit_recall"]].agg(["mean", "std"])
    n_pre, n_post = int(te.y[pre].sum()), int(te.y[~pre].sum())
    out = []
    for m in ORDER:
        a, b = d.loc[(m, "pre")], d.loc[(m, "post")]
        out.append([TEX_NAME[m]] + [pm(x[(k, "mean")], x[(k, "std")]) for k in ("pr_auc", "illicit_f1", "illicit_recall")
                                    for x in (a, b)])
    head = ["Model", "PR-AUC 35--42", "PR-AUC 43--49", "F1 35--42", "F1 43--49",
            "Recall 35--42", "Recall 43--49"]
    write("pre_post_43.tex", tabular("lcccccc", head, out, [3]))
    macros = {"nIllicitPre": f"{n_pre:,}", "nIllicitPost": f"{n_post:,}",
              # illicit share = PR-AUC of a random ranking
              "baseRatePre": f"{te.y[pre].mean():.3f}", "baseRatePost": f"{te.y[~pre].mean():.3f}"}
    (TAB_OUT / "pre_post_counts.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")


def table_ablation():
    p = C.TABLE_DIR / "feature_ablation_runs.csv"
    if not p.exists():
        print("  (no feature ablation results - skipped)")
        return
    d = pd.read_csv(p)
    g = d.groupby(["test_steps", "model", "features"])[["pr_auc", "illicit_f1", "illicit_precision",
                                                        "illicit_recall"]].agg(["mean", "std"])
    va = prepare_splits(load_elliptic())[0]["val"]
    rows = []
    for m in ["MLP-A*", "MLP-B*", "RF*"]:
        for f in ("LF (93)", "AF (165)"):
            tag = m.replace("*", "_tuned") + ("_LF" if f.startswith("LF") else "")
            v = [compute_metrics(va.y, np.load(C.PRED_DIR / f"{tag}_seed{s}.npz")["p_val"], 0.5)["pr_auc"]
                 for s in C.SEEDS]
            a = g.loc[("35-49", m, f)]
            pre, post = g.loc[(f"35-{C.DARK_MARKET_STEP - 1}", m, f)], g.loc[(f"{C.DARK_MARKET_STEP}-49", m, f)]
            rows.append([TEX_NAME[m] if f.startswith("LF") else "", f,
                         pm(np.mean(v), np.std(v, ddof=1)),
                         pm(a[("pr_auc", "mean")], a[("pr_auc", "std")]),
                         pm(a[("illicit_f1", "mean")], a[("illicit_f1", "std")]),
                         pm(a[("illicit_precision", "mean")], a[("illicit_precision", "std")]),
                         pm(a[("illicit_recall", "mean")], a[("illicit_recall", "std")]),
                         pm(pre[("pr_auc", "mean")], pre[("pr_auc", "std")]),
                         pm(post[("pr_auc", "mean")], post[("pr_auc", "std")])])
    write("feature_ablation.tex", tabular(
        "llccccccc", ["Model", "Features", "Val.\\ PR-AUC", "Test PR-AUC", "F1", "Precision", "Recall",
                      "PR-AUC 35--42", "PR-AUC 43--49"], rows, [2, 4]))


def table_robustness():
    p = C.TABLE_DIR / "robustness_runs.csv"
    if not p.exists():
        print("  (no robustness results - skipped)")
        return
    d = pd.read_csv(p)
    keys = ["val_pr_auc", "pr_auc", "illicit_f1", "oracle_f1", "pr_auc_35_42", "pr_auc_43_49"]
    g = d.groupby(["model", "variant"])[keys].agg(["mean", "std"])
    rows, rules = [], []
    for m in ["MLP-A*", "MLP-B*", "RF*"]:
        if rows:
            rules.append(len(rows))
        variants = [v for v in VARIANT_TEX if (m, v) in g.index]
        if m == "RF*":   # RF configs are identical across re-tuning; keep the distinct ones
            variants = [v for v in variants if not v.endswith("retuned") or v == "LF-q-retuned"]
        best = max(g.loc[(m, v), ("pr_auc", "mean")] for v in variants)
        for i, v in enumerate(variants):
            r = g.loc[(m, v)]
            cells = [TEX_NAME[m] if i == 0 else "", VARIANT_TEX[v]]
            for k in keys:
                bold = k == "pr_auc" and np.isclose(r[(k, "mean")], best)
                cells.append(pm(r[(k, "mean")], r[(k, "std")], bold=bold))
            rows.append(cells)
    write("robustness.tex", tabular(
        "llcccccc", ["Model", "Features, scaling", "Val.\\ PR-AUC", "Test PR-AUC", "F1 (val.\\ thr.)",
                     "F1 (oracle thr.)$^\\ddagger$", "PR-AUC 35--42", "PR-AUC 43--49"], rows, rules))


def table_variant_configs():
    """Selected configurations of every search (main, local features, quantile)."""
    import json
    from src.models import describe
    from src.search import cfg_from_json
    searches = [("165, z-score", C.TUNING_DIR), ("93, z-score", C.RESULTS_DIR / "tuning_lf"),
                ("165, quantile", C.RESULTS_DIR / "tuning_af_quantile")]
    rows = []
    for name, d in searches:
        f = d / "best_configs.json"
        if not f.exists():
            continue
        best = json.load(open(f))
        st = pd.read_csv(d / "stage_summaries.csv")
        for m, fam in (("MLP-A*", "shallow"), ("MLP-B*", "deep")):
            cfg = cfg_from_json(json.dumps(best[m]))
            val = st[st["family"] == fam]["val_pr_auc"].max()
            rows.append([name if m == "MLP-A*" else "", TEX_NAME[m],
                         "\\footnotesize " + describe(cfg).replace("_", "\\_").replace(" | ", ", "),
                         f"{val:.3f}"])
    write("variant_configs.tex", tabular("llp{8.5cm}c", ["Search", "Model", "Selected configuration",
                                                         "Val.\\ PR-AUC"], rows,
                                         list(range(2, len(rows), 2))))


def table_shift():
    """Covariate shift per feature group: mean |feature mean| in train-std units
    (features are standardised on train, so every train mean is 0 by construction)."""
    data, _ = prepare_splits(load_elliptic())
    va, te = data["val"], data["test"]
    pre = te.time_step < C.DARK_MARKET_STEP
    rows = []
    for name, X in (("Validation (30--34)", va.X), ("Test (35--42)", te.X[pre]), ("Test (43--49)", te.X[~pre])):
        s = np.abs(X.mean(axis=0))
        loc, agg = s[:C.N_LOCAL], s[C.N_LOCAL:]
        rows.append([name, f"{loc.mean():.2f}", f"{agg.mean():.2f}", f"{loc.max():.1f}", f"{agg.max():.1f}"])
    write("feature_shift.tex", tabular("lcccc", ["Period", "Local: mean", "Aggregated: mean",
                                                 "Local: max", "Aggregated: max"], rows))


def main():
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    for src, dst in FIGURES.items():
        if (C.FIG_DIR / src).exists():
            shutil.copy2(C.FIG_DIR / src, FIG_OUT / dst)
        else:
            print("  missing figure", src)
    runs = pd.read_csv(C.TABLE_DIR / "metrics_all_runs.csv", dtype={"threshold_rule": str})
    table_split()
    table_tuning()
    table_main(runs)
    table_val_vs_test(runs)
    table_model_info()
    table_pre_post()
    table_ablation()
    table_shift()
    table_robustness()
    table_variant_configs()
    print(f"Report assets -> {C.rel(OUT)}")


if __name__ == "__main__":
    main()
