"""Report figures (static PNG, light theme).

Colour follows the entity: each model keeps the same hue in every figure.
Palette = validated categorical slots 1-3 (blue, orange, aqua).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from . import config as C  # noqa: E402

MODEL_COLORS = {"MLP-A": "#2a78d6", "MLP-B": "#eb6834", "RandomForest": "#1baf7a",
                "MLP-A*": "#eda100", "MLP-B*": "#e87ba4", "RF*": "#008300"}
FAMILY_COLORS = {"shallow": MODEL_COLORS["MLP-A"], "deep": MODEL_COLORS["MLP-B"],
                 "RF": MODEL_COLORS["RandomForest"]}
FAMILY_TITLES = {"shallow": "Shallow family (1 hidden layer)",
                 "deep": "Deep family (2+ hidden layers)", "RF": "Random Forest"}
CLASS_COLORS = {"licit": "#2a78d6", "illicit": "#eb6834"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": INK2,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


FIG_SUFFIX = ""   # set by scripts to produce figure variants, e.g. "_tuned"


def _save(fig, name):
    if FIG_SUFFIX and not name.startswith(("tuning_", "eda_", "before_after")):
        name = name.replace(".png", f"{FIG_SUFFIX}.png")
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _split_guides(ax, y_text=None):
    """Hairlines between train / val / test periods, with period names."""
    for x in (C.TRAIN_STEPS[1] + 0.5, C.VAL_STEPS[1] + 0.5):
        ax.axvline(x, color=AXIS, lw=1, ls="--", zorder=0)
    if y_text is not None:
        for (a, b), name in ((C.TRAIN_STEPS, "train"), (C.VAL_STEPS, "val"), (C.TEST_STEPS, "test")):
            ax.text((a + b) / 2, y_text, name, ha="center", va="bottom", color=MUTED, fontsize=9)


def _dark_market_guide(ax, y_text):
    ax.axvline(C.DARK_MARKET_STEP, color=MUTED, lw=1, ls=":", zorder=0)
    ax.text(C.DARK_MARKET_STEP + 0.3, y_text, "dark-market shutdown\n(Weber et al., 2019)",
            color=MUTED, fontsize=8, va="top")


# ------------------------------------------------------------------ EDA
def plot_labels_per_timestep(counts):
    """counts: DataFrame with time_step, illicit, licit, unknown."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    t = counts["time_step"].values
    ax1.bar(t, counts["licit"], width=0.8, color=CLASS_COLORS["licit"], label="licit",
            edgecolor=SURFACE, linewidth=1)
    ax1.bar(t, counts["illicit"], width=0.8, bottom=counts["licit"], color=CLASS_COLORS["illicit"],
            label="illicit", edgecolor=SURFACE, linewidth=1)
    ax1.set_ylabel("labelled transactions")
    ax1.set_title("Labelled transactions per time step")
    ax1.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, borderaxespad=0.2)
    _split_guides(ax1, y_text=ax1.get_ylim()[1] * 0.98)
    ax1.grid(axis="x", visible=False)

    ratio = counts["illicit"] / (counts["illicit"] + counts["licit"])
    ax2.plot(t, ratio * 100, color=CLASS_COLORS["illicit"], marker="o", ms=4)
    ax2.set_ylabel("illicit share of labelled (%)")
    ax2.set_xlabel("time step")
    ax2.set_title("Illicit share changes over time")
    _split_guides(ax2)
    ax2.set_xlim(0.3, 49.7)
    return _save(fig, "eda_labels_per_timestep.png")


def plot_labelled_fraction(counts):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    total = counts[["illicit", "licit", "unknown"]].sum(axis=1)
    frac = (counts["illicit"] + counts["licit"]) / total * 100
    ax.plot(counts["time_step"], frac, color=MODEL_COLORS["MLP-A"], marker="o", ms=4)
    ax.set_ylim(0, max(60, frac.max() * 1.15))
    ax.set_ylabel("labelled (%)")
    ax.set_xlabel("time step")
    ax.set_title("Share of transactions that carry a label (the rest are excluded)")
    _split_guides(ax, y_text=ax.get_ylim()[1] * 0.9)
    ax.set_xlim(0.3, 49.7)
    return _save(fig, "eda_labelled_fraction.png")


def plot_smd_hist(smd):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(np.abs(smd), bins=40, color=MODEL_COLORS["MLP-A"], edgecolor=SURFACE, linewidth=1)
    for v in (0.1, 0.2):
        ax.axvline(v, color=MUTED, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.95, f" |SMD|={v}", color=MUTED, fontsize=8, va="top")
    ax.set_xlabel("|standardised mean difference|, labelled vs. unknown")
    ax.set_ylabel("number of features")
    ax.set_title("How different are unlabelled transactions? (165 features)")
    ax.grid(axis="x", visible=False)
    return _save(fig, "eda_labelled_vs_unknown_smd.png")


# --------------------------------------------------------------- training
def plot_learning_curves(histories):
    """histories: {model_name: keras history dict} (one seed)."""
    names = list(histories)
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.3 * len(names)), squeeze=False)
    for r, name in enumerate(names):
        h, col = histories[name], MODEL_COLORS[name]
        ep = np.arange(1, len(h["loss"]) + 1)
        for c, (key, label) in enumerate((("loss", "binary cross-entropy"), ("pr_auc", "PR-AUC"))):
            ax = axes[r, c]
            ax.plot(ep, h[key], color=col, label="train")
            ax.plot(ep, h[f"val_{key}"], color=col, ls="--", label="validation")
            best = int(np.argmax(h["val_pr_auc"])) + 1
            ax.axvline(best, color=MUTED, lw=1, ls=":")
            ax.set_title(f"{name}: {label}")
            ax.set_xlabel("epoch")
            ax.legend(loc="best")
    fig.tight_layout()
    return _save(fig, "learning_curves.png")


# ------------------------------------------------------------- evaluation
def plot_pr_curves(y, probs, points, split_name="test"):
    """probs: {model: p}; points: {model: (precision, recall) at the threshold}."""
    fig, ax = plt.subplots(figsize=(6.4, 5))
    base = y.mean()
    ax.axhline(base, color=MUTED, lw=1, ls="--")
    ax.text(0.01, base + 0.01, f"random classifier ({base:.3f})", color=MUTED, fontsize=8)
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=MODEL_COLORS[name], label=name)
        pp, rr = points[name]
        ax.plot(rr, pp, "o", ms=8, color=MODEL_COLORS[name], mec=SURFACE, mew=2)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("illicit recall")
    ax.set_ylabel("illicit precision")
    ax.set_title(f"Precision-recall, {split_name} set (dots = threshold 0.5)")
    ax.legend(loc="lower left")
    return _save(fig, f"pr_curves_{split_name}.png")


def plot_confusion_matrices(cms, tag):
    """cms: {model: 2x2 array [[tn, fp], [fn, tp]]}."""
    fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 3.6))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({norm[i, j]:.1%})", ha="center", va="center",
                        color="#ffffff" if norm[i, j] > 0.5 else INK, fontsize=10)
        ax.set_xticks([0, 1], ["licit", "illicit"])
        ax.set_yticks([0, 1], ["licit", "illicit"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name)
        ax.grid(False)
    fig.suptitle(f"Confusion matrices, test set ({tag})", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    rule = tag.split(",")[0].replace("threshold=", "")
    return _save(fig, f"confusion_matrices_threshold_{rule}.png")


def plot_per_timestep(summary, counts, tag):
    """summary: rows model, time_step, f1_mean, f1_std; counts: time_step, n_illicit."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.12})
    for name, g in summary.groupby("model", sort=False):
        col = MODEL_COLORS[name]
        ax1.fill_between(g["time_step"], g["f1_mean"] - g["f1_std"], g["f1_mean"] + g["f1_std"],
                         color=col, alpha=0.15, lw=0)
        ax1.plot(g["time_step"], g["f1_mean"], color=col, marker="o", ms=5, label=name)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("illicit F1 (mean ± std over seeds)")
    ax1.set_title(f"Illicit F1 per test time step ({tag})")
    ax1.legend(loc="lower left")
    _dark_market_guide(ax1, 1.03)

    ax2.bar(counts["time_step"], counts["n_illicit"], width=0.7, color=MUTED)
    ax2.set_ylabel("illicit (n)")
    ax2.set_xlabel("time step")
    ax2.grid(axis="x", visible=False)
    ax2.set_xticks(counts["time_step"])
    return _save(fig, f"per_timestep_f1_threshold_{tag.replace('threshold=', '')}.png")


def plot_threshold_tradeoff(sweeps):
    """sweeps: {model: DataFrame from evaluation.threshold_sweep}."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, df in sweeps.items():
        col = MODEL_COLORS[name]
        ax.plot(df["fp_false_alarms"], df["fn_missed_illicit"], color=col, marker="o", ms=4, label=name)
        at = df.loc[np.isclose(df["threshold"], 0.5)].iloc[0]
        ax.plot(at["fp_false_alarms"], at["fn_missed_illicit"], "o", ms=10, color=col, mec=SURFACE, mew=2)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("false alarms (licit flagged as illicit)")
    ax.set_ylabel("missed illicit transactions")
    ax.set_title("Missed illicit vs. false alarms, test set\n(each dot = a threshold 0.05 to 0.95; large dot = 0.5)")
    ax.legend(loc="upper right")
    return _save(fig, "threshold_tradeoff_test.png")


def plot_unknown_predictions(df):
    """df: time_step, model, pred_illicit_rate_unknown; plus observed_illicit_rate."""
    fig, ax = plt.subplots(figsize=(10, 4))
    obs = df.drop_duplicates("time_step")
    ax.plot(obs["time_step"], obs["observed_illicit_rate_labelled"] * 100, color=INK2, lw=2,
            ls="--", label="observed illicit share (labelled)")
    for name, g in df.groupby("model", sort=False):
        ax.plot(g["time_step"], g["pred_illicit_rate_unknown"] * 100, color=MODEL_COLORS[name],
                label=f"{name}: predicted illicit share (unknown)")
    ax.set_ylabel("illicit share (%)")
    ax.set_xlabel("time step")
    ax.set_title("What the models predict on the excluded, unlabelled transactions (threshold 0.5, seed 0)")
    _split_guides(ax)
    ax.set_xlim(0.3, 49.7)
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "unknown_predicted_illicit_rate.png")


# ------------------------------------------------------------ tuning
def _cfg_col(df, key):
    import json
    return df["cfg_json"].map(lambda s: json.loads(s).get(key))


def _dotplot(ax, df, color, ref=None, ref_label=None, short_labels=True):
    """Horizontal dot plot of configs: dot = mean val PR-AUC, line = seed min-max."""
    df = df.sort_values("val_pr_auc")
    y = np.arange(len(df))
    ax.hlines(y, df["val_pr_auc_min"], df["val_pr_auc_max"], color=color, lw=2, alpha=0.5)
    ax.plot(df["val_pr_auc"], y, "o", ms=8, color=color, mec=SURFACE, mew=2)
    ax.plot(df["val_pr_auc"].iloc[-1], y[-1], "o", ms=12, color=color, mec=INK, mew=1.5)
    labels = df["config"].str.split(" | ", regex=False).str[0] if short_labels else df["config"]
    ax.set_yticks(y, labels, fontsize=8)
    if ref is not None:
        ax.axvline(ref, color=MUTED, ls="--", lw=1)
        ax.text(ref, -0.45, f" {ref_label}", color=MUTED, fontsize=8, va="bottom")
    ax.set_xlabel("validation PR-AUC (dot = mean, line = seed range)")
    ax.grid(axis="y", visible=False)


def plot_tuning_arch(stages):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, fam in zip(axes, ("shallow", "deep")):
        st = stages[(stages["family"] == fam) & (stages["stage"] == "1-arch")]
        ref = stages[(stages["family"] == fam) & (stages["stage"] == "0-proposal")]["val_pr_auc"].iloc[0]
        _dotplot(ax, st, FAMILY_COLORS[fam], ref, "proposal config")
        ax.set_title(FAMILY_TITLES[fam])
        ax.set_ylabel("hidden units")
    fig.suptitle("Stage 1 - depth and width (no regularisation)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, "tuning_stage1_architecture.png")


def _tick(x):
    return f"{x:g}" if isinstance(x, float) else str(x)


def plot_tuning_heatmaps(stages, stage, rows, cols, panel, fname, title):
    fams = ("shallow", "deep")
    st_all = stages[stages["stage"] == stage].copy()
    for k in (rows, cols, panel):
        st_all[k] = _cfg_col(st_all, k)
    panels = sorted(st_all[panel].unique(), key=str)
    fig, axes = plt.subplots(len(fams), len(panels), figsize=(4.6 * len(panels), 3.4 * len(fams)),
                             squeeze=False)
    for r, fam in enumerate(fams):
        st = st_all[st_all["family"] == fam]
        vmin, vmax = st["val_pr_auc"].min(), st["val_pr_auc"].max()
        best = st.loc[st["val_pr_auc"].idxmax()]
        arch = st["config"].iloc[0].split(" | ")[0]
        for c, pv in enumerate(panels):
            ax = axes[r, c]
            piv = st[st[panel] == pv].pivot_table(index=rows, columns=cols, values="val_pr_auc")
            ax.imshow(piv.values, cmap="Blues", vmin=vmin - 0.3 * (vmax - vmin), vmax=vmax, aspect="auto")
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    v = piv.values[i, j]
                    is_best = (best[panel] == pv and best[rows] == piv.index[i]
                               and best[cols] == piv.columns[j])
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                            fontweight="bold" if is_best else "normal",
                            color="#ffffff" if v > vmin + 0.55 * (vmax - vmin) else INK)
                    if is_best:
                        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                                   fill=False, ec=INK, lw=2))
            ax.set_xticks(range(piv.shape[1]), [_tick(x) for x in piv.columns])
            ax.set_yticks(range(piv.shape[0]), [_tick(x) for x in piv.index])
            ax.set_xlabel(cols)
            ax.set_ylabel(rows)
            ax.grid(False)
            ax.set_title(f"{fam} [{arch}], {panel}={_tick(pv)}", fontsize=10)
    fig.suptitle(f"{title}: mean validation PR-AUC (box = best)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, fname)


def plot_tuning_progress(stages):
    order = ["0-proposal", "1-arch", "2-reg", "3-train"]
    labels = ["proposal", "1: architecture", "2: regularisation", "3: training"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    rng = np.random.default_rng(0)
    for k, fam in enumerate(("shallow", "deep")):
        col = FAMILY_COLORS[fam]
        st = stages[stages["family"] == fam]
        off = (k - 0.5) * 0.18
        pts = []
        for x, s in enumerate(order):
            v = st[st["stage"] == s]["val_pr_auc"].values
            ax.plot(x + off + rng.uniform(-0.05, 0.05, len(v)), v, "o", ms=5, color=col,
                    alpha=0.35, mec="none")
            pts.append((x + off, v.max()))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, marker="o", ms=9, mec=SURFACE, mew=2,
                label=f"{FAMILY_TITLES[fam]}: best of stage")
        ax.text(xs[-1] + 0.1, ys[-1], f"{ys[-1]:.3f}", color=INK2, fontsize=9, va="center")
        ax.text(xs[0] - 0.1, ys[0], f"{ys[0]:.3f}", color=INK2, fontsize=9, va="center", ha="right")
    ax.set_xticks(range(len(order)), labels)
    ax.set_xlim(-0.6, len(order) - 0.3)
    ax.set_ylabel("validation PR-AUC")
    ax.set_title("What we tried: every configuration (faint dots) and the best of each stage")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    return _save(fig, "tuning_progress.png")


def plot_tuning_rf(stages):
    st = stages[(stages["family"] == "RF") & (stages["stage"] == "RF-grid")].copy()
    ref = stages[(stages["family"] == "RF") & (stages["stage"] == "0-proposal")]["val_pr_auc"].iloc[0]
    st["config"] = (st["config"].str.replace("class_weight=", "cw=")
                    .str.replace("max_features=", "mf=").str.replace("min_samples_leaf=", "leaf=")
                    .str.replace("n_estimators=", "trees="))
    fig, ax = plt.subplots(figsize=(8, 7))
    _dotplot(ax, st, FAMILY_COLORS["RF"], ref, "proposal RF", short_labels=False)
    ax.set_title("Random Forest grid (same validation budget as the MLPs)")
    return _save(fig, "tuning_rf_grid.png")


def plot_before_after(summary, metrics=("pr_auc", "illicit_f1")):
    """summary: index = model, columns <metric>_mean / <metric>_std on the test set.
    Draws proposal model -> tuned model for each family."""
    pairs = [("MLP-A", "MLP-A*"), ("MLP-B", "MLP-B*"), ("RandomForest", "RF*")]
    names = {"pr_auc": "test PR-AUC", "illicit_f1": "test illicit F1 (val-tuned threshold)"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 3.6), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for i, (a, b) in enumerate(pairs):
            ra, rb = summary.loc[a], summary.loc[b]
            y = len(pairs) - 1 - i
            ax.annotate("", xy=(rb[f"{m}_mean"], y), xytext=(ra[f"{m}_mean"], y),
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
            for name, r, dy, va in ((a, ra, -0.18, "top"), (b, rb, 0.18, "bottom")):
                ax.errorbar(r[f"{m}_mean"], y, xerr=r[f"{m}_std"], fmt="o", ms=9,
                            color=MODEL_COLORS[name], mec=SURFACE, mew=2, elinewidth=2)
                ax.text(r[f"{m}_mean"], y + dy, name, ha="center", va=va, fontsize=8, color=INK2)
        ax.set_yticks(range(len(pairs)), ["Random Forest", "deep MLP", "shallow MLP"])
        ax.set_ylim(-0.6, len(pairs) - 0.3)
        ax.set_xlabel(f"{names[m]}, mean ± std over seeds")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Proposal configuration -> tuned configuration", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, "before_after_tuning.png")


# ------------------------------------------------------------ feature ablation
def plot_feature_ablation(runs):
    """runs: rows model, features ('AF (165)' / 'LF (93)'), seed, test_steps + metrics.
    Filled dot = all 165 features, hollow dot = 93 local features only."""
    panels = [("35-49", "pr_auc", "PR-AUC, test steps 35-49"),
              ("35-49", "illicit_f1", "illicit F1 (val-tuned thr.), steps 35-49"),
              (f"35-{C.DARK_MARKET_STEP - 1}", "pr_auc", f"PR-AUC, steps 35-{C.DARK_MARKET_STEP - 1}")]
    models = list(dict.fromkeys(runs["model"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), sharey=True)
    for ax, (period, metric, title) in zip(axes, panels):
        d = runs[runs["test_steps"] == period].groupby(["model", "features"])[metric].agg(["mean", "std"])
        for i, name in enumerate(models):
            y = len(models) - 1 - i
            col = MODEL_COLORS[name]
            af, lf = d.loc[(name, "AF (165)")], d.loc[(name, "LF (93)")]
            ax.plot([lf["mean"], af["mean"]], [y, y], color=GRID, lw=3, zorder=1)
            ax.errorbar(af["mean"], y + 0.12, xerr=af["std"], fmt="o", ms=9, color=col,
                        mec=SURFACE, mew=2, elinewidth=2, zorder=3,
                        label="all features (165)" if i == 0 else None)
            ax.errorbar(lf["mean"], y - 0.12, xerr=lf["std"], fmt="o", ms=9, mfc=SURFACE, color=col,
                        mew=2, elinewidth=2, zorder=3, label="local only (93)" if i == 0 else None)
        ax.set_yticks(range(len(models)), models[::-1])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean ± std over 5 seeds")
        ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=9, color=INK2, mec=SURFACE, mew=2),
               Line2D([], [], ls="", marker="o", ms=9, color=INK2, mfc=SURFACE, mew=2)]
    fig.legend(handles, ["all features (165)", "local only (93)"], loc="upper right", ncols=2,
               fontsize=9, bbox_to_anchor=(1, 1.0))
    fig.suptitle("Feature ablation: do the neighbour-aggregated features help?", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, "feature_ablation.png")


# ------------------------------------------------------------ robustness variants
VARIANT_LABELS = {"AF-z": "165 feat., z-score (main)", "LF-z": "93 local, z-score",
                  "LF-z-retuned": "93 local, z-score, re-tuned", "AF-q": "165 feat., quantile",
                  "AF-q-retuned": "165 feat., quantile, re-tuned",
                  "LF-q-retuned": "93 local, quantile, re-tuned"}


def plot_robustness(runs, variants):
    """runs: rows variant, model, seed + metric columns. One row block per model,
    one dot per variant (mean ± std over seeds); colour = model."""
    panels = [("pr_auc", "PR-AUC, test steps 35-49"), ("illicit_f1", "illicit F1 (val-tuned), 35-49"),
              ("pr_auc_35_42", "PR-AUC, test steps 35-42")]
    models = list(dict.fromkeys(runs["model"]))
    g = runs.groupby(["model", "variant"])
    ylabels, ypos, y = [], [], 0
    pos = {}
    for m in models:
        for v in variants:
            if (m, v) in g.groups:
                pos[(m, v)] = y
                ylabels.append(f"{m}  {VARIANT_LABELS[v]}")
                ypos.append(y)
                y -= 1
        y -= 0.6
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels) + 2.4, 0.36 * len(ypos) + 1.6),
                             sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        s = g[metric].agg(["mean", "std"])
        for (m, v), yy in pos.items():
            mean, std = s.loc[(m, v)]
            main = v == "AF-z"
            ax.errorbar(mean, yy, xerr=std, fmt="o", ms=8, color=MODEL_COLORS[m],
                        mfc=MODEL_COLORS[m] if main else SURFACE, mew=2, elinewidth=1.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean ± std over 5 seeds")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, ylabels, fontsize=8.5)
    fig.suptitle("Robustness to covariate shift: feature set, input scaling, re-tuning "
                 "(filled = main configuration)", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    return _save(fig, "robustness.png")
