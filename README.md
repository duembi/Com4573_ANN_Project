# Illicit Bitcoin Transaction Detection under Distribution Shift
### MLPs vs. Random Forest on the Elliptic dataset, with a temporal split
COM4573 Artificial Neural Networks, Ankara University, Fall 2026–27

The project classifies Bitcoin transactions as **illicit** or **licit** from 165 anonymised
transaction features. It compares a shallow and a deep MLP (Keras 3, PyTorch backend) with a
Random Forest. Training uses past time steps and testing uses future ones. Every model is trained
with 5 seeds and reported as mean ± std. In total 729 models were trained.

**Main finding:** with standard z-scored inputs the Random Forest wins by a wide margin (test PR-AUC
0.79 vs. 0.52). The cause is **covariate shift**, not model capacity. Some features drift strongly
over time; trees are robust to that, MLPs are not. With a **quantile input transform** fitted on
the training data, the MLP matches the Random Forest (PR-AUC 0.787 vs. 0.787). Re-tuning
hyper-parameters alone did not fix it.

![Robustness variants](results/figures/robustness.png)

---

## Results (test set, time steps 35–49, mean ± std over 5 seeds)

| Model | Input | PR-AUC | Illicit F1 (val. threshold) | Illicit F1 (oracle threshold)¹ |
|---|---|---|---|---|
| Shallow MLP (tuned) | 165 features, z-score | 0.371 ± 0.060 | 0.492 ± 0.037 | 0.504 |
| Deep MLP (tuned) | 165 features, z-score | 0.522 ± 0.026 | 0.561 ± 0.029 | 0.567 |
| Deep MLP (tuned) | 93 local features, z-score | 0.638 ± 0.068 | 0.651 ± 0.044 | 0.717 |
| Shallow MLP (re-tuned) | 165 features, **quantile** | 0.781 ± 0.004 | 0.689 ± 0.019 | 0.803 |
| **Deep MLP (re-tuned)** | 165 features, **quantile** | **0.787 ± 0.007** | 0.696 ± 0.019 | 0.804 |
| **Random Forest (tuned)** | 165 features | **0.787 ± 0.001** | **0.786 ± 0.021** | 0.813 |

¹ *Diagnostic only:* best F1 with a threshold chosen on the test set. It is never used for any
decision. It shows that the robust MLP ranks transactions about as well as the RF; what transfers
worse is its decision threshold.

## Key findings

1. **The MLP–RF gap is a robustness problem.** The 72 neighbour-aggregated features drift about
   3× more from train to test than the 93 local ones (0.57 vs. 0.20 training standard deviations).
   Removing them improves the MLPs (0.52 → 0.64) and leaves the RF unchanged.
2. **Quantile inputs close the PR-AUC gap.** Mapping each feature through its training quantiles to
   N(0, 1) bounds drifting values. The MLPs go from 0.37/0.52 to 0.78/0.79 and become very stable
   across seeds. The RF is unaffected, as expected for a monotone transform.
3. **Tuning cannot select for robustness.** Re-tuning on local z-scored features made the MLPs
   *worse* on test (0.64 → 0.49), even though they looked better on validation. The validation
   period lies before the drift.
4. **The remaining gap is about the threshold.** The validation-optimal threshold transfers poorly
   to the test period for the MLPs (0.32 chosen vs. 0.80 optimal), because the illicit share drops
   from 16.8 % to 6.5 %.
5. **Every model fails after time step 43** (PR-AUC ≈ 0.04, close to random), which matches the
   dark-market shutdown reported by Weber et al. (2019). This is measured, not assumed. Robust
   inputs protect against drifting *feature values*, not against *new criminal behaviour*.
6. **The labelled data are not representative.** 77 % of the transactions are unlabelled, and a
   classifier separates labelled from unlabelled transactions with ROC-AUC 0.966.

![Per time step](results/figures/per_timestep_f1_threshold_val-tuned_robust.png)

## Method

| | |
|---|---|
| Data | [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): 203,769 transactions, 49 time steps, 4,545 illicit / 42,019 licit / 157,205 unknown |
| Split | train steps 1–29 · validation 30–34 · test 35–49 (used once) |
| Inputs | 165 features (93 local + 72 aggregated over 1-hop neighbours); the graph itself is not used |
| Preprocessing | scaler / quantile transform fitted on training data only; unknown labels removed |
| MLPs | `165 → [Dense → (BN) → ReLU → (Dropout)] × L → Dense(1, sigmoid)`, Adam, early stopping on validation PR-AUC |
| Imbalance | weighted BCE, plain BCE or focal loss (searched) |
| Baseline | Random Forest (scikit-learn), equal-effort grid search |
| Model selection | staged search (architecture → regularisation → training), validation PR-AUC over 2 seeds, separate shallow/deep families; 3 searches, 624 runs |
| Threshold | 0.5 and F1-optimal on validation; the test set never influences any choice |
| Metrics | illicit precision / recall / F1 and PR-AUC (primary); ROC-AUC, macro-F1, FN vs. FP trade-off, per-time-step F1 |

## How to run

```bash
pip install -r requirements.txt            # Python 3.13; Keras 3 runs on PyTorch (set automatically)
# data: included in data/ (large file via Git LFS: run `git lfs pull`), see data/README.md

python 01_eda.py                           # label counts, representativeness of labelled data  (~30 s)
python 02_tune_mlp.py                      # staged search, 165 features, z-score              (~2 h CPU)
python 03_train_evaluate.py                # 6 models x 5 seeds, main tables + figures         (~15 min)
python 04_feature_ablation.py              # 93 local vs. 165 features                         (~15 min)
python 02_tune_mlp.py --features local     # search on local features   -> results/tuning_lf/
python 02_tune_mlp.py --scaler quantile    # search with quantile input -> results/tuning_af_quantile/
python 06_robustness.py                    # all robustness variants x 5 seeds                 (~30 min)
python 05_build_report_assets.py           # LaTeX tables + figures -> overleaf/
```
**Quick check (~25 min):** the whole pipeline can be smoke-tested with tiny settings in a separate
folder, without touching the real results:
```bash
export ANN_RESULTS_DIR=/tmp/smoke/results ANN_REPORT_DIR=/tmp/smoke/overleaf \
       ANN_MAX_EPOCHS=1 ANN_SEEDS=0 ANN_SEARCH_SEEDS=100 ANN_WORKERS=4
# then run the commands above in the same order
```
Results are fully deterministic: re-running `03_train_evaluate.py` reproduces every metric and
predicted probability exactly (same seeds, one PyTorch thread per process).

Searches resume if interrupted. Each worker process holds the dataset in memory (~1 GB); set
`ANN_WORKERS=4` (default 6) on machines with 16 GB RAM or less. The prediction files
(`results/predictions/`) are not committed, so scripts 04–06 need 03 to be run first.

## Repository structure
```
src/config.py               paths, split, hyper-parameters (single source of truth)
src/data.py                 loading, temporal split, scaling (z-score / quantile), class weights
src/models.py               configurable Keras MLP + Random Forest
src/training.py             training loop (early stopping on validation PR-AUC)
src/search.py               parallel worker functions
src/evaluation.py           illicit-class metrics, threshold tuning, per-step metrics
src/plots.py                all figures
01_eda.py … 06_robustness.py   pipeline steps (see above)
results/tables/             every number in the report (CSV)
results/figures/            all figures; results/tuning*/ search logs and selected configs
overleaf/                   LaTeX report (main.tex, refs.bib, figures/, tables/)
```

## Report
The full report (method, all experiments, error analysis, limitations) is in
[`overleaf/main.tex`](overleaf/main.tex). Every table in it is generated from `results/` by
`05_build_report_assets.py`.

## References
* Weber, M. et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional
  Networks for Financial Forensics.* KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591
* Lin, T.-Y. et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
* Grinsztajn, L. et al. (2022). *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS.
* Libraries: Keras 3, PyTorch, scikit-learn, NumPy, pandas, Matplotlib (`requirements.txt`).
