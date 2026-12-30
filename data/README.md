# Data

The three original CSV files of the Elliptic Data Set are included here, unmodified.
`elliptic_txs_features.csv` (690 MB) is stored with Git LFS. If it is only a small text file
after cloning, install [Git LFS](https://git-lfs.com) and run `git lfs pull`.

**License:** (c) Elliptic, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/):
attribution required, non-commercial use only, no sharing of modified versions.

Alternatively, download it from Kaggle (no account needed):

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('ellipticco/elliptic-data-set'))"
```

and copy these three files from the printed folder into this `data/` directory:

```
data/elliptic_txs_features.csv
data/elliptic_txs_classes.csv
data/elliptic_txs_edgelist.csv
```

On the first run `src/data.py` merges features and labels and caches the result as
`data/elliptic_merged.pkl`.

Source: Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional
Networks for Financial Forensics*, KDD '19 Workshop on Anomaly Detection in Finance (arXiv:1908.02591).
Kaggle: <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>
