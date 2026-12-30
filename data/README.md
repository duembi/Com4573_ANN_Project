# Data

The Elliptic Data Set is not stored in this repository (~800 MB).
Download it once (public dataset; no Kaggle account needed):

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('ellipticco/elliptic-data-set'))"
```

Copy these three files from the printed folder into this `data/` directory:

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
