"""Central configuration: paths, temporal split, training hyper-parameters.

Everything that affects results lives here so that experiments are reproducible
and all models share exactly the same settings.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(os.environ.get("ANN_RESULTS_DIR", ROOT / "results"))  # override for smoke tests
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"
TUNING_DIR = RESULTS_DIR / "tuning"
BEST_CONFIGS_JSON = TUNING_DIR / "best_configs.json"

FEATURES_CSV = DATA_DIR / "elliptic_txs_features.csv"
CLASSES_CSV = DATA_DIR / "elliptic_txs_classes.csv"
CACHE_PKL = DATA_DIR / "elliptic_merged.pkl"

# ------------------------------------------------------------- temporal split
# Based on Weber et al. (2019). The same split is used for every model.
TRAIN_STEPS = (1, 29)   # inclusive
VAL_STEPS = (30, 34)    # model selection, early stopping, threshold tuning
TEST_STEPS = (35, 49)   # used once, for final evaluation only

# Reference annotation only (Weber et al. 2019 report a dark-market shutdown
# around step 43). We do NOT assume a performance drop; we measure it.
DARK_MARKET_STEP = 43

# ---------------------------------------------------------------- features
N_LOCAL = 93   # local transaction features (time step excluded)
N_AGG = 72     # features aggregated over one-hop neighbours
LOCAL_COLS = [f"local_{i}" for i in range(1, N_LOCAL + 1)]
AGG_COLS = [f"agg_{i}" for i in range(1, N_AGG + 1)]
FEATURE_COLS = LOCAL_COLS + AGG_COLS          # 165 model inputs

# ---------------------------------------------------------------- training
def _int_list(name, default):
    """Comma-separated integers from an environment variable (smoke tests), else default."""
    v = os.environ.get(name)
    return [int(x) for x in v.split(",")] if v else default


SEEDS = _int_list("ANN_SEEDS", [0, 1, 2, 3, 4])                # final evaluation seeds
SEARCH_SEEDS = _int_list("ANN_SEARCH_SEEDS", [100, 101])       # search uses different seeds
# parallel training processes (1 torch thread each); each holds the dataset in
# memory (~1 GB), so lower ANN_WORKERS on machines with little RAM
N_WORKERS = int(os.environ.get("ANN_WORKERS", 6))
MAX_EPOCHS = int(os.environ.get("ANN_MAX_EPOCHS", 200))
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 20      # epochs without val PR-AUC improvement

# MLP-B regularisation
MLP_B_UNITS = (256, 128, 64)
MLP_B_DROPOUT = 0.3
MLP_B_L2 = 1e-4

# MLP-A
MLP_A_UNITS = 64

# Random Forest baseline
RF_N_ESTIMATORS = 100

# Default decision threshold; a second threshold is tuned on validation.
DEFAULT_THRESHOLD = 0.5

def rel(path) -> str:
    """Path relative to the project root for log messages (keeps logs machine-independent)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


for _d in (FIG_DIR, TABLE_DIR, PRED_DIR, TUNING_DIR):
    _d.mkdir(parents=True, exist_ok=True)
