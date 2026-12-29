import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def _find_project_root() -> Path:
    # In a git worktree, --git-common-dir points to the main repo's .git dir.
    # Its parent is the main working tree root (where data/ lives).
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, cwd=_HERE, check=True,
        )
        candidate = Path(result.stdout.strip()).parent.resolve()
        if (candidate / "data").is_dir():
            return candidate
    except Exception:
        pass
    return _HERE.parent.parent.parent


PROJECT_ROOT = _find_project_root()

PRED_ROOT           = PROJECT_ROOT / "data" / "ctrl_outputs"
MITIGATED_PRED_ROOT = PROJECT_ROOT / "data" / "ctrl_outputs_mitigated"
DATA_DIR            = PROJECT_ROOT / "data" / "ctrl_datasets"

MODELS   = ["lr", "xgb", "tabpfn", "fttransformer"]
DATASETS = ["Original", "latentMDD", "latentMDD+SES"]
SES_COLS = ["SES_orig", "SES_oab_orig"]

# ExponentiatedGradient (Agarwal et al. 2018)
EXP_CONSTRAINT = "equalized_odds"
EXP_EPS        = 0.01
EXP_MAX_ITER   = 50

# Zafar et al. (2017) covariance constraints (LR only)
ZAFAR_EPS        = 0.01    # |cov(z_centered, X·w+b)| <= ZAFAR_EPS
ZAFAR_MAX_ITER   = 500

# Adversarial debiasing (FT-Transformer + GRL)
ADV_D_TOKEN       = 64
ADV_N_LAYERS      = 2
ADV_N_HEADS       = 8
ADV_DROPOUT       = 0.1
ADV_EPOCHS        = 60
ADV_BATCH_SIZE    = 64
ADV_LR            = 1e-3
ADV_WEIGHT_DECAY  = 1e-5
ADV_LAMBDA        = 1.0
ADV_ADVERSARY_DIM = 64
ADV_PATIENCE      = 8
