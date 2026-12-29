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
FAIRNESS_COMMON     = PROJECT_ROOT / "scripts" / "fairness.old" / "fairness_metrics_common.py"

MODELS   = ["lr", "xgb", "tabpfn", "fttransformer"]
DATASETS = ["Unconfounded", "latentMDD", "latentMDD+SES"]

# Prediction CSV filename pattern: {dataset}_{model}_predictions.csv
# SES column may be SES_orig (new) or SES_oab_orig (stale — rerun training to fix)
SES_COLS = ["SES_orig", "SES_oab_orig"]
