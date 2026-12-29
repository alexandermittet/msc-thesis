from pathlib import Path

_HERE        = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent.parent

CTRL_PLOTS_DIR = PROJECT_ROOT / "plots" / "ctrl"
TEX_IMG_DIR    = PROJECT_ROOT / "tex" / "img" / "ctrl"
TABLES_DIR     = PROJECT_ROOT / "data" / "ctrl_outputs" / "tables"
PRED_ROOT           = PROJECT_ROOT / "data" / "ctrl_outputs"
MITIGATED_PRED_ROOT = PROJECT_ROOT / "data" / "ctrl_outputs_mitigated"
DATA_DIR       = PROJECT_ROOT / "data" / "ctrl_datasets"
