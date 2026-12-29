"""
One combined figure per controlled dataset (Unconfounded, latentMDD, latentMDD+SES).

Layout per figure (2 panels, 1 row):
  [Calibration — Gender] [Calibration — SES]

Outputs:
  plots/ctrl/calibration/lr.pdf
  plots/ctrl/calibration/xgb.pdf

Also outputs a single standalone class balance figure for the methodology section:
  plots/ctrl/methodology/class_balance.pdf
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
from config import PROJECT_ROOT, CTRL_PLOTS_DIR, DATA_DIR

DATASETS = {
    "Original":      DATA_DIR / "Student_Depression_Original_ctrl.csv",
    "latentMDD":     DATA_DIR / "Student_Depression_latentMDD_ctrl.csv",
    "latentMDD+SES": DATA_DIR / "Student_Depression_latentMDD_SES_ctrl.csv",
}

DISPLAY_NAMES = {
    "Original":      "Unconfounded",
    "latentMDD":     "latentMDD",
    "latentMDD+SES": "latentMDD+SES",
}

OUT_DIR = CTRL_PLOTS_DIR / "calibration"
METHODOLOGY_DIR = CTRL_PLOTS_DIR / "methodology"
MIN_CALIBRATION_SAMPLES = 50  # skip subgroup calibration if fewer samples


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_ctrl(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def build_lr_pipeline(X: pd.DataFrame) -> Pipeline:
    return Pipeline([
        ("preprocessor", _build_preprocessor(X)),
        ("model", LogisticRegression(max_iter=2000, solver="liblinear", random_state=42)),
    ])


def build_xgb_pipeline(X: pd.DataFrame) -> Pipeline:
    return Pipeline([
        ("preprocessor", _build_preprocessor(X)),
        ("model", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1,
        )),
    ])


MODELS = {
    "lr": build_lr_pipeline,
    "xgb": build_xgb_pipeline,
}


def train_and_predict(df: pd.DataFrame, model_key: str):
    """Train model on all features except Depression/latent cols. Return X_test, y_test, y_prob."""
    drop_cols = {"Depression", "height_cm", "latent_depression"}
    y = pd.to_numeric(df["Depression"], errors="coerce")
    valid_idx = y.notna()
    X = df.drop(columns=list(drop_cols.intersection(df.columns)), errors="ignore")
    X = X.loc[valid_idx].copy()
    y = y.loc[valid_idx].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = MODELS[model_key](X_train)
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    return X_test, y_test.to_numpy(), y_prob


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------

def panel_calibration_by_group(ax, y_test, y_prob, masks: dict, title: str):
    """masks: dict of label -> boolean array"""
    for label, mask in masks.items():
        if mask.sum() >= MIN_CALIBRATION_SAMPLES:
            prob_true, prob_pred = calibration_curve(
                y_test[mask], y_prob[mask], n_bins=10, strategy="quantile"
            )
            ax.plot(prob_pred, prob_true, marker="o", label=label, linewidth=1.0, markeredgecolor="none")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect", linewidth=1.0)
    ax.set_title(title, fontweight="normal")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.legend(fontsize=7)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    METHODOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # --- Standalone class balance figure (Unconfounded dataset, for methodology section) ---
    baseline_df = load_ctrl(DATASETS["Original"])
    fig_cb, ax_cb = plt.subplots(figsize=(4, 4))
    counts = baseline_df["Depression"].value_counts().sort_index()
    percentages = (counts / counts.sum()) * 100
    sns.barplot(
        x=percentages.index.astype(str),
        y=percentages.values,
        hue=percentages.index.astype(str),
        ax=ax_cb,
        palette="viridis",
        legend=False,
    )
    ax_cb.set_title("Class Balance — Unconfounded Dataset")
    ax_cb.set_xlabel("Depression (0 = No, 1 = Yes)")
    ax_cb.set_ylabel("Percentage (%)")
    plt.tight_layout()
    cb_path = METHODOLOGY_DIR / "class_balance.pdf"
    fig_cb.savefig(cb_path, bbox_inches="tight")
    plt.close(fig_cb)
    print(f"  saved {cb_path}")

    # --- Per-model composite figure: 3 datasets stacked, 2 columns (Gender | SES) ---
    dataset_items = list(DATASETS.items())
    for model_key in MODELS:
        print(f"\n=== Model: {model_key.upper()} ===")
        fig, axes = plt.subplots(len(dataset_items), 2, figsize=(12, 5 * len(dataset_items)))
        fig.suptitle(
            f"Calibration — {model_key.upper()}  (Unconfounded / latentMDD / latentMDD+SES)",
            fontsize=14,
            fontweight="normal",
        )

        for row_idx, (name, csv_path) in enumerate(dataset_items):
            print(f"  dataset: {name}")
            df = load_ctrl(csv_path)

            X_test, y_test, y_prob = train_and_predict(df, model_key)

            gender = X_test["Gender"].astype(str).str.strip().str.lower()
            gender_masks = {
                "All":    np.ones(len(y_test), dtype=bool),
                "Male":   gender.str.startswith("m").to_numpy(),
                "Female": gender.str.startswith("f").to_numpy(),
            }

            ses_masks: dict[str, np.ndarray] = {"All": np.ones(len(y_test), dtype=bool)}
            if "SES" in X_test.columns:
                ses_vals = pd.to_numeric(X_test["SES"], errors="coerce")
                for level in sorted(ses_vals.dropna().unique()):
                    ses_masks[f"SES {int(level)}"] = (ses_vals == level).to_numpy()

            disp = DISPLAY_NAMES.get(name, name)
            panel_calibration_by_group(axes[row_idx, 0], y_test, y_prob, gender_masks,
                                       f"{disp} — Calibration by Gender")
            panel_calibration_by_group(axes[row_idx, 1], y_test, y_prob, ses_masks,
                                       f"{disp} — Calibration by SES")

        plt.tight_layout()
        out_path = OUT_DIR / f"{model_key}.pdf"
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()
        print(f"  saved {out_path.name}")

    print(f"\nDone. Calibration files in {OUT_DIR}:")
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name}")
    print(f"\nMethodology files in {METHODOLOGY_DIR}:")
    for f in sorted(METHODOLOGY_DIR.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    run()
