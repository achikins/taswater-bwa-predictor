"""
train_model.py
--------------
AquaGuard Phase 3 — Model Training

Loads data/features/aquaguard_features.csv, selects 66 features,
trains a logistic regression baseline and a tuned XGBoost model,
saves all artefacts to models/.

Run from aquaguard/ directory:
    python src/models/train_model.py
"""

import sys
import json
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
import optuna
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from config import DATA_FEATURES, MODELS_DIR

FEATURES_CSV = DATA_FEATURES / "aquaguard_features.csv"
METADATA_JSON = DATA_FEATURES / "feature_metadata.json"

def _get_feature_names() -> list:
    """Load the 66 approved feature names from feature_metadata.json."""
    with open(METADATA_JSON) as f:
        meta = json.load(f)
    names = []
    for cols in meta["feature_groups"].values():
        names.extend(cols)
    # Add 3 structural columns not in engineered groups
    names += ["population", "system_age_years", "infra_score"]
    return names


def select_features(df: pd.DataFrame):
    """Return (X, y) with 66 feature columns and bwa_next_7d target."""
    y = df["bwa_next_7d"].copy()
    feature_names = _get_feature_names()
    X = df[feature_names].copy()
    assert X.shape[1] == 66, f"Expected 66 features, got {X.shape[1]}: {list(X.columns)}"
    assert X.isnull().sum().sum() == 0, "NaN values in feature matrix"
    return X, y


def time_split(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Time-based split. No random shuffle. Returns dict with all split components."""
    dates = df["date"]
    train_mask = dates < "2023-01-01"
    val_mask   = (dates >= "2023-01-01") & (dates < "2024-01-01")
    test_mask  = dates >= "2024-01-01"

    splits = {
        "X_train": X[train_mask].reset_index(drop=True),
        "X_val":   X[val_mask].reset_index(drop=True),
        "X_test":  X[test_mask].reset_index(drop=True),
        "y_train": y[train_mask].reset_index(drop=True),
        "y_val":   y[val_mask].reset_index(drop=True),
        "y_test":  y[test_mask].reset_index(drop=True),
        "train_dates": dates[train_mask],
        "val_dates":   dates[val_mask],
        "test_dates":  dates[test_mask],
        "train_systems": set(df["system_id"][train_mask]),
        "val_systems":   set(df["system_id"][val_mask]),
        "test_systems":  set(df["system_id"][test_mask]),
        "df_test": df[test_mask].reset_index(drop=True),
    }

    # Validate splits
    all_systems = set(df["system_id"].unique())
    for key in ["train_systems", "val_systems", "test_systems"]:
        assert splits[key] == all_systems, f"Not all 60 systems in {key}"

    for split_name, y_split in [
        ("Train", splits["y_train"]),
        ("Val",   splits["y_val"]),
        ("Test",  splits["y_test"]),
    ]:
        rate = y_split.mean() * 100
        assert 1.5 <= rate <= 5.0, f"{split_name} positive rate {rate:.2f}% out of expected 1.5-5% range"
        print(f"{split_name:12s}: {len(y_split):,} rows | Positive rate: {rate:.2f}%")

    return splits


def resample_train(X_train: pd.DataFrame, y_train: pd.Series):
    """Apply SMOTE + RandomUnderSampler to training set only. Returns numpy arrays."""
    smote = SMOTE(sampling_strategy=0.10, random_state=42)
    under = RandomUnderSampler(sampling_strategy=0.333, random_state=42)
    X_res, y_res = smote.fit_resample(X_train.values, y_train.values)
    X_res, y_res = under.fit_resample(X_res, y_res)
    pct = y_res.mean() * 100
    print(f"Resampled train: {len(y_res):,} rows | Positive rate: {pct:.2f}%")
    return X_res, y_res


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame, y_val: pd.Series,
                   feature_names: list) -> tuple:
    """Train logistic regression baseline, tune threshold on val. Returns (pipeline, metrics, scaler)."""
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    baseline.fit(X_train, y_train)

    # Save scaler separately for Phase 4 API
    scaler = baseline.named_steps["scaler"]

    proba_val = baseline.predict_proba(X_val)[:, 1]
    pr_auc = average_precision_score(y_val, proba_val)
    roc_auc = roc_auc_score(y_val, proba_val)

    # Threshold tuning on val
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.01, 1.0, 0.01):
        preds = (proba_val >= t).astype(int)
        f = f1_score(y_val, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t

    preds_05 = (proba_val >= 0.5).astype(int)
    preds_tuned = (proba_val >= best_t).astype(int)

    metrics = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1_at_05": f1_score(y_val, preds_05, zero_division=0),
        "f1_at_tuned": f1_score(y_val, preds_tuned, zero_division=0),
        "tuned_threshold": float(best_t),
        "precision_at_tuned": precision_score(y_val, preds_tuned, zero_division=0),
        "recall_at_tuned": recall_score(y_val, preds_tuned, zero_division=0),
    }

    print(f"Baseline LR | PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"  @ threshold=0.50: P={precision_score(y_val, preds_05, zero_division=0):.4f} "
          f"R={recall_score(y_val, preds_05, zero_division=0):.4f} "
          f"F1={metrics['f1_at_05']:.4f}")
    print(f"  @ threshold={best_t:.2f}: P={metrics['precision_at_tuned']:.4f} "
          f"R={metrics['recall_at_tuned']:.4f} F1={best_f1:.4f}")

    return baseline, metrics, scaler


def train_xgb_default(X_res: np.ndarray, y_res: np.ndarray,
                      X_val: pd.DataFrame, y_val: pd.Series) -> xgb.XGBClassifier:
    """Train XGBoost with default params and early stopping on val."""
    xgb_default = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )
    xgb_default.fit(
        X_res, y_res,
        eval_set=[(X_val.values, y_val.values)],
        verbose=False,
    )
    proba_val = xgb_default.predict_proba(X_val.values)[:, 1]
    pr_auc = average_precision_score(y_val, proba_val)
    print(f"XGBoost default | Val PR-AUC: {pr_auc:.4f}")
    return xgb_default


def tune_xgboost(X_res: np.ndarray, y_res: np.ndarray,
                 X_val: pd.DataFrame, y_val: pd.Series,
                 n_trials: int = 50) -> tuple:
    """Run Optuna hyperparameter search. Returns (study, best_params)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 2.0),
            "scale_pos_weight": 1,
            "eval_metric":      "aucpr",
            "random_state":     42,
            "n_jobs":           -1,
        }
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        for fold_train_idx, fold_val_idx in tscv.split(X_res):
            Xf_train, yf_train = X_res[fold_train_idx], y_res[fold_train_idx]
            Xf_val,   yf_val   = X_res[fold_val_idx],   y_res[fold_val_idx]
            model = xgb.XGBClassifier(**params)
            model.fit(Xf_train, yf_train,
                      eval_set=[(Xf_val, yf_val)],
                      verbose=False)
            preds = model.predict_proba(Xf_val)[:, 1]
            scores.append(average_precision_score(yf_val, preds))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize")

    def callback(study, trial):
        if (trial.number + 1) % 10 == 0:
            print(f"Trial {trial.number + 1}/{n_trials} | Best PR-AUC so far: {study.best_value:.4f}")

    study.optimize(objective, n_trials=n_trials, n_jobs=1, callbacks=[callback])

    print(f"\nBest params: {study.best_params}")
    print(f"Best CV PR-AUC: {study.best_value:.4f}")

    return study, study.best_params


def train_final_xgb(X_res: np.ndarray, y_res: np.ndarray,
                    X_val: pd.DataFrame, y_val: pd.Series,
                    best_params: dict) -> xgb.XGBClassifier:
    """Retrain final XGBoost on full resampled train with best params."""
    final_params = {**best_params,
                    "scale_pos_weight": 1,
                    "eval_metric": "aucpr",
                    "early_stopping_rounds": 50,
                    "random_state": 42,
                    "n_jobs": -1}
    model = xgb.XGBClassifier(**final_params)
    model.fit(
        X_res, y_res,
        eval_set=[(X_val.values, y_val.values)],
        verbose=False,
    )
    return model


def main():
    print("=" * 60)
    print("AquaGuard Phase 3 — Model Training")
    print("=" * 60)

    # Load data
    print("\nLoading features CSV...")
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # Feature selection
    print("\nSelecting features...")
    X, y = select_features(df)
    feature_names = list(X.columns)
    print(f"Feature matrix: {X.shape[1]} features | Target positive rate: {y.mean()*100:.2f}%")

    # Time split
    print("\nTime-based split:")
    splits = time_split(df, X, y)
    X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]

    # SMOTE resampling — train only
    print("\nApplying SMOTE + RandomUnderSampler...")
    X_res, y_res = resample_train(X_train, y_train)

    # Baseline logistic regression
    print("\nTraining baseline logistic regression...")
    baseline_pipeline, baseline_metrics, scaler = train_baseline(
        X_train, y_train, X_val, y_val, feature_names
    )
    with open(MODELS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(baseline_metrics, f, indent=2)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    print("Saved: baseline_metrics.json, scaler.pkl")

    # XGBoost default run
    print("\nTraining XGBoost (default params)...")
    train_xgb_default(X_res, y_res, X_val, y_val)

    # Optuna hyperparameter tuning
    print("\nOptuna hyperparameter tuning (50 trials)...")
    study, best_params = tune_xgboost(X_res, y_res, X_val, y_val, n_trials=50)
    joblib.dump(study, MODELS_DIR / "optuna_study.pkl")
    print("Saved: optuna_study.pkl")

    # Retrain final model
    print("\nRetraining final XGBoost on full train set with best params...")
    final_model = train_final_xgb(X_res, y_res, X_val, y_val, best_params)
    joblib.dump(final_model, MODELS_DIR / "xgboost_model.pkl")
    print("Saved: xgboost_model.pkl")

    print("\n" + "=" * 60)
    print("Training complete. Run evaluate_model.py for test metrics.")
    print("=" * 60)


if __name__ == "__main__":
    main()
