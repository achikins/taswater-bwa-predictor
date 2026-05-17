"""
evaluate_model.py
-----------------
AquaGuard Phase 3 — Model Evaluation

Loads the trained XGBoost model, tunes threshold on val set,
evaluates on 2024 test set with statistical + operational metrics,
saves model_metadata.json, feature_importance.json, and threshold.txt.

Run from aquaguard/ directory:
    python src/models/evaluate_model.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    confusion_matrix,
)

from config import DATA_FEATURES, MODELS_DIR
from src.models.train_model import select_features, time_split, _get_feature_names

FEATURES_CSV = DATA_FEATURES / "aquaguard_features.csv"


def tune_threshold(y_val: pd.Series, proba_val: np.ndarray) -> float:
    """Find threshold on val set that maximises F1."""
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.01, 1.0, 0.01):
        pred = (proba_val >= t).astype(int)
        f = f1_score(y_val, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def compute_lead_times(df_test: pd.DataFrame, pred_test: np.ndarray) -> dict:
    """For each BWA streak per system, compute days until first model detection."""
    lead_times = []
    misses = 0

    for system_id, grp in df_test.groupby("system_id"):
        grp = grp.sort_values("date").reset_index(drop=True)
        y_true = grp["bwa_next_7d"].values
        y_pred = pred_test[grp.index]

        in_streak = False
        streak_start_idx = None
        for i, (label, pred) in enumerate(zip(y_true, y_pred)):
            if label == 1 and not in_streak:
                in_streak = True
                streak_start_idx = i
            if label == 0 and in_streak:
                in_streak = False
                streak_preds = y_pred[streak_start_idx:i]
                if streak_preds.sum() > 0:
                    first_detection = np.argmax(streak_preds)
                    lead_times.append(first_detection)
                else:
                    misses += 1
                streak_start_idx = None
        # Handle streak at end of series
        if in_streak and streak_start_idx is not None:
            streak_preds = y_pred[streak_start_idx:]
            if streak_preds.sum() > 0:
                lead_times.append(int(np.argmax(streak_preds)))
            else:
                misses += 1

    return {
        "n_streaks_detected": len(lead_times),
        "n_streaks_missed": misses,
        "mean_lead_time": float(np.mean(lead_times)) if lead_times else float("nan"),
        "median_lead_time": float(np.median(lead_times)) if lead_times else float("nan"),
        "min_lead_time": float(np.min(lead_times)) if lead_times else float("nan"),
        "max_lead_time": float(np.max(lead_times)) if lead_times else float("nan"),
    }


def compute_precision_at_k(df_test: pd.DataFrame, proba_test: np.ndarray,
                            k_values: list) -> dict:
    """For each date, rank systems by score and compute precision@k."""
    df_work = df_test[["date", "system_id", "bwa_next_7d"]].copy()
    df_work["score"] = proba_test

    results = {k: [] for k in k_values}
    for date, day_df in df_work.groupby("date"):
        day_df = day_df.sort_values("score", ascending=False).reset_index(drop=True)
        for k in k_values:
            top_k = day_df.head(k)
            results[k].append(top_k["bwa_next_7d"].mean())

    return {f"precision_at_{k}": round(float(np.mean(v)), 4) for k, v in results.items()}


def main() -> None:
    print(f"Loading features ({FEATURES_CSV})...")
    df = pd.read_csv(FEATURES_CSV, parse_dates=["date"])

    print("Selecting features and splitting...")
    X, y = select_features(df)
    splits = time_split(df, X, y)

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val,   y_val   = splits["X_val"],   splits["y_val"]
    X_test,  y_test  = splits["X_test"],  splits["y_test"]
    df_test = splits["df_test"]

    print("Loading model...")
    model = joblib.load(MODELS_DIR / "xgboost_model.pkl")
    best_params = model.get_params()

    print("Computing predictions...")
    proba_val  = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    print("Tuning threshold on VAL set...")
    threshold = tune_threshold(y_val, proba_val)
    print(f"  Optimal threshold: {threshold:.3f}")
    (MODELS_DIR / "threshold.txt").write_text(str(threshold), encoding="utf-8")

    pred_test = (proba_test >= threshold).astype(int)

    print("Computing test set metrics...")
    pr_auc  = average_precision_score(y_test, proba_test)
    roc_auc = roc_auc_score(y_test, proba_test)
    prec    = precision_score(y_test, pred_test, zero_division=0)
    rec     = recall_score(y_test, pred_test, zero_division=0)
    f1      = f1_score(y_test, pred_test, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    miss_rate        = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    print("Computing operational metrics...")
    lead_time_stats = compute_lead_times(df_test, pred_test)
    avg_lead_time = lead_time_stats["mean_lead_time"]
    prec_at_k = compute_precision_at_k(df_test, proba_test, k_values=[3, 5, 10])

    # Evaluation report
    print()
    print("======= FINAL MODEL EVALUATION (Test Set 2024) =======")
    print(f"PR-AUC:           {pr_auc:.4f}  (target: > 0.40)")
    print(f"ROC-AUC:          {roc_auc:.4f}  (target: > 0.70)")
    print(f"Optimal threshold: {threshold:.3f}")
    print(f"Precision:        {prec:.4f}")
    print(f"Recall:           {rec:.4f}  (target: > 0.50)")
    print(f"F1:               {f1:.4f}")
    print(f"False alarm rate: {false_alarm_rate:.4f}")
    print(f"Miss rate:        {miss_rate:.4f}")
    avg_lt_str = f"{avg_lead_time:.1f}" if not np.isnan(avg_lead_time) else "N/A"
    print(f"Avg lead time:    {avg_lt_str} days")
    print(f"Precision@3:      {prec_at_k['precision_at_3']:.4f}")
    print(f"Precision@5:      {prec_at_k['precision_at_5']:.4f}")
    print(f"Precision@10:     {prec_at_k['precision_at_10']:.4f}")
    print("=======================================================")

    # Completion gates
    gates = [
        ("PR-AUC",  pr_auc,  0.40),
        ("ROC-AUC", roc_auc, 0.70),
        ("Recall",  rec,     0.50),
    ]
    all_passed = True
    for metric, val, target in gates:
        if val < target:
            print(f"GATE FAILED: {metric} = {val:.4f} (target: > {target})")
            all_passed = False
    if all_passed:
        print("All completion gates: PASS")

    # Feature names and importance
    feature_names = _get_feature_names()
    importance_scores = model.get_booster().get_score(importance_type="gain")
    importance_list = [
        {"feature": f, "importance": round(float(importance_scores.get(f, 0.0)), 6)}
        for f in feature_names
    ]
    importance_list.sort(key=lambda x: x["importance"], reverse=True)
    (MODELS_DIR / "feature_importance.json").write_text(
        json.dumps(importance_list, indent=2), encoding="utf-8"
    )
    print(f"\nSaved: feature_importance.json")

    # Save model_metadata.json
    avg_lt_val = round(float(avg_lead_time), 2) if not np.isnan(avg_lead_time) else None
    metadata = {
        "model_type": "XGBoost",
        "trained_on": "2015-02-01 to 2022-12-31",
        "validated_on": "2023-01-01 to 2023-12-31",
        "tested_on": "2024-01-01 to 2024-12-31",
        "n_features": 66,
        "feature_names": feature_names,
        "best_params": {k: v for k, v in best_params.items()
                        if k not in ("base_score", "random_state", "n_jobs",
                                     "eval_metric", "verbosity", "device",
                                     "tree_method", "booster", "objective")},
        "optimal_threshold": round(float(threshold), 4),
        "metrics": {
            "pr_auc":             round(float(pr_auc), 4),
            "roc_auc":            round(float(roc_auc), 4),
            "precision":          round(float(prec), 4),
            "recall":             round(float(rec), 4),
            "f1":                 round(float(f1), 4),
            "false_alarm_rate":   round(float(false_alarm_rate), 4),
            "miss_rate":          round(float(miss_rate), 4),
            "avg_lead_time_days": avg_lt_val,
            "precision_at_3":     prec_at_k["precision_at_3"],
            "precision_at_5":     prec_at_k["precision_at_5"],
            "precision_at_10":    prec_at_k["precision_at_10"],
        },
        "class_distribution": {
            "train_positive_rate": round(float(y_train.mean()), 4),
            "val_positive_rate":   round(float(y_val.mean()), 4),
            "test_positive_rate":  round(float(y_test.mean()), 4),
        },
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("Saved: model_metadata.json")
    print("Saved: threshold.txt")

    # Completion summary
    top3 = [item["feature"] for item in importance_list[:3]]
    print(f"\nPhase 3 complete.")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Recall:  {rec:.4f}")
    print(f"Top 3 predictive features: {top3[0]}, {top3[1]}, {top3[2]}")
    print(f"Model saved to models/xgboost_model.pkl")
    print("Ready for Phase 4 — API and Power BI data exports.")


if __name__ == "__main__":
    main()
