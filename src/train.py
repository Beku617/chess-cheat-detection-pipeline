from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.model import TIME_FEATURES, compute_feature_medians, count_dense_features, get_feature_columns, prepare_feature_frame


def save_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def prepare_training_data(
    df: pd.DataFrame,
    feature_columns: list[str],
    *,
    label_column: str = "final_label",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    if label_column not in df.columns:
        raise KeyError(f"Label column not found: {label_column}")

    labeled_df = df.copy()
    y = pd.to_numeric(labeled_df[label_column], errors="coerce").fillna(0).astype(int).to_numpy()
    medians = compute_feature_medians(labeled_df, feature_columns)
    X = prepare_feature_frame(labeled_df, feature_columns, medians)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X.values,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X.values,
            y,
            test_size=test_size,
            random_state=random_state,
        )

    return {
        "X": X,
        "y": y,
        "medians": medians,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def _evaluate_classifier(model: object, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    predictions = np.asarray(model.predict(X_test), dtype=int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }

    if len(np.unique(y_test)) < 2:
        metrics["roc_auc"] = 0.0
        return metrics

    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X_test))[:, 1]
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test))
    else:
        metrics["roc_auc"] = 0.0
        return metrics

    metrics["roc_auc"] = float(roc_auc_score(y_test, scores))
    return metrics


def train_supervised_models(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    feature_columns = get_feature_columns(df)
    prepared = prepare_training_data(df, feature_columns)

    X_all = prepared["X"]
    y_all = prepared["y"]
    X_train = prepared["X_train"]
    X_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]
    medians = prepared["medians"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_defs = {
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            learning_rate=0.05,
            n_estimators=150,
            max_depth=3,
            random_state=42,
        ),
    }

    model_metrics: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}
    for model_name, estimator in model_defs.items():
        fitted = clone(estimator)
        fitted.fit(X_train_scaled, y_train)
        fitted_models[model_name] = fitted
        model_metrics[model_name] = _evaluate_classifier(fitted, X_test_scaled, y_test)

    best_model = max(
        model_metrics.items(),
        key=lambda item: (item[1]["f1"], item[1]["roc_auc"], item[1]["accuracy"]),
    )[0]

    production_scaler = StandardScaler()
    X_all_scaled = production_scaler.fit_transform(X_all.values)
    production_model = clone(model_defs[best_model])
    production_model.fit(X_all_scaled, y_all)

    if hasattr(production_model, "predict_proba"):
        supervised_probability = production_model.predict_proba(X_all_scaled)[:, 1]
    elif hasattr(production_model, "decision_function"):
        decision_values = production_model.decision_function(X_all_scaled)
        supervised_probability = 1.0 / (1.0 + np.exp(-decision_values))
    else:
        supervised_probability = production_model.predict(X_all_scaled).astype(float)

    supervised_prediction = production_model.predict(X_all_scaled).astype(int)

    scored_df = df.copy()
    scored_df["supervised_probability"] = supervised_probability
    scored_df["supervised_prediction"] = supervised_prediction

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(production_model, models_path / "gradient_boosting_model.joblib")
    joblib.dump(production_scaler, models_path / "gradient_boosting_scaler.joblib")

    meta = {
        "model_type": best_model,
        "feature_columns": feature_columns,
        "feature_medians": {key: float(value) for key, value in medians.items()},
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "total_rows": int(len(y_all)),
        "positive_labels": int(np.sum(y_all)),
        "negative_labels": int(len(y_all) - np.sum(y_all)),
        "metrics": {name: {metric: float(value) for metric, value in values.items()} for name, values in model_metrics.items()},
    }
    save_json(models_path / "gradient_boosting_meta.json", meta)
    save_json(models_path / "model_comparison.json", meta["metrics"])

    summary = {
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "dense_feature_count": count_dense_features(df, feature_columns),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "best_model": best_model,
        "model_metrics": model_metrics,
    }
    return scored_df, summary


def train_isolation_forest(
    df: pd.DataFrame,
    *,
    models_dir: str | Path,
    contamination: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, object]]:
    time_features = [feature for feature in TIME_FEATURES if feature in df.columns]
    medians = compute_feature_medians(df, time_features)
    X = prepare_feature_frame(df, time_features, medians)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=42,
    )
    anomaly_direction = model.fit_predict(X_scaled)
    anomaly_label = (anomaly_direction == -1).astype(int)
    anomaly_score = -model.score_samples(X_scaled)

    scored_df = df.copy()
    scored_df["anomaly_score"] = anomaly_score
    scored_df["anomaly_label"] = anomaly_label

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_path / "isolation_forest_model.joblib")
    joblib.dump(scaler, models_path / "isolation_forest_scaler.joblib")

    meta = {
        "feature_columns": time_features,
        "feature_medians": {key: float(value) for key, value in medians.items()},
        "row_count": int(len(scored_df)),
        "anomaly_count": int(anomaly_label.sum()),
        "contamination": float(contamination),
    }
    save_json(models_path / "isolation_forest_meta.json", meta)

    summary = {
        "row_count": int(len(scored_df)),
        "anomaly_count": int(anomaly_label.sum()),
        "anomaly_pct": float(anomaly_label.mean()),
    }
    return scored_df, summary
