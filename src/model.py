from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


TIME_FEATURES = [
    "avg_time",
    "std_time",
    "min_time",
    "max_time",
    "cv",
    "fast_move_pct",
    "move_count",
]

ELO_FEATURES = [
    "player_elo",
]

ENGINE_FEATURES = [
    "acpl",
    "median_cp_loss",
    "std_cp_loss",
    "max_cp_loss",
    "cp_loss_cv",
    "top1_pct",
    "top3_pct",
    "top5_pct",
    "avg_move_rank",
    "blunder_count",
    "mistake_count",
    "inaccuracy_count",
    "blunder_pct",
    "mistake_pct",
    "inaccuracy_pct",
    "critical_count",
    "critical_top1_pct",
    "critical_acpl",
    "max_top1_streak",
    "moves_analyzed_engine",
]

MAIA_FEATURES = [
    "maia_own_agree",
    "maia_higher_agree",
    "maia_lower_agree",
    "maia_human_likeness",
    "maia_level_mismatch",
    "maia_moves_analyzed",
]

CROSS_FEATURES = [
    "acpl_per_second",
    "maia_engine_agree_gap",
    "fast_maia_alignment",
    "cv_weighted_acpl",
    "expected_acpl",
    "expected_top1",
    "top1_above_expected",
    "accuracy_speed_ratio",
    "engine_agree_while_fast",
    "engine_minus_maia",
    "inhuman_accuracy",
    "inhuman_timing",
]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    ordered_columns: list[str] = []
    for column in TIME_FEATURES + ELO_FEATURES + ENGINE_FEATURES + MAIA_FEATURES + CROSS_FEATURES:
        if column in df.columns and column not in ordered_columns:
            ordered_columns.append(column)
    return ordered_columns


def count_dense_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    *,
    min_non_null_ratio: float = 0.95,
) -> int:
    row_count = max(len(df), 1)
    dense_count = 0
    for column in feature_columns:
        non_null_ratio = float(df[column].notna().sum()) / row_count
        if non_null_ratio >= min_non_null_ratio:
            dense_count += 1
    return dense_count


def compute_feature_medians(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, float]:
    medians: dict[str, float] = {}
    for column in feature_columns:
        numeric_series = pd.to_numeric(df[column], errors="coerce") if column in df.columns else pd.Series(dtype=float)
        valid_values = numeric_series.dropna()
        medians[column] = float(valid_values.median()) if not valid_values.empty else 0.0
    return medians


def prepare_feature_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    medians: dict[str, float] | None = None,
) -> pd.DataFrame:
    medians = medians or {}
    prepared = pd.DataFrame(index=df.index)
    for column in feature_columns:
        fill_value = float(medians.get(column, 0.0))
        if column in df.columns:
            numeric_series = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            prepared[column] = numeric_series.fillna(fill_value)
        else:
            prepared[column] = fill_value
    return prepared.astype(float)


def predict_single_game(
    row: pd.Series | dict[str, Any],
    model: Any,
    scaler: Any,
    feature_columns: list[str],
    medians: dict[str, float],
) -> dict[str, Any]:
    row_dict = dict(row)
    row_frame = pd.DataFrame([row_dict])
    features = prepare_feature_frame(row_frame, feature_columns, medians)
    scaled_features = scaler.transform(features)

    prediction = int(model.predict(scaled_features)[0])
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(scaled_features)[0][1])
    elif hasattr(model, "decision_function"):
        decision = float(model.decision_function(scaled_features)[0])
        probability = 1.0 / (1.0 + np.exp(-decision))
    else:
        probability = float(prediction)

    player = row_dict.get("player")
    if not player:
        player = row_dict.get("white_username") if row_dict.get("player_color") == "white" else row_dict.get("black_username")

    return {
        "game_id": row_dict.get("game_id"),
        "player": player,
        "player_color": row_dict.get("player_color"),
        "elo": row_dict.get("player_elo", 0),
        "prediction": prediction,
        "probability": round(probability, 6),
    }
