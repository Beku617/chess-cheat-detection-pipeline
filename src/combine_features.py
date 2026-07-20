from __future__ import annotations

from pathlib import Path

import pandas as pd


def _require_file(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Required feature file not found: {resolved}")
    return resolved


def normalize_engine_features(engine_df: pd.DataFrame) -> pd.DataFrame:
    normalized = engine_df.copy()
    if "game_index" in normalized.columns and "game_id" not in normalized.columns:
        normalized = normalized.rename(columns={"game_index": "game_id"})
    if "color" in normalized.columns and "player_color" not in normalized.columns:
        normalized = normalized.rename(columns={"color": "player_color"})
    rename_map = {}
    if "player" in normalized.columns:
        rename_map["player"] = "engine_player"
    if "elo" in normalized.columns:
        rename_map["elo"] = "engine_elo"
    if rename_map:
        normalized = normalized.rename(columns=rename_map)
    return normalized


def normalize_maia_features(maia_df: pd.DataFrame) -> pd.DataFrame:
    normalized = maia_df.copy()
    if "game_index" in normalized.columns and "game_id" not in normalized.columns:
        normalized = normalized.rename(columns={"game_index": "game_id"})
    if "color" in normalized.columns and "player_color" not in normalized.columns:
        normalized = normalized.rename(columns={"color": "player_color"})
    rename_map = {}
    if "player" in normalized.columns:
        rename_map["player"] = "maia_player"
    if "elo" in normalized.columns:
        rename_map["elo"] = "maia_player_elo"
    if rename_map:
        normalized = normalized.rename(columns=rename_map)
    return normalized


def add_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    combined = df.copy()

    if {"acpl", "avg_time"}.issubset(combined.columns):
        avg_time = combined["avg_time"].replace(0, pd.NA)
        combined["acpl_per_second"] = combined["acpl"] / avg_time

    if {"maia_agree_pct", "top1_pct"}.issubset(combined.columns):
        combined["maia_engine_agree_gap"] = combined["maia_agree_pct"] - combined["top1_pct"]

    if {"maia_agree_pct", "fast_move_pct"}.issubset(combined.columns):
        combined["fast_maia_alignment"] = combined["maia_agree_pct"] * combined["fast_move_pct"]

    if {"acpl", "cv"}.issubset(combined.columns):
        combined["cv_weighted_acpl"] = combined["acpl"] * combined["cv"]

    return combined


def combine_all_features(
    time_features_path: str | Path,
    engine_features_path: str | Path,
    maia_features_path: str | Path,
    output_path: str | Path,
    summary_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    time_df = pd.read_csv(_require_file(time_features_path))
    engine_df = normalize_engine_features(pd.read_csv(_require_file(engine_features_path)))
    maia_df = normalize_maia_features(pd.read_csv(_require_file(maia_features_path)))

    combined_df = time_df.merge(engine_df, on=["game_id", "player_color"], how="left")
    combined_df = combined_df.merge(maia_df, on=["game_id", "player_color"], how="left")
    combined_df = add_cross_features(combined_df)
    if "player" not in combined_df.columns:
        combined_df["player"] = combined_df.apply(
            lambda row: row["white_username"] if row["player_color"] == "white" else row["black_username"],
            axis=1,
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output, index=False)

    summary = Path(summary_path)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8") as handle:
        handle.write("COMBINED FEATURES SUMMARY\n")
        handle.write("=" * 60 + "\n\n")
        handle.write(f"Time features: {time_df.shape}\n")
        handle.write(f"Engine features: {engine_df.shape}\n")
        handle.write(f"Maia features: {maia_df.shape}\n")
        handle.write(f"Combined dataset: {combined_df.shape}\n\n")
        handle.write("COLUMNS:\n")
        for column in combined_df.columns:
            handle.write(f"  - {column}\n")
        handle.write("\nNULL COUNTS:\n")
        handle.write(combined_df.isnull().sum().to_string())
        handle.write("\n\nNUMERIC SUMMARY:\n")
        handle.write(combined_df.describe(include="number").to_string())
        handle.write("\n")

    return time_df, engine_df, maia_df, combined_df
