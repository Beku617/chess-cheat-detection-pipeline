from __future__ import annotations

import pandas as pd

from src.features import extract_game_features


def build_feature_dataset(
    games_data: list[dict[str, object]],
    openings: dict[str, dict[str, object]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, game in enumerate(games_data):
        for features in extract_game_features(game, openings):
            if features is None:
                continue
            row = dict(features)
            row["game_id"] = index
            row["game_index"] = index
            row["white_username"] = str(game["white"])
            row["black_username"] = str(game["black"])
            row["white_elo"] = int(game["white_elo"])
            row["black_elo"] = int(game["black_elo"])
            row["result"] = str(game["result"])
            rows.append(row)

        if (index + 1) % 500 == 0:
            print(f"  Processed {index + 1} games -> {len(rows)} player records")

    df = pd.DataFrame.from_records(rows)
    print(f"\n  Final dataset: {len(df)} rows x {len(df.columns)} columns")
    return df


def compute_elo_baselines(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    baseline_df = df.copy()
    bins = list(range(0, 3401, 200))
    labels = [f"{start}-{start + 200}" for start in bins[:-1]]
    baseline_df["elo_bin"] = pd.cut(baseline_df["elo"], bins=bins, labels=labels, right=False)

    return (
        baseline_df.groupby("elo_bin", observed=False)
        .agg(
            count=("mean_time", "count"),
            actual_mean_time=("mean_time", "mean"),
            actual_std_time=("std_time", "mean"),
            actual_cv=("cv_time", "mean"),
            actual_fast_pct=("fast_move_pct", "mean"),
            actual_instant_pct=("instant_move_pct", "mean"),
        )
        .reset_index()
    )
