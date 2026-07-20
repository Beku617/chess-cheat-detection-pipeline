from __future__ import annotations

import numpy as np
import pandas as pd


TIME_LABEL_THRESHOLD = 5.0


def _ensure_player_column(df: pd.DataFrame) -> pd.DataFrame:
    labeled = df.copy()
    if "player" not in labeled.columns:
        labeled["player"] = labeled.apply(
            lambda row: row["white_username"] if row["player_color"] == "white" else row["black_username"],
            axis=1,
        )
    return labeled


def _safe_fill(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def create_synthetic_labels(
    df: pd.DataFrame,
    *,
    label_threshold: float = TIME_LABEL_THRESHOLD,
) -> pd.DataFrame:
    labeled = _ensure_player_column(df)
    labeled["suspicion_score"] = 0.0

    player_elo = _safe_fill(labeled["player_elo"])
    avg_time = _safe_fill(labeled["avg_time"])
    cv = _safe_fill(labeled["cv"])
    fast_move_pct = _safe_fill(labeled["fast_move_pct"])
    move_count = _safe_fill(labeled["move_count"])

    labeled["expected_acpl"] = (100.0 - (player_elo * 0.03)).clip(lower=10.0)
    labeled["expected_top1"] = 0.15 + (player_elo / 10000.0)

    if "top1_pct" not in labeled.columns:
        labeled["top1_pct"] = np.nan
    if "acpl" not in labeled.columns:
        labeled["acpl"] = np.nan
    if "blunder_pct" not in labeled.columns:
        labeled["blunder_pct"] = np.nan
    if "critical_top1_pct" not in labeled.columns:
        labeled["critical_top1_pct"] = np.nan
    if "maia_own_agree" not in labeled.columns:
        labeled["maia_own_agree"] = np.nan
    if "maia_human_likeness" not in labeled.columns:
        labeled["maia_human_likeness"] = np.nan
    if "maia_level_mismatch" not in labeled.columns:
        labeled["maia_level_mismatch"] = np.nan

    top1_pct = pd.to_numeric(labeled["top1_pct"], errors="coerce")
    acpl = pd.to_numeric(labeled["acpl"], errors="coerce")
    blunder_pct = pd.to_numeric(labeled["blunder_pct"], errors="coerce")
    critical_top1_pct = pd.to_numeric(labeled["critical_top1_pct"], errors="coerce")
    maia_own_agree = pd.to_numeric(labeled["maia_own_agree"], errors="coerce")
    maia_human_likeness = pd.to_numeric(labeled["maia_human_likeness"], errors="coerce")
    maia_level_mismatch = pd.to_numeric(labeled["maia_level_mismatch"], errors="coerce")

    labeled["top1_above_expected"] = top1_pct.fillna(0.0) - labeled["expected_top1"]
    labeled["accuracy_speed_ratio"] = (
        top1_pct.fillna(0.0) / avg_time.replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    labeled["engine_agree_while_fast"] = top1_pct.fillna(0.0) * fast_move_pct
    labeled["engine_minus_maia"] = top1_pct.fillna(0.0) - maia_own_agree.fillna(0.0)

    labeled["inhuman_accuracy"] = 0
    labeled["inhuman_timing"] = 0

    # Time-pattern heuristics drive the first pass because engine/Maia coverage is sparse.
    timing_mask_1 = cv < 0.60
    timing_mask_2 = fast_move_pct > 0.72
    timing_mask_3 = avg_time < 2.0
    timing_mask_4 = (avg_time < 2.5) & (fast_move_pct > 0.65)
    timing_mask_5 = (move_count >= 30) & (cv < 0.75)

    labeled.loc[timing_mask_1, "suspicion_score"] += 2.0
    labeled.loc[timing_mask_2, "suspicion_score"] += 2.0
    labeled.loc[timing_mask_3, "suspicion_score"] += 1.5
    labeled.loc[timing_mask_4, "suspicion_score"] += 2.0
    labeled.loc[timing_mask_5, "suspicion_score"] += 1.0
    labeled.loc[timing_mask_1 | timing_mask_2 | timing_mask_4, "inhuman_timing"] = 1

    expected_acpl = pd.to_numeric(labeled["expected_acpl"], errors="coerce").fillna(0.0)
    expected_top1 = pd.to_numeric(labeled["expected_top1"], errors="coerce").fillna(0.0)
    engine_available = acpl.notna() & top1_pct.notna()
    maia_available = maia_own_agree.notna()

    engine_mask_1 = engine_available & (acpl < (expected_acpl * 0.60))
    engine_mask_2 = engine_available & (top1_pct > (expected_top1 + 0.18))
    engine_mask_3 = engine_available & (blunder_pct.fillna(1.0) < 0.02)
    engine_mask_4 = engine_available & (critical_top1_pct.fillna(0.0) > 0.85)
    engine_mask_5 = engine_mask_1 & engine_mask_2

    labeled.loc[engine_mask_1, "suspicion_score"] += 2.5
    labeled.loc[engine_mask_2, "suspicion_score"] += 2.5
    labeled.loc[engine_mask_3, "suspicion_score"] += 1.0
    labeled.loc[engine_mask_4, "suspicion_score"] += 1.0
    labeled.loc[engine_mask_5, "suspicion_score"] += 2.0
    labeled.loc[engine_mask_5, "inhuman_accuracy"] = 1

    maia_mask_1 = maia_available & (maia_human_likeness.fillna(0.0) < 0.35)
    maia_mask_2 = maia_available & (maia_own_agree.fillna(0.0) < 0.35)
    maia_mask_3 = maia_available & (maia_level_mismatch.fillna(0.0) > 250.0)
    maia_mask_4 = engine_available & maia_available & ((top1_pct.fillna(0.0) - maia_own_agree.fillna(0.0)) > 0.20)

    labeled.loc[maia_mask_1, "suspicion_score"] += 1.5
    labeled.loc[maia_mask_2, "suspicion_score"] += 1.0
    labeled.loc[maia_mask_3, "suspicion_score"] += 0.5
    labeled.loc[maia_mask_4, "suspicion_score"] += 1.5

    labeled["label"] = (labeled["suspicion_score"] >= label_threshold).astype(int)
    return labeled


def create_multi_game_labels(
    df: pd.DataFrame,
    *,
    min_games: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labeled = _ensure_player_column(df)

    agg_dict = {
        "game_count": ("game_id", "nunique"),
        "avg_suspicion": ("suspicion_score", "mean"),
        "max_suspicion": ("suspicion_score", "max"),
        "suspicious_games": ("label", "sum"),
    }
    if "acpl" in labeled.columns:
        agg_dict["avg_acpl"] = ("acpl", "mean")
    if "top1_pct" in labeled.columns:
        agg_dict["avg_top1"] = ("top1_pct", "mean")

    player_stats = labeled.groupby("player").agg(**agg_dict).reset_index()
    player_stats["suspicious_ratio"] = (
        player_stats["suspicious_games"] / player_stats["game_count"].replace(0, np.nan)
    ).fillna(0.0)
    player_stats["player_flag"] = (
        (player_stats["game_count"] >= min_games)
        & (
            (player_stats["suspicious_games"] >= 2)
            | (player_stats["suspicious_ratio"] >= 0.50)
            | (player_stats["avg_suspicion"] >= 4.5)
        )
    ).astype(int)

    if "avg_acpl" in player_stats.columns:
        low_acpl_mask = (player_stats["game_count"] >= min_games) & (player_stats["avg_acpl"].fillna(np.inf) < 35.0)
        player_stats.loc[low_acpl_mask, "player_flag"] = 1
    if "avg_top1" in player_stats.columns:
        high_top1_mask = (player_stats["game_count"] >= min_games) & (player_stats["avg_top1"].fillna(0.0) > 0.55)
        player_stats.loc[high_top1_mask, "player_flag"] = 1

    merged = labeled.merge(player_stats, on="player", how="left")
    merged["player_flag"] = merged["player_flag"].fillna(0).astype(int)
    merged["final_label"] = ((merged["label"] == 1) | (merged["player_flag"] == 1)).astype(int)
    return merged, player_stats
