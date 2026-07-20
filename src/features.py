from __future__ import annotations

from typing import Optional

import numpy as np

ELO_BRACKETS = {
    (0, 800): {"expected_mean": 2.5, "expected_std": 3.0},
    (800, 1000): {"expected_mean": 3.0, "expected_std": 3.5},
    (1000, 1200): {"expected_mean": 3.5, "expected_std": 4.0},
    (1200, 1400): {"expected_mean": 4.0, "expected_std": 4.5},
    (1400, 1600): {"expected_mean": 4.5, "expected_std": 5.0},
    (1600, 1800): {"expected_mean": 5.0, "expected_std": 5.5},
    (1800, 2000): {"expected_mean": 5.5, "expected_std": 6.0},
    (2000, 2200): {"expected_mean": 6.0, "expected_std": 6.5},
    (2200, 2400): {"expected_mean": 6.5, "expected_std": 7.0},
    (2400, 2600): {"expected_mean": 7.0, "expected_std": 7.5},
    (2600, 3201): {"expected_mean": 7.5, "expected_std": 8.0},
}


def matched_moves_to_time_skip(matched_side_moves: int) -> int:
    return max(matched_side_moves - 1, 0)


def compute_time_features(time_spent: list[int], skip_moves: int = 5) -> Optional[dict[str, float]]:
    analyzed = time_spent[skip_moves:]
    if len(analyzed) < 5:
        return None

    arr = np.array(analyzed, dtype=float)
    diffs = np.abs(np.diff(arr)) if len(arr) > 1 else np.array([], dtype=float)

    mean_time = float(np.mean(arr))
    std_time = float(np.std(arr))
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))

    return {
        "mean_time": round(mean_time, 3),
        "std_time": round(std_time, 3),
        "median_time": round(float(np.median(arr)), 3),
        "min_time": round(float(np.min(arr)), 3),
        "max_time": round(float(np.max(arr)), 3),
        "cv_time": round(std_time / mean_time, 4) if mean_time > 0 else 0.0,
        "fast_move_pct": round(float(np.mean(arr < 2)), 4),
        "instant_move_pct": round(float(np.mean(arr == 0)), 4),
        "slow_move_pct": round(float(np.mean(arr > 10)), 4),
        "mean_time_diff": round(float(np.mean(diffs)), 3) if len(diffs) else 0.0,
        "std_time_diff": round(float(np.std(diffs)), 3) if len(diffs) else 0.0,
        "q25_time": round(q25, 3),
        "q75_time": round(q75, 3),
        "iqr_time": round(q75 - q25, 3),
        "total_time_used": round(float(np.sum(arr)), 3),
        "moves_analyzed": int(len(arr)),
    }


def get_elo_bracket(elo: int) -> dict[str, float]:
    for (low, high), stats in ELO_BRACKETS.items():
        if low <= elo < high:
            return stats
    return {"expected_mean": 5.0, "expected_std": 5.0}


def compute_elo_normalized_features(features: dict[str, float], elo: int) -> dict[str, float]:
    bracket = get_elo_bracket(elo)
    expected_mean = bracket["expected_mean"]
    expected_std = bracket["expected_std"]

    return {
        "elo_bracket_expected_mean": expected_mean,
        "elo_bracket_expected_std": expected_std,
        "mean_deviation_from_bracket": round(features["mean_time"] - expected_mean, 3),
        "mean_ratio_to_bracket": round(features["mean_time"] / expected_mean, 4)
        if expected_mean > 0
        else 1.0,
        "std_deviation_from_bracket": round(features["std_time"] - expected_std, 3),
        "std_ratio_to_bracket": round(features["std_time"] / expected_std, 4)
        if expected_std > 0
        else 1.0,
    }


def extract_game_features(
    game: dict[str, object],
    openings: dict[str, dict[str, object]],
) -> list[Optional[dict[str, object]]]:
    from src.parse_openings import describe_opening_match

    eco = str(game.get("eco", ""))
    opening_name = str(game.get("opening", ""))
    opening_match = describe_opening_match(
        actual_moves=list(game.get("san_moves", [])),
        openings=openings,
        hinted_eco=eco,
        hinted_name=opening_name,
    )
    records: list[Optional[dict[str, object]]] = []

    for color in ("white", "black"):
        time_spent = list(game[f"{color}_time_spent"])
        elo = int(game[f"{color}_elo"])
        opening_skip = int(opening_match[f"matched_{color}_moves"])
        time_spent_skip = matched_moves_to_time_skip(opening_skip)
        time_features = compute_time_features(time_spent, skip_moves=time_spent_skip)
        if time_features is None:
            records.append(None)
            continue

        combined = {
            "player": str(game[color]),
            "color": color,
            "elo": elo,
            "eco": eco,
            "opening": opening_name,
            "time_control": str(game.get("time_control", "")),
            "total_game_moves": int(game["total_moves"]),
            "opening_skip": opening_skip,
            "time_spent_skip": time_spent_skip,
            "matched_opening_eco": str(opening_match["matched_eco"]),
            "matched_opening_name": str(opening_match["matched_name"]),
            "matched_opening_moves": str(opening_match["matched_moves_raw"]),
            "matched_opening_plies": int(opening_match["matched_plies"]),
            **time_features,
            **compute_elo_normalized_features(time_features, elo),
        }
        records.append(combined)

    return records
