from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import pandas as pd

from src.maia_analysis import MaiaEngine, analyze_game_with_maia, load_game_from_pgn_text, normalize_maia_feature_names


PROGRESS_EXCLUDE_KEYS = {"white_move_details", "black_move_details"}


def save_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_maia_progress(path: str | Path) -> list[dict[str, object]]:
    progress_path = Path(path)
    if not progress_path.is_file():
        return []
    with progress_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_maia_progress(path: str | Path, results: list[dict[str, object]]) -> None:
    slim_results: list[dict[str, object]] = []
    for result in results:
        slim_result = {key: value for key, value in result.items() if key not in PROGRESS_EXCLUDE_KEYS}
        slim_results.append(slim_result)
    save_json(path, slim_results)


def analyze_games_maia_batch(
    games_data: list[dict[str, object]],
    maia_engine: MaiaEngine,
    progress_path: str | Path,
) -> list[dict[str, object]]:
    existing_results = load_maia_progress(progress_path)
    progress_map = {int(result["game_id"]): result for result in existing_results}
    ordered_results: list[dict[str, object]] = []

    try:
        total_games = len(games_data)
        for index, game_info in enumerate(games_data, start=1):
            game_id = int(game_info["game_id"])
            if game_id in progress_map and "white_features" in progress_map[game_id] and "black_features" in progress_map[game_id]:
                cached_result = progress_map[game_id]
                ordered_results.append(cached_result)
                print(
                    f"    Game {index}/{total_games}: "
                    f"{game_info['white_username']}({game_info['white_elo']}) vs "
                    f"{game_info['black_username']}({game_info['black_elo']}) | cached"
                )
                continue

            skip_w = int(game_info.get("skip_white", 3))
            skip_b = int(game_info.get("skip_black", 3))
            started_at = time.perf_counter()

            white_game = load_game_from_pgn_text(str(game_info["pgn_text"]))
            white_analysis = analyze_game_with_maia(
                white_game,
                chess.WHITE,
                skip_moves=skip_w,
                player_elo=int(game_info["white_elo"]),
                maia_engine=maia_engine,
            )

            black_game = load_game_from_pgn_text(str(game_info["pgn_text"]))
            black_analysis = analyze_game_with_maia(
                black_game,
                chess.BLACK,
                skip_moves=skip_b,
                player_elo=int(game_info["black_elo"]),
                maia_engine=maia_engine,
            )

            elapsed_seconds = time.perf_counter() - started_at
            result = {
                "game_id": game_id,
                "white_username": str(game_info["white_username"]),
                "black_username": str(game_info["black_username"]),
                "white_elo": int(game_info["white_elo"]),
                "black_elo": int(game_info["black_elo"]),
                "result": str(game_info["result"]),
                "eco": str(game_info["eco"]),
                "opening_name": str(game_info["opening_name"]),
                "time_control": str(game_info["time_control"]),
                "skip_white": skip_w,
                "skip_black": skip_b,
                "white_features": white_analysis["features"],
                "black_features": black_analysis["features"],
                "white_move_details": white_analysis["move_details"],
                "black_move_details": black_analysis["move_details"],
                "analysis_seconds": round(elapsed_seconds, 3),
            }

            progress_map[game_id] = result
            ordered_results.append(result)
            save_maia_progress(
                progress_path,
                sorted(progress_map.values(), key=lambda item: int(item["game_id"])),
            )

            print(
                f"    Game {index}/{total_games}: "
                f"{game_info['white_username']}({game_info['white_elo']}) vs "
                f"{game_info['black_username']}({game_info['black_elo']}) | "
                f"Maia agree: W={result['white_features']['maia_agree_pct']:.2f} "
                f"B={result['black_features']['maia_agree_pct']:.2f} | "
                f"{elapsed_seconds:.0f}s"
            )
    finally:
        maia_engine.close()

    return ordered_results


def build_maia_features_csv(
    maia_results: list[dict[str, object]],
    output_path: str | Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result in maia_results:
        white_features = normalize_maia_feature_names(
            dict(result["white_features"]),
            player_elo=int(result["white_elo"]),
        )
        black_features = normalize_maia_feature_names(
            dict(result["black_features"]),
            player_elo=int(result["black_elo"]),
        )
        rows.append(
            {
                "game_index": int(result["game_id"]),
                "player": str(result["white_username"]),
                "color": "white",
                "elo": int(result["white_elo"]),
                **white_features,
            }
        )
        rows.append(
            {
                "game_index": int(result["game_id"]),
                "player": str(result["black_username"]),
                "color": "black",
                "elo": int(result["black_elo"]),
                **black_features,
            }
        )

    maia_df = pd.DataFrame.from_records(rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    maia_df.to_csv(output, index=False)
    return maia_df
