from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import pandas as pd

from src.engine_analysis import analyze_game_moves, load_game_from_pgn_text, open_stockfish_engine
from src.parse_openings import describe_opening_match, load_openings
from src.parse_pgn import parse_pgn_file


PROGRESS_EXCLUDE_KEYS = {"white_move_details", "black_move_details"}


def save_json(path: str | Path, payload: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_parsed_games(path: str | Path) -> list[dict[str, object]]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def build_parsed_games_cache(
    pgn_path: str | Path,
    openings_path: str | Path,
    parsed_games_path: str | Path,
) -> list[dict[str, object]]:
    openings = load_openings(openings_path)
    parsed_games = parse_pgn_file(pgn_path, max_games=None)
    cached_games: list[dict[str, object]] = []

    for game_id, game in enumerate(parsed_games):
        opening_match = describe_opening_match(
            actual_moves=list(game.get("san_moves", [])),
            openings=openings,
            hinted_eco=str(game.get("eco", "")),
            hinted_name=str(game.get("opening", "")),
        )
        cached_games.append(
            {
                "game_id": game_id,
                "white_username": str(game["white"]),
                "black_username": str(game["black"]),
                "white_elo": int(game["white_elo"]),
                "black_elo": int(game["black_elo"]),
                "result": str(game["result"]),
                "eco": str(game["eco"]),
                "opening_name": str(game["opening"]),
                "time_control": str(game["time_control"]),
                "skip_white": int(opening_match["matched_white_moves"]),
                "skip_black": int(opening_match["matched_black_moves"]),
                "white_time_spent": list(game["white_time_spent"]),
                "black_time_spent": list(game["black_time_spent"]),
                "pgn_text": str(game["pgn_text"]),
            }
        )

    save_json(parsed_games_path, cached_games)
    return cached_games


def load_engine_progress(path: str | Path) -> list[dict[str, object]]:
    progress_path = Path(path)
    if not progress_path.is_file():
        return []
    with progress_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_engine_progress(path: str | Path, results: list[dict[str, object]]) -> None:
    slim_results: list[dict[str, object]] = []
    for result in results:
        slim_result = {key: value for key, value in result.items() if key not in PROGRESS_EXCLUDE_KEYS}
        slim_results.append(slim_result)
    save_json(path, slim_results)


def analyze_games_batch(
    games_data: list[dict[str, object]],
    stockfish_path: str | Path,
    depth: int,
    threads: int,
    hash_mb: int,
    progress_path: str | Path,
) -> list[dict[str, object]]:
    existing_results = load_engine_progress(progress_path)
    progress_map = {int(result["game_id"]): result for result in existing_results}
    ordered_results: list[dict[str, object]] = []
    engine = open_stockfish_engine(stockfish_path, threads=threads, hash_mb=hash_mb)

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
            white_analysis = analyze_game_moves(
                white_game,
                chess.WHITE,
                skip_moves=skip_w,
                engine=engine,
                depth=depth,
            )

            black_game = load_game_from_pgn_text(str(game_info["pgn_text"]))
            black_analysis = analyze_game_moves(
                black_game,
                chess.BLACK,
                skip_moves=skip_b,
                engine=engine,
                depth=depth,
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
            save_engine_progress(
                progress_path,
                sorted(progress_map.values(), key=lambda item: int(item["game_id"])),
            )

            print(
                f"    Game {index}/{total_games}: "
                f"{game_info['white_username']}({game_info['white_elo']}) vs "
                f"{game_info['black_username']}({game_info['black_elo']}) | "
                f"ACPL W={result['white_features']['acpl']:.1f} "
                f"B={result['black_features']['acpl']:.1f} | "
                f"{elapsed_seconds:.0f}s"
            )
    finally:
        engine.quit()

    return ordered_results


def build_engine_features_csv(
    engine_results: list[dict[str, object]],
    time_features_path: str | Path,
    engine_features_path: str | Path,
    merged_output_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for result in engine_results:
        rows.append(
            {
                "game_id": int(result["game_id"]),
                "player_color": "white",
                **dict(result["white_features"]),
            }
        )
        rows.append(
            {
                "game_id": int(result["game_id"]),
                "player_color": "black",
                **dict(result["black_features"]),
            }
        )

    engine_df = pd.DataFrame.from_records(rows)
    engine_output_path = Path(engine_features_path)
    engine_output_path.parent.mkdir(parents=True, exist_ok=True)
    engine_df.to_csv(engine_output_path, index=False)

    time_df = pd.read_csv(time_features_path)
    merged_df = engine_df.merge(time_df, on=["game_id", "player_color"], how="left")

    time_columns = list(time_df.columns)
    engine_feature_columns = [column for column in engine_df.columns if column not in {"game_id", "player_color"}]
    merged_df = merged_df[
        ["game_id", "player_color"]
        + [column for column in time_columns if column not in {"game_id", "player_color"}]
        + engine_feature_columns
    ]

    merged_output = Path(merged_output_path)
    merged_output.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(merged_output, index=False)
    return engine_df, merged_df
