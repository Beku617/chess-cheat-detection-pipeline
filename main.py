from __future__ import annotations

import argparse
from pathlib import Path

from src.batch_analysis import (
    analyze_games_batch,
    build_engine_features_csv,
    build_parsed_games_cache,
    load_parsed_games,
)
from src.build_dataset import build_feature_dataset
from src.combine_features import combine_all_features
from src.engine_analysis import get_stockfish_path
from src.labeling import create_multi_game_labels, create_synthetic_labels
from src.maia_analysis import MaiaEngine
from src.maia_batch import analyze_games_maia_batch, build_maia_features_csv
from src.parse_openings import load_openings
from src.parse_pgn import parse_pgn_file
from src.train import train_isolation_forest, train_supervised_models


DEFAULT_ANALYSIS_LIMIT: int | None = None
DEFAULT_ENGINE_DEPTH = 10
DEFAULT_ENGINE_THREADS = 2
DEFAULT_ENGINE_HASH_MB = 128


def save_step3_csv(df, output_path: Path) -> None:
    export_df = df.rename(
        columns={
            "color": "player_color",
            "elo": "player_elo",
            "opening": "opening_name",
            "mean_time": "avg_time",
            "cv_time": "cv",
            "moves_analyzed": "move_count",
        }
    )[
        [
            "game_id",
            "white_username",
            "black_username",
            "white_elo",
            "black_elo",
            "player_color",
            "player_elo",
            "result",
            "eco",
            "opening_name",
            "opening_skip",
            "avg_time",
            "std_time",
            "min_time",
            "max_time",
            "cv",
            "fast_move_pct",
            "move_count",
            "time_control",
        ]
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False)


def ensure_time_features_csv(
    time_features_path: Path,
    pgn_path: Path,
    openings_path: Path,
) -> None:
    if time_features_path.is_file():
        print("[2] Time features CSV found, skipping")
        return

    print("[2] Time features CSV missing, rebuilding Step 3 output...")
    openings = load_openings(openings_path)
    games = parse_pgn_file(pgn_path, max_games=None)
    df = build_feature_dataset(games, openings)
    save_step3_csv(df, time_features_path)
    print(f"    Saved {time_features_path.as_posix()} ({len(df)} rows)")


def load_or_build_parsed_games(
    parsed_games_path: Path,
    pgn_path: Path,
    openings_path: Path,
) -> list[dict[str, object]]:
    if parsed_games_path.is_file():
        return load_parsed_games(parsed_games_path)

    print("    Parsed game cache not found, building it from the PGN...")
    games = build_parsed_games_cache(
        pgn_path=pgn_path,
        openings_path=openings_path,
        parsed_games_path=parsed_games_path,
    )
    print(f"    Saved parsed cache -> {parsed_games_path.as_posix()}")
    return games


def resolve_input_path(raw_path: str | Path, fallback_dir: str | Path = "data") -> Path:
    requested = Path(raw_path)
    candidates = [requested]
    if not requested.is_absolute():
        candidates.append(Path(fallback_dir) / requested.name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Input file not found: tried {[candidate.as_posix() for candidate in candidates]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4-5 chess cheat detection pipeline.")
    parser.add_argument("--pgn", default="LittleCleanedAllData.pgn")
    parser.add_argument("--openings", default="Opening.txt")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_ANALYSIS_LIMIT,
        help="Optional cap on cached games to analyze. Omit or use 0 to analyze all games.",
    )
    parser.add_argument(
        "--skip-engine",
        action="store_true",
        help="Reuse an existing Stockfish CSV instead of running engine analysis.",
    )
    parser.add_argument("--stockfish", default=None, help="Optional path to the Stockfish binary.")
    parser.add_argument("--engine-depth", type=int, default=DEFAULT_ENGINE_DEPTH)
    parser.add_argument("--engine-threads", type=int, default=DEFAULT_ENGINE_THREADS)
    parser.add_argument("--engine-hash-mb", type=int, default=DEFAULT_ENGINE_HASH_MB)
    args = parser.parse_args()

    pgn_path = resolve_input_path(args.pgn)
    openings_path = resolve_input_path(args.openings)

    data_dir = Path("data")
    processed_dir = data_dir / "processed"
    time_features_path = data_dir / "features_step3.csv"
    engine_features_path = processed_dir / "engine_features.csv"
    engine_progress_path = processed_dir / "engine_analysis_progress.json"
    engine_merged_path = processed_dir / "engine_time_features.csv"
    parsed_games_path = processed_dir / "parsed_games.json"
    maia_progress_path = processed_dir / "maia_analysis_progress.json"
    maia_features_path = processed_dir / "maia_features.csv"
    combined_features_path = processed_dir / "combined_features.csv"
    combined_summary_path = processed_dir / "combined_summary.txt"
    labeled_dataset_path = processed_dir / "labeled_dataset.csv"
    final_labeled_dataset_path = processed_dir / "final_labeled_dataset.csv"
    models_dir = Path("models")

    print("=" * 60)
    print("  CHESS CHEAT DETECTION - Step 4/5 Pipeline")
    print("=" * 60)

    print("\n[1] Loading parsed games...")
    parsed_games = load_or_build_parsed_games(parsed_games_path, pgn_path, openings_path)
    parsed_games = parsed_games[: args.limit] if args.limit else parsed_games
    print(f"    {len(parsed_games)} games loaded")

    print()
    ensure_time_features_csv(time_features_path, pgn_path, openings_path)

    print("\n[3] Stockfish Engine Analysis")
    if args.skip_engine:
        if not engine_features_path.is_file():
            raise FileNotFoundError(
                "Cannot skip Stockfish analysis because data/processed/engine_features.csv was not found."
            )
        print("    Skipping Stockfish analysis (--skip-engine)")
    else:
        stockfish_path = Path(args.stockfish) if args.stockfish else get_stockfish_path()
        print(f"    Stockfish binary: {stockfish_path.as_posix()}")
        engine_results = analyze_games_batch(
            games_data=parsed_games,
            stockfish_path=stockfish_path,
            depth=args.engine_depth,
            threads=args.engine_threads,
            hash_mb=args.engine_hash_mb,
            progress_path=engine_progress_path,
        )
        engine_df, _ = build_engine_features_csv(
            engine_results=engine_results,
            time_features_path=time_features_path,
            engine_features_path=engine_features_path,
            merged_output_path=engine_merged_path,
        )
        print(f"    Saved engine_features.csv ({len(engine_df)} rows)")

    print("\n[4] Maia Human-Likeness Analysis")
    maia_engine = MaiaEngine()
    print("    Maia engine ready")
    maia_results = analyze_games_maia_batch(
        games_data=parsed_games,
        maia_engine=maia_engine,
        progress_path=maia_progress_path,
    )
    maia_df = build_maia_features_csv(maia_results, maia_features_path)
    print(f"    Saved maia_features.csv ({len(maia_df)} rows)")

    print("[5] Combining all features...")
    if not engine_features_path.is_file():
        raise FileNotFoundError(
            "Required file data/processed/engine_features.csv not found. "
            "Run the Stockfish step first, then rerun the Maia combine step."
        )
    time_df, engine_df, maia_df, combined_df = combine_all_features(
        time_features_path=time_features_path,
        engine_features_path=engine_features_path,
        maia_features_path=maia_features_path,
        output_path=combined_features_path,
        summary_path=combined_summary_path,
    )
    print(f"    Time features: {time_df.shape}")
    print(f"    Engine features: {engine_df.shape}")
    print(f"    Maia features: {maia_df.shape}")
    print(f"    Combined dataset: {combined_df.shape}")
    print("    Saved combined_features.csv")

    print("\n[A] Creating synthetic labels...")
    labeled_df = create_synthetic_labels(combined_df)
    labeled_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    labeled_df.to_csv(labeled_dataset_path, index=False)
    suspicious_games = int(labeled_df["label"].sum())
    clean_games = int((labeled_df["label"] == 0).sum())
    print(f"    Labels created: {clean_games} clean, {suspicious_games} suspicious")

    print("[B] Multi-game player analysis...")
    final_df, player_stats = create_multi_game_labels(labeled_df)
    flagged_players = int(player_stats["player_flag"].sum())
    print(f"    Multi-game analysis: {flagged_players}/{len(player_stats)} players flagged")

    # NOTE: Supervised training uses all 39k rows for time features.
    # Engine/Maia features are NaN for unanalyzed games and filled
    # with median. Isolation Forest runs on all rows using time features.
    # Supervised model quality improves as more games are analyzed.
    print("[C] Training supervised models...")
    final_df, supervised_summary = train_supervised_models(final_df, models_dir=models_dir)
    print(
        f"    Available features: {supervised_summary['dense_feature_count']}/"
        f"{supervised_summary['feature_count']} fully populated"
    )
    print(f"    Training set: {supervised_summary['train_size']} samples")
    for model_name, metrics in supervised_summary["model_metrics"].items():
        print(
            f"    Training {model_name}... "
            f"Accuracy: {metrics['accuracy']:.4f} "
            f"F1: {metrics['f1']:.4f}"
        )
    print(f"    Best model: {supervised_summary['best_model']}")

    print("[F] Training anomaly detector...")
    final_df, anomaly_summary = train_isolation_forest(final_df, models_dir=models_dir)
    final_df.to_csv(final_labeled_dataset_path, index=False)
    print(
        f"    Isolation Forest detected {anomaly_summary['anomaly_count']}/"
        f"{anomaly_summary['row_count']} anomalies "
        f"({anomaly_summary['anomaly_pct'] * 100:.1f}%)"
    )
    print("Step 5 COMPLETE.")


if __name__ == "__main__":
    main()
