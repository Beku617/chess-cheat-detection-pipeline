from __future__ import annotations

import io
import os
import subprocess
import shutil
from pathlib import Path
from statistics import mean, median, pstdev

import chess
import chess.engine
import chess.pgn


DEFAULT_MULTIPV = 5
MAIA_LEVELS = [1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
DOWNLOAD_URL = "https://github.com/LeelaChessZero/lc0/releases"


def get_lc0_path() -> Path:
    candidates = [
        Path("engine/lc0.exe"),
        Path("engine/lc0"),
        Path("lc0-v0.32.1-windows-cpu-dnnl/lc0.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if discovered := shutil.which("lc0"):
        return Path(discovered)

    raise FileNotFoundError(
        "lc0 binary not found. Place it at engine/lc0 (Linux) or engine/lc0.exe (Windows), or install it from "
        f"{DOWNLOAD_URL}."
    )


def get_maia_weights_dir() -> Path:
    candidates = [
        Path("engine/maia_weights"),
        Path("maia-chess-master/maia_weights"),
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Maia weights directory not found. Expected engine/maia_weights.")


def pick_maia_level(elo: int) -> int:
    clamped = min(max(elo, MAIA_LEVELS[0]), MAIA_LEVELS[-1])
    return min(MAIA_LEVELS, key=lambda level: abs(level - clamped))


def load_game_from_pgn_text(pgn_text: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN text from parsed game cache.")
    return game


def _normalize_analysis_lines(info: object) -> list[dict[str, object]]:
    if isinstance(info, list):
        return [line for line in info if isinstance(line, dict)]
    if isinstance(info, dict):
        return [info]
    return []


def _move_rank(lines: list[dict[str, object]], move: chess.Move) -> int:
    for index, line in enumerate(lines, start=1):
        pv = line.get("pv") or []
        if pv and pv[0] == move:
            return index
    return len(lines) + 1


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def _max_top1_streak(move_details: list[dict[str, object]]) -> int:
    best = 0
    current = 0
    for detail in move_details:
        if int(detail["move_rank"]) == 1:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def normalize_maia_feature_names(
    features: dict[str, object],
    *,
    player_elo: int | None = None,
) -> dict[str, float | int]:
    normalized = dict(features)

    own_agree = float(normalized.get("maia_own_agree", normalized.get("maia_agree_pct", 0.0)) or 0.0)
    higher_agree = float(normalized.get("maia_higher_agree", 0.0) or 0.0)
    lower_agree = float(normalized.get("maia_lower_agree", 0.0) or 0.0)
    human_likeness = float(
        normalized.get(
            "maia_human_likeness",
            normalized.get("maia_agree_pct", normalized.get("maia_top3_pct", 0.0)),
        )
        or 0.0
    )

    player_level = int(player_elo if player_elo is not None else normalized.get("elo", normalized.get("player_elo", 0)) or 0)
    model_level = int(normalized.get("maia_model_elo", 0) or 0)
    level_mismatch = float(normalized.get("maia_level_mismatch", abs(player_level - model_level)) or 0.0)
    moves_analyzed = int(normalized.get("maia_moves_analyzed", 0) or 0)

    normalized["maia_own_agree"] = round(own_agree, 4)
    normalized["maia_higher_agree"] = round(higher_agree, 4)
    normalized["maia_lower_agree"] = round(lower_agree, 4)
    normalized["maia_human_likeness"] = round(human_likeness, 4)
    normalized["maia_level_mismatch"] = round(level_mismatch, 4)
    normalized["maia_moves_analyzed"] = moves_analyzed
    return normalized


class MaiaEngine:
    def __init__(self, lc0_path: str | Path | None = None, weights_dir: str | Path | None = None) -> None:
        self.lc0_path = Path(lc0_path) if lc0_path is not None else get_lc0_path()
        self.weights_dir = Path(weights_dir) if weights_dir is not None else get_maia_weights_dir()
        self.current_engine: chess.engine.SimpleEngine | None = None
        self.current_level: int | None = None

    def _weights_path(self, level: int) -> Path:
        weight_path = self.weights_dir / f"maia-{level}.pb.gz"
        if not weight_path.is_file():
            raise FileNotFoundError(f"Maia weights not found: {weight_path}")
        return weight_path

    def load_level(self, level: int) -> None:
        if self.current_engine is None:
            self.current_engine = chess.engine.SimpleEngine.popen_uci(
                str(self.lc0_path),
                stderr=subprocess.DEVNULL,
            )

        if self.current_level == level:
            return

        weight_path = self._weights_path(level)
        self.current_engine.configure(
            {
                "WeightsFile": os.path.abspath(weight_path),
                "Threads": 1,
                "MinibatchSize": 1,
                "MaxPrefetch": 0,
                "NNCacheSize": 200000,
            }
        )
        self.current_level = level

    def analyse(self, board: chess.Board, multipv: int = DEFAULT_MULTIPV) -> list[dict[str, object]]:
        if self.current_engine is None:
            raise RuntimeError("Maia engine has not been initialized.")
        limit = chess.engine.Limit(nodes=1)
        return _normalize_analysis_lines(self.current_engine.analyse(board, limit, multipv=multipv))

    def close(self) -> None:
        if self.current_engine is not None:
            self.current_engine.quit()
            self.current_engine = None
            self.current_level = None


def summarize_maia_move_details(
    move_details: list[dict[str, object]],
    model_elo: int,
    player_elo: int,
) -> dict[str, float | int]:
    if not move_details:
        return normalize_maia_feature_names(
            {
            "maia_model_elo": model_elo,
            "maia_agree_pct": 0.0,
            "maia_top3_pct": 0.0,
            "maia_top5_pct": 0.0,
            "maia_avg_rank": 0.0,
            "maia_median_rank": 0.0,
            "maia_rank_std": 0.0,
            "maia_outside_top5_count": 0,
            "maia_outside_top5_pct": 0.0,
            "maia_agree_count": 0,
            "maia_best_streak": 0,
            "maia_moves_analyzed": 0,
            },
            player_elo=player_elo,
        )

    ranks = [int(detail["move_rank"]) for detail in move_details]
    agree_count = sum(rank == 1 for rank in ranks)
    outside_top5_count = sum(rank > 5 for rank in ranks)
    move_count = len(move_details)

    return normalize_maia_feature_names(
        {
        "maia_model_elo": model_elo,
        "maia_agree_pct": round(agree_count / move_count, 4),
        "maia_top3_pct": round(sum(rank <= 3 for rank in ranks) / move_count, 4),
        "maia_top5_pct": round(sum(rank <= 5 for rank in ranks) / move_count, 4),
        "maia_avg_rank": round(_safe_mean([float(rank) for rank in ranks]), 3),
        "maia_median_rank": round(float(median(ranks)), 3),
        "maia_rank_std": round(_safe_std([float(rank) for rank in ranks]), 3),
        "maia_outside_top5_count": outside_top5_count,
        "maia_outside_top5_pct": round(outside_top5_count / move_count, 4),
        "maia_agree_count": agree_count,
        "maia_best_streak": _max_top1_streak(move_details),
        "maia_moves_analyzed": move_count,
        },
        player_elo=player_elo,
    )


def analyze_game_with_maia(
    game: chess.pgn.Game,
    player_color: chess.Color,
    skip_moves: int,
    player_elo: int,
    maia_engine: MaiaEngine,
    multipv: int = DEFAULT_MULTIPV,
) -> dict[str, object]:
    model_elo = pick_maia_level(player_elo)
    maia_engine.load_level(model_elo)

    board = game.board()
    player_move_index = 0
    move_details: list[dict[str, object]] = []

    for move in game.mainline_moves():
        if board.turn != player_color:
            board.push(move)
            continue

        player_move_index += 1
        actual_san = board.san(move)
        lines = maia_engine.analyse(board, multipv=multipv)
        rank = _move_rank(lines, move)
        best_move = lines[0].get("pv", [None])[0] if lines else None
        best_move_san = board.san(best_move) if isinstance(best_move, chess.Move) else ""

        board.push(move)

        if player_move_index <= skip_moves:
            continue

        move_details.append(
            {
                "player_move_index": player_move_index,
                "actual_move_san": actual_san,
                "maia_best_move_san": best_move_san,
                "move_rank": rank,
            }
        )

    return {
        "features": summarize_maia_move_details(
            move_details,
            model_elo=model_elo,
            player_elo=player_elo,
        ),
        "move_details": move_details,
    }
