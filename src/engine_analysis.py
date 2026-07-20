from __future__ import annotations

import io
import shutil
from pathlib import Path
from statistics import mean, median, pstdev

import chess
import chess.engine
import chess.pgn


DOWNLOAD_URL = "https://stockfishchess.org/download/"
MATE_SCORE_CP = 100000
DEFAULT_MULTIPV = 5
INACCURACY_THRESHOLD = 50
MISTAKE_THRESHOLD = 100
BLUNDER_THRESHOLD = 300
CRITICAL_MARGIN_THRESHOLD = 80


def get_stockfish_path() -> Path:
    candidates = [
        Path("engine/stockfish.exe"),
        Path("engine/stockfish"),
        Path("/usr/games/stockfish"),
        Path("/usr/local/bin/stockfish"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if discovered := shutil.which("stockfish"):
        return Path(discovered)

    raise FileNotFoundError(
        "Stockfish binary not found. Download it from "
        f"{DOWNLOAD_URL} and place it at engine/stockfish (Linux) or engine/stockfish.exe (Windows)."
    )


def open_stockfish_engine(
    stockfish_path: str | Path,
    threads: int,
    hash_mb: int,
) -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path))
    engine.configure({"Threads": threads, "Hash": hash_mb})
    return engine


def load_game_from_pgn_text(pgn_text: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("Could not parse PGN text from parsed game cache.")
    return game


def _score_to_cp(score: object | None, pov_color: chess.Color) -> int | None:
    if score is None:
        return None

    try:
        return score.pov(pov_color).score(mate_score=MATE_SCORE_CP)
    except Exception:
        return None


def _normalize_analysis_lines(info: object) -> list[dict[str, object]]:
    if isinstance(info, list):
        return [line for line in info if isinstance(line, dict)]
    if isinstance(info, dict):
        return [info]
    return []


def _move_rank_and_score(
    lines: list[dict[str, object]],
    move: chess.Move,
    pov_color: chess.Color,
) -> tuple[int, int | None]:
    for index, line in enumerate(lines, start=1):
        pv = line.get("pv") or []
        if pv and pv[0] == move:
            return index, _score_to_cp(line.get("score"), pov_color)
    return len(lines) + 1, None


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


def summarize_move_details(move_details: list[dict[str, object]]) -> dict[str, float | int]:
    if not move_details:
        return {
            "acpl": 0.0,
            "median_cp_loss": 0.0,
            "std_cp_loss": 0.0,
            "max_cp_loss": 0.0,
            "cp_loss_cv": 0.0,
            "top1_pct": 0.0,
            "top3_pct": 0.0,
            "top5_pct": 0.0,
            "avg_move_rank": 0.0,
            "blunder_count": 0,
            "mistake_count": 0,
            "inaccuracy_count": 0,
            "blunder_pct": 0.0,
            "mistake_pct": 0.0,
            "inaccuracy_pct": 0.0,
            "critical_count": 0,
            "critical_top1_pct": 0.0,
            "critical_acpl": 0.0,
            "max_top1_streak": 0,
            "moves_analyzed_engine": 0,
        }

    cp_losses = [float(detail["cp_loss"]) for detail in move_details]
    ranks = [int(detail["move_rank"]) for detail in move_details]
    critical_details = [detail for detail in move_details if bool(detail["critical"])]

    blunder_count = sum(loss >= BLUNDER_THRESHOLD for loss in cp_losses)
    mistake_count = sum(MISTAKE_THRESHOLD <= loss < BLUNDER_THRESHOLD for loss in cp_losses)
    inaccuracy_count = sum(INACCURACY_THRESHOLD <= loss < MISTAKE_THRESHOLD for loss in cp_losses)

    critical_losses = [float(detail["cp_loss"]) for detail in critical_details]
    critical_top1 = sum(int(detail["move_rank"]) == 1 for detail in critical_details)
    move_count = len(move_details)
    acpl = _safe_mean(cp_losses)
    std_cp_loss = _safe_std(cp_losses)

    return {
        "acpl": round(acpl, 3),
        "median_cp_loss": round(float(median(cp_losses)), 3),
        "std_cp_loss": round(std_cp_loss, 3),
        "max_cp_loss": round(max(cp_losses), 3),
        "cp_loss_cv": round(std_cp_loss / acpl, 4) if acpl > 0 else 0.0,
        "top1_pct": round(sum(rank == 1 for rank in ranks) / move_count, 4),
        "top3_pct": round(sum(rank <= 3 for rank in ranks) / move_count, 4),
        "top5_pct": round(sum(rank <= 5 for rank in ranks) / move_count, 4),
        "avg_move_rank": round(_safe_mean([float(rank) for rank in ranks]), 3),
        "blunder_count": blunder_count,
        "mistake_count": mistake_count,
        "inaccuracy_count": inaccuracy_count,
        "blunder_pct": round(blunder_count / move_count, 4),
        "mistake_pct": round(mistake_count / move_count, 4),
        "inaccuracy_pct": round(inaccuracy_count / move_count, 4),
        "critical_count": len(critical_details),
        "critical_top1_pct": round(critical_top1 / len(critical_details), 4) if critical_details else 0.0,
        "critical_acpl": round(_safe_mean(critical_losses), 3) if critical_losses else 0.0,
        "max_top1_streak": _max_top1_streak(move_details),
        "moves_analyzed_engine": move_count,
    }


def analyze_game_moves(
    game: chess.pgn.Game,
    player_color: chess.Color,
    skip_moves: int,
    engine: chess.engine.SimpleEngine,
    depth: int,
    multipv: int = DEFAULT_MULTIPV,
) -> dict[str, object]:
    board = game.board()
    limit = chess.engine.Limit(depth=depth)
    player_move_index = 0
    move_details: list[dict[str, object]] = []

    for move in game.mainline_moves():
        if board.turn != player_color:
            board.push(move)
            continue

        player_move_index += 1
        actual_san = board.san(move)
        before_lines = _normalize_analysis_lines(engine.analyse(board, limit, multipv=multipv))

        best_score = _score_to_cp(before_lines[0].get("score"), player_color) if before_lines else None
        second_score = _score_to_cp(before_lines[1].get("score"), player_color) if len(before_lines) > 1 else None
        move_rank, ranked_line_score = _move_rank_and_score(before_lines, move, player_color)
        best_move = before_lines[0].get("pv", [None])[0] if before_lines else None
        best_move_san = board.san(best_move) if isinstance(best_move, chess.Move) else ""

        board.push(move)
        after_info = engine.analyse(board, limit)
        after_score = _score_to_cp(after_info.get("score"), player_color)

        if after_score is not None:
            actual_score = after_score
        elif ranked_line_score is not None:
            actual_score = ranked_line_score
        else:
            actual_score = best_score

        cp_loss = 0.0
        if best_score is not None and actual_score is not None:
            cp_loss = max(float(best_score - actual_score), 0.0)

        critical_margin = 0.0
        if best_score is not None and second_score is not None:
            critical_margin = float(best_score - second_score)

        if player_move_index <= skip_moves:
            continue

        move_details.append(
            {
                "player_move_index": player_move_index,
                "actual_move_san": actual_san,
                "best_move_san": best_move_san,
                "move_rank": move_rank,
                "cp_loss": round(cp_loss, 3),
                "critical": critical_margin >= CRITICAL_MARGIN_THRESHOLD,
            }
        )

    return {
        "features": summarize_move_details(move_details),
        "move_details": move_details,
    }
