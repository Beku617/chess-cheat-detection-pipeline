from __future__ import annotations

import re
from pathlib import Path

import chess.pgn


CLOCK_RE = re.compile(r"%clk (\d+):(\d+):(\d+)")


def to_int(value: str) -> int:
    return int(value) if value.isdigit() else 0


def extract_clock_seconds(comment: str) -> int | None:
    match = CLOCK_RE.search(comment)
    if not match:
        return None
    h, m, s = map(int, match.groups())
    return h * 3600 + m * 60 + s


def calculate_time_spent(clocks: list[int]) -> list[int]:
    return [max(prev - curr, 0) for prev, curr in zip(clocks, clocks[1:])]


def parse_single_game(game: chess.pgn.Game) -> dict[str, object]:
    headers = game.headers
    white_clocks: list[int] = []
    black_clocks: list[int] = []
    san_moves: list[str] = []
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    ply_count = 0
    node = game
    board = game.board()

    while node.variations:
        next_node = node.variation(0)
        san = board.san(next_node.move)
        board.push(next_node.move)
        node = next_node
        ply_count += 1
        san_moves.append(san)
        clock = extract_clock_seconds(node.comment)
        if clock is None:
            continue
        (white_clocks if ply_count % 2 else black_clocks).append(clock)

    return {
        "site": headers.get("Site", ""),
        "white": headers.get("White", ""),
        "black": headers.get("Black", ""),
        "white_elo": to_int(headers.get("WhiteElo", "")),
        "black_elo": to_int(headers.get("BlackElo", "")),
        "result": headers.get("Result", ""),
        "eco": headers.get("ECO", ""),
        "opening": headers.get("Opening", ""),
        "time_control": headers.get("TimeControl", ""),
        "termination": headers.get("Termination", ""),
        "total_moves": ply_count,
        "pgn_text": game.accept(exporter).strip(),
        "san_moves": san_moves,
        "white_san_moves": san_moves[0::2],
        "black_san_moves": san_moves[1::2],
        "white_clocks": white_clocks,
        "black_clocks": black_clocks,
        "white_time_spent": calculate_time_spent(white_clocks),
        "black_time_spent": calculate_time_spent(black_clocks),
    }


def parse_pgn_file(path: str | Path, max_games: int | None = None) -> list[dict[str, object]]:
    games: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            games.append(parse_single_game(game))
            if len(games) % 500 == 0:
                print(f"  Parsed {len(games)} games...")
            if max_games and len(games) >= max_games:
                print(f"  Stopped at {max_games} games")
                break
    print(f"  Total games parsed: {len(games)}")
    return games
