from __future__ import annotations

import re
from pathlib import Path


ECO_RE = re.compile(r"^([A-E]\d{2})\s+(.*)$")
MOVE_NUMBER_RE = re.compile(r"^\d+\.{0,3}$")
INLINE_MOVE_RE = re.compile(r"^(\d+)\.(\.\.)?(.+)$")


def normalize_san(move: str) -> str:
    normalized = move.strip().replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    while normalized and normalized[-1] in "+#!?":
        normalized = normalized[:-1]
    return normalized


def tokenize_opening_line(move_line: str) -> list[str]:
    tokens: list[str] = []
    for raw_token in move_line.split():
        token = raw_token.strip()
        lower = token.lower()
        if lower.startswith("etc"):
            break

        inline_match = INLINE_MOVE_RE.match(token)
        if inline_match:
            remainder = inline_match.group(3).strip()
            if remainder:
                token = remainder
            else:
                continue

        if MOVE_NUMBER_RE.match(token):
            continue

        if token.endswith(","):
            cleaned = normalize_san(token.rstrip(","))
            if cleaned:
                tokens.append(cleaned)
            break

        cleaned = normalize_san(token.rstrip(",;"))
        if cleaned:
            tokens.append(cleaned)

    return tokens


def count_side_moves(moves: list[str]) -> tuple[int, int]:
    return len(moves[0::2]), len(moves[1::2])


def load_openings(path: str | Path) -> dict[str, dict[str, object]]:
    openings: dict[str, dict[str, object]] = {}
    current_eco: str | None = None

    with Path(path).open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            match = ECO_RE.match(line)
            if match:
                current_eco = match.group(1)
                openings[current_eco] = {
                    "eco": current_eco,
                    "name": match.group(2).strip(),
                    "moves_raw": "",
                    "san_moves": [],
                    "depth_white": 0,
                    "depth_black": 0,
                }
                continue

            if current_eco is None or not line[:1].isdigit():
                continue

            san_moves = tokenize_opening_line(line)
            depth_white, depth_black = count_side_moves(san_moves)
            openings[current_eco].update(
                {
                    "moves_raw": line,
                    "san_moves": san_moves,
                    "depth_white": depth_white,
                    "depth_black": depth_black,
                }
            )

    return openings


def count_matching_plies(actual_moves: list[str], opening_moves: list[str]) -> int:
    matched = 0
    for actual, expected in zip(actual_moves, opening_moves):
        if normalize_san(actual) != normalize_san(expected):
            break
        matched += 1
    return matched


def describe_opening_match(
    actual_moves: list[str],
    openings: dict[str, dict[str, object]],
    hinted_eco: str = "",
    hinted_name: str = "",
) -> dict[str, object]:
    def has_name_overlap(left: str, right: str) -> bool:
        if not left or not right:
            return False
        left_lower = left.lower()
        right_lower = right.lower()
        return left_lower in right_lower or right_lower in left_lower

    best_match: dict[str, object] = {
        "matched_eco": hinted_eco,
        "matched_name": hinted_name,
        "matched_moves_raw": "",
        "matched_san_moves": [],
        "matched_plies": 0,
        "matched_white_moves": 0,
        "matched_black_moves": 0,
    }

    for eco, entry in openings.items():
        opening_moves = list(entry.get("san_moves", []))
        if not opening_moves:
            continue

        matched_plies = count_matching_plies(actual_moves, opening_moves)
        if matched_plies == 0:
            continue

        current_score = (
            matched_plies,
            int(eco == hinted_eco),
            int(has_name_overlap(str(entry["name"]), hinted_name)),
            len(opening_moves),
        )
        best_score = (
            int(best_match["matched_plies"]),
            int(best_match["matched_eco"] == hinted_eco),
            int(has_name_overlap(str(best_match["matched_name"]), hinted_name)),
            len(best_match["matched_san_moves"]),
        )
        if current_score <= best_score:
            continue

        best_match = {
            "matched_eco": eco,
            "matched_name": entry["name"],
            "matched_moves_raw": entry["moves_raw"],
            "matched_san_moves": opening_moves,
            "matched_plies": matched_plies,
            "matched_white_moves": len(opening_moves[:matched_plies:2]),
            "matched_black_moves": len(opening_moves[1:matched_plies:2]),
        }

    return best_match
