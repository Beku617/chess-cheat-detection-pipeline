from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.engine_analysis import get_stockfish_path
from src.maia_analysis import MAIA_LEVELS, get_lc0_path, get_maia_weights_dir


def resolve_project_file(name: str, fallback_dir: str | Path = "data") -> Path | None:
    candidates = [Path(name), Path(fallback_dir) / name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    errors: list[str] = []

    print("=" * 60)
    print("  RUNTIME PRE-FLIGHT CHECK")
    print("=" * 60)

    try:
        stockfish_path = get_stockfish_path()
        subprocess.run(
            [str(stockfish_path)],
            input="quit\n",
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        print(f"[PASS] Stockfish found: {stockfish_path.as_posix()}")
    except Exception as exc:
        errors.append(f"[FAIL] Stockfish unavailable: {exc}")

    try:
        lc0_path = get_lc0_path()
        print(f"[PASS] lc0 found: {lc0_path.as_posix()}")
    except Exception as exc:
        errors.append(f"[FAIL] lc0 unavailable: {exc}")

    try:
        weights_dir = get_maia_weights_dir()
        missing_weights = [
            (weights_dir / f"maia-{level}.pb.gz").as_posix()
            for level in MAIA_LEVELS
            if not (weights_dir / f"maia-{level}.pb.gz").is_file()
        ]
        if missing_weights:
            errors.extend(f"[FAIL] Missing Maia weight: {path}" for path in missing_weights)
        else:
            print(f"[PASS] Maia weights found: {weights_dir.as_posix()} ({len(MAIA_LEVELS)} files)")
    except Exception as exc:
        errors.append(f"[FAIL] Maia weights unavailable: {exc}")

    for filename in ["LittleCleanedAllData.pgn", "Opening.txt"]:
        resolved = resolve_project_file(filename)
        if resolved is None:
            errors.append(f"[FAIL] Missing data file: {filename} (checked project root and data/)")
        else:
            print(f"[PASS] {filename}: {resolved.as_posix()}")

    parsed_games_path = Path("data/processed/parsed_games.json")
    if parsed_games_path.is_file():
        print(f"[PASS] parsed games cache: {parsed_games_path.as_posix()}")
    else:
        errors.append(f"[FAIL] Missing parsed games cache: {parsed_games_path.as_posix()}")

    print()
    if errors:
        print("FIX THESE BEFORE RUNNING main.py:")
        for error in errors:
            print(error)
        sys.exit(1)

    print("[PASS] All runtime checks passed")


if __name__ == "__main__":
    main()
