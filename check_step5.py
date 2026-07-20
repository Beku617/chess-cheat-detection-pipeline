import importlib.util
import os
import sys

import numpy as np
import pandas as pd


if os.path.exists("data/processed/engine_features.csv"):
    print("=== engine_features.csv columns ===")
    print(pd.read_csv("data/processed/engine_features.csv").columns.tolist())
    print()
if os.path.exists("data/processed/maia_features.csv"):
    print("=== maia_features.csv columns ===")
    print(pd.read_csv("data/processed/maia_features.csv").columns.tolist())
    print()
if os.path.exists("data/features_step3.csv"):
    print("=== features_step3.csv columns ===")
    print(pd.read_csv("data/features_step3.csv").columns.tolist())
    print()
if os.path.exists("data/processed/combined_features.csv"):
    print("=== combined_features.csv columns ===")
    print(pd.read_csv("data/processed/combined_features.csv", low_memory=False).columns.tolist())
    print()


PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

errors: list[str] = []
warnings: list[str] = []


def print_header(title: str) -> None:
    print(f"\n{title}")


def file_size(path: str) -> str:
    return f"{os.path.getsize(path):,} bytes"


def has_all(df: pd.DataFrame, columns: list[str]) -> bool:
    return all(column in df.columns for column in columns)


def find_existing(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in df.columns]


print("=" * 60)
print("  STEP 5 PRE-FLIGHT CHECKLIST")
print("=" * 60)

# ------------------------------------------------------------
# CHECK 1: Required files exist
# ------------------------------------------------------------
print_header("[1] Required files")

required_files = {
    "data/features_step3.csv": "time features",
    "data/processed/engine_features.csv": "Stockfish features",
    "data/processed/maia_features.csv": "Maia features",
    "data/processed/parsed_games.json": "parsed games",
    "data/processed/combined_features.csv": "combined feature set",
}

for path, label in required_files.items():
    if os.path.exists(path):
        print(f"  {PASS} {label}: {path} ({file_size(path)})")
    else:
        print(f"  {FAIL} missing: {path} ({label})")
        errors.append(f"Missing file: {path}")

# ------------------------------------------------------------
# CHECK 2: Python package availability
# ------------------------------------------------------------
print_header("[2] Python packages")

required_packages = {
    "pandas": "data loading",
    "numpy": "numeric ops",
    "sklearn": "model training",
    "joblib": "model persistence",
}

for package, label in required_packages.items():
    if importlib.util.find_spec(package) is not None:
        print(f"  {PASS} {package} ({label})")
    else:
        print(f"  {FAIL} missing package: {package} ({label})")
        errors.append(f"Missing Python package: {package}")

# ------------------------------------------------------------
# CHECK 3: Load and validate features_step3.csv
# ------------------------------------------------------------
print_header("[3] features_step3.csv columns")

required_time_cols = [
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

df_time = None
if os.path.exists("data/features_step3.csv"):
    df_time = pd.read_csv("data/features_step3.csv")
    print(f"  Shape: {df_time.shape}")
    for col in required_time_cols:
        if col in df_time.columns:
            print(f"  {PASS} {col}")
        else:
            print(f"  {FAIL} missing column: {col}")
            errors.append(f"features_step3.csv missing column: {col}")

    wrong_names = ["mean_time", "cv_time", "elo", "game_index", "color"]
    for col in wrong_names:
        if col in df_time.columns:
            print(f"  {WARN} old column name still present: '{col}'")
            warnings.append(f"Legacy column present in features_step3.csv: {col}")

# ------------------------------------------------------------
# CHECK 4: engine_features.csv schema
# ------------------------------------------------------------
print_header("[4] engine_features.csv columns")

engine_core_cols = [
    "acpl",
    "top1_pct",
    "top3_pct",
    "blunder_pct",
    "critical_top1_pct",
    "max_top1_streak",
    "moves_analyzed_engine",
]
engine_legacy_keys = ["game_index", "color"]
engine_current_keys = ["game_id", "player_color"]

df_engine = None
if os.path.exists("data/processed/engine_features.csv"):
    df_engine = pd.read_csv("data/processed/engine_features.csv")
    print(f"  Shape: {df_engine.shape}")

    if has_all(df_engine, engine_legacy_keys):
        print("  [PASS] legacy merge keys present: game_index + color")
    elif has_all(df_engine, engine_current_keys):
        print("  [PASS] current merge keys present: game_id + player_color")
    else:
        print("  [FAIL] engine feature merge keys missing")
        errors.append("engine_features.csv missing usable merge keys")

    for col in engine_core_cols:
        if col in df_engine.columns:
            print(f"  {PASS} {col}")
        else:
            print(f"  {FAIL} missing column: {col}")
            errors.append(f"engine_features.csv missing column: {col}")

# ------------------------------------------------------------
# CHECK 5: maia_features.csv schema
# ------------------------------------------------------------
print_header("[5] maia_features.csv columns")

maia_key_cols = ["game_index", "player", "color", "elo"]
maia_expected_cols = [
    "maia_own_agree",
    "maia_higher_agree",
    "maia_lower_agree",
    "maia_human_likeness",
    "maia_level_mismatch",
]
maia_current_cols = [
    "maia_agree_pct",
    "maia_top3_pct",
    "maia_top5_pct",
    "maia_avg_rank",
    "maia_median_rank",
    "maia_rank_std",
    "maia_outside_top5_pct",
    "maia_best_streak",
    "maia_moves_analyzed",
]

df_maia = None
if os.path.exists("data/processed/maia_features.csv"):
    df_maia = pd.read_csv("data/processed/maia_features.csv")
    print(f"  Shape: {df_maia.shape}")

    for col in maia_key_cols:
        if col in df_maia.columns:
            print(f"  {PASS} {col}")
        else:
            print(f"  {FAIL} missing key column: {col}")
            errors.append(f"maia_features.csv missing key column: {col}")

    present_expected = find_existing(df_maia, maia_expected_cols)
    present_current = find_existing(df_maia, maia_current_cols)

    if present_expected:
        print(f"  {PASS} expected Maia feature names present: {present_expected}")
    else:
        print("  [WARN] expected Step 5 Maia names not present")
        warnings.append("maia_features.csv uses a different feature schema than the earlier Step 5 prompt")

    if present_current:
        print(f"  {PASS} current Maia feature names present: {present_current}")
    elif present_expected:
        print("  [PASS] usable Maia feature columns found in Step 5 schema")
    else:
        print("  [FAIL] no usable Maia feature columns found")
        errors.append("maia_features.csv missing usable Maia feature columns")

# ------------------------------------------------------------
# CHECK 6: Merge compatibility
# ------------------------------------------------------------
print_header("[6] Merge compatibility")

if df_time is not None and df_engine is not None:
    if has_all(df_engine, ["game_index", "color"]):
        df_engine_merge = df_engine.rename(columns={"game_index": "game_id", "color": "player_color"})
    else:
        df_engine_merge = df_engine.copy()

    time_ids = set(df_time["game_id"].unique()) if "game_id" in df_time.columns else set()
    engine_ids = set(df_engine_merge["game_id"].unique()) if "game_id" in df_engine_merge.columns else set()
    overlap = time_ids & engine_ids

    if overlap:
        print(f"  {PASS} game_id overlap between time+engine CSVs: {len(overlap)} games")
    else:
        print("  [FAIL] no game_id overlap between time and engine CSVs")
        errors.append("No game_id overlap between features_step3.csv and engine_features.csv")

if df_time is not None and df_maia is not None:
    if has_all(df_maia, ["game_index", "color"]):
        df_maia_merge = df_maia.rename(columns={"game_index": "game_id", "color": "player_color"})
    else:
        df_maia_merge = df_maia.copy()

    time_ids = set(df_time["game_id"].unique()) if "game_id" in df_time.columns else set()
    maia_ids = set(df_maia_merge["game_id"].unique()) if "game_id" in df_maia_merge.columns else set()
    overlap = time_ids & maia_ids

    if overlap:
        print(f"  {PASS} game_id overlap between time+Maia CSVs: {len(overlap)} games")
    else:
        print("  [FAIL] no game_id overlap between time and Maia CSVs")
        errors.append("No game_id overlap between features_step3.csv and maia_features.csv")

    if "player_color" in df_time.columns:
        values = sorted(df_time["player_color"].dropna().unique().tolist())
        if set(values) <= {"white", "black"}:
            print(f"  {PASS} player_color values: {values}")
        else:
            print(f"  {WARN} unexpected player_color values: {values}")
            warnings.append(f"Unexpected player_color values: {values}")

# ------------------------------------------------------------
# CHECK 7: Player column derivation
# ------------------------------------------------------------
print_header("[7] Player column derivation")

if df_time is not None:
    has_white = "white_username" in df_time.columns
    has_black = "black_username" in df_time.columns
    has_color = "player_color" in df_time.columns

    if has_white and has_black and has_color:
        print(f"  {PASS} white_username, black_username, player_color all present")
        test = df_time.head(10).copy()
        test["player"] = test.apply(
            lambda row: row["white_username"] if row["player_color"] == "white" else row["black_username"],
            axis=1,
        )
        nulls = int(test["player"].isnull().sum())
        if nulls == 0:
            print("  [PASS] player derivation test passed on first 10 rows")
        else:
            print(f"  [FAIL] player derivation produced {nulls} nulls")
            errors.append("Cannot derive player column from time CSV")
    else:
        missing = []
        if not has_white:
            missing.append("white_username")
        if not has_black:
            missing.append("black_username")
        if not has_color:
            missing.append("player_color")
        print(f"  [FAIL] cannot derive player column; missing {missing}")
        errors.append("Cannot derive player column")

if os.path.exists("data/processed/combined_features.csv"):
    df_combined = pd.read_csv("data/processed/combined_features.csv", low_memory=False)
    if "player" in df_combined.columns:
        print("  [PASS] combined_features.csv already contains player")
    else:
        print("  [WARN] combined_features.csv missing player; Fix 1 from Step 5 is still needed")
        warnings.append("combined_features.csv missing player column")

# ------------------------------------------------------------
# CHECK 8: Feature availability for training
# ------------------------------------------------------------
print_header("[8] Feature availability simulation")

time_features = ["avg_time", "std_time", "min_time", "max_time", "cv", "fast_move_pct", "move_count"]
elo_features = ["player_elo"]
engine_features = ["acpl", "top1_pct", "top3_pct", "blunder_pct", "critical_top1_pct", "max_top1_streak"]
maia_features = ["maia_own_agree", "maia_higher_agree", "maia_level_mismatch"]
maia_features_current = ["maia_agree_pct", "maia_top3_pct", "maia_avg_rank"]

if df_time is not None:
    available_time = find_existing(df_time, time_features)
    available_elo = find_existing(df_time, elo_features)
    time_status = PASS if len(available_time) == len(time_features) else WARN
    elo_status = PASS if len(available_elo) == len(elo_features) else FAIL
    print(f"  Time features: {len(available_time)}/{len(time_features)} available {time_status}")
    print(f"  ELO features:  {len(available_elo)}/{len(elo_features)} available {elo_status}")
    if len(available_elo) != len(elo_features):
        errors.append("player_elo missing from time features")

if df_engine is not None:
    available_engine = find_existing(df_engine, engine_features)
    engine_status = PASS if available_engine else WARN
    missing_rows = max(len(df_time) - len(df_engine), 0) if df_time is not None else 0
    print(f"  Engine features: {len(available_engine)}/{len(engine_features)} available {engine_status}")
    print(f"  Engine rows: {len(df_engine)} (NaN for remaining {missing_rows} player rows after left join)")

if df_maia is not None:
    available_maia_expected = find_existing(df_maia, maia_features)
    available_maia_current = find_existing(df_maia, maia_features_current)
    if available_maia_expected:
        print(f"  Maia features: {len(available_maia_expected)}/{len(maia_features)} expected Step 5 names available {PASS}")
    else:
        print(f"  Maia features: 0/{len(maia_features)} expected Step 5 names available {WARN}")
        warnings.append("Expected Maia Step 5 feature names are not all present")
    if available_maia_current:
        print(f"  Maia current schema features found: {available_maia_current}")

# ------------------------------------------------------------
# CHECK 9: Label simulation (time features only)
# ------------------------------------------------------------
print_header("[9] Label simulation (time features only)")

if df_time is not None:
    df_sim = df_time.copy()
    df_sim["suspicion_score"] = 0.0

    if "cv" in df_sim.columns:
        df_sim.loc[df_sim["cv"] < 0.25, "suspicion_score"] += 1.5
    if "fast_move_pct" in df_sim.columns:
        df_sim.loc[df_sim["fast_move_pct"] > 0.7, "suspicion_score"] += 1.5

    df_sim["label"] = (df_sim["suspicion_score"] >= 7).astype(int)
    suspicious = int(df_sim["label"].sum())
    clean = int((df_sim["label"] == 0).sum())

    print(f"  Time-only labels: {clean} clean, {suspicious} suspicious")
    if suspicious < 5:
        print("  [WARN] very few suspicious labels from time features alone")
        print(f"  [PASS] anomaly detection can still run on all {len(df_sim)} rows")
        warnings.append("Time-only rules produce very few suspicious labels")
    else:
        print("  [PASS] enough labels for a first supervised pass")

# ------------------------------------------------------------
# CHECK 10: Stockfish coverage threshold
# ------------------------------------------------------------
print_header("[10] Stockfish coverage threshold")

if df_time is not None and df_engine is not None:
    if has_all(df_engine, ["game_index", "color"]):
        df_engine_merge = df_engine.rename(columns={"game_index": "game_id", "color": "player_color"})
    else:
        df_engine_merge = df_engine.copy()

    if "acpl" in df_engine_merge.columns:
        engine_acpl = (
            df_engine_merge[["game_id", "player_color", "acpl"]]
            .drop_duplicates(subset=["game_id", "player_color"], keep="last")
        )
        coverage_df = df_time[["game_id", "player_color"]].merge(
            engine_acpl,
            on=["game_id", "player_color"],
            how="left",
        )
        covered_rows = int(coverage_df["acpl"].notna().sum())
        total_rows = int(len(coverage_df))
        coverage_ratio = (covered_rows / total_rows) if total_rows else 0.0
        print(f"  Stockfish ACPL coverage: {covered_rows}/{total_rows} player rows ({coverage_ratio:.1%})")
        if coverage_ratio < 0.50:
            print("  [FAIL] Stockfish coverage is below the required 50% threshold")
            errors.append(
                f"Stockfish coverage too low: {covered_rows}/{total_rows} player rows have non-null acpl"
            )
        else:
            print("  [PASS] Stockfish coverage meets the required 50% threshold")
    else:
        print("  [FAIL] engine_features.csv is missing acpl, cannot measure coverage")
        errors.append("engine_features.csv missing acpl for coverage check")

# ------------------------------------------------------------
# FINAL VERDICT
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("  VERDICT")
print("=" * 60)

if errors:
    print(f"\n  {FAIL} {len(errors)} blocking errors:")
    for error in errors:
        print(f"    - {error}")
    print("\n  Do not run Step 5 until these are fixed.")
    sys.exit(1)
else:
    if warnings:
        print(f"\n  {WARN} {len(warnings)} warnings (non-blocking):")
        for warning in warnings:
            print(f"    - {warning}")
        print()
    print(f"  {PASS} Safe to run Step 5.")
    print("  Run: python main.py")
