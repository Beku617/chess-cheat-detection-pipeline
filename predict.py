from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.model import prepare_feature_frame


def load_json(path: str | Path) -> dict[str, object]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the saved cheat-detection model on a labeled dataset.")
    parser.add_argument("--input", default="data/processed/final_labeled_dataset.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    meta = load_json(models_dir / "gradient_boosting_meta.json")
    model = joblib.load(models_dir / "gradient_boosting_model.joblib")
    scaler = joblib.load(models_dir / "gradient_boosting_scaler.joblib")

    df = pd.read_csv(args.input, low_memory=False)
    feature_columns = list(meta["feature_columns"])
    medians = {key: float(value) for key, value in dict(meta["feature_medians"]).items()}

    if "player" not in df.columns:
        df["player"] = df.apply(
            lambda row: row["white_username"] if row["player_color"] == "white" else row["black_username"],
            axis=1,
        )

    feature_frame = prepare_feature_frame(df, feature_columns, medians)
    scaled_features = scaler.transform(feature_frame.values)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_features)[:, 1]
    else:
        probabilities = model.predict(scaled_features).astype(float)

    prediction_df = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "player": df["player"],
            "player_color": df["player_color"],
            "elo": df.get("player_elo", 0),
            "prediction": model.predict(scaled_features).astype(int),
            "probability": probabilities,
        }
    ).sort_values("probability", ascending=False)

    print(prediction_df.head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
