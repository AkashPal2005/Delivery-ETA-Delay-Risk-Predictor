"""Shared inference service used by both FastAPI and Streamlit fallback mode."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from src.db import log_prediction
from src.features import build_inference_dataframe, classify_delay_risk

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@lru_cache(maxsize=2)
def load_models(model_dir: str = str(DEFAULT_MODEL_DIR)) -> dict[str, Any]:
    """Load quantile prediction pipelines and training metadata from disk."""
    base = Path(model_dir)
    q10 = joblib.load(base / "eta_q10.joblib")
    q50 = joblib.load(base / "eta_q50.joblib")
    q90 = joblib.load(base / "eta_q90.joblib")
    metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
    return {"q10": q10, "q50": q50, "q90": q90, "metrics": metrics}


def predict_eta(
    payload: dict[str, Any],
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    db_path: Path | str | None = None,
    save_to_db: bool = True,
) -> dict[str, Any]:
    """Run quantile inference, enforce monotonic bounds, and optionally log to SQLite."""
    bundle = load_models(str(model_dir))
    features_df = build_inference_dataframe(payload)
    distance_km = float(features_df["distance_km"].iloc[0])

    raw_low = float(bundle["q10"].predict(features_df)[0])
    raw_med = float(bundle["q50"].predict(features_df)[0])
    raw_high = float(bundle["q90"].predict(features_df)[0])

    # Quantiles trained independently can occasionally cross on edge inputs.
    eta_low, eta_median, eta_high = sorted(
        [max(5.0, raw_low), max(5.0, raw_med), max(5.0, raw_high)]
    )
    eta_low = round(eta_low, 1)
    eta_median = round(eta_median, 1)
    eta_high = round(eta_high, 1)

    delay_risk = classify_delay_risk(eta_median, eta_high)

    result = {
        "distance_km": round(distance_km, 2),
        "eta_low": eta_low,
        "eta_median": eta_median,
        "eta_high": eta_high,
        "delay_risk": delay_risk,
    }

    if save_to_db:
        log_id = log_prediction(
            {
                "distance_km": result["distance_km"],
                "traffic": payload["traffic"],
                "weather": payload["weather"],
                "city": payload["city_type"],
                "vehicle_type": payload["vehicle_type"],
                "order_hour": int(payload["order_hour"]),
                "multiple_deliveries": int(payload.get("multiple_deliveries", 1)),
                "eta_median": eta_median,
                "eta_low": eta_low,
                "eta_high": eta_high,
                "delay_risk": delay_risk,
            },
            db_path=db_path,
        )
        result["log_id"] = log_id

    return result
