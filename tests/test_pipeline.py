"""Unit and integration tests for features, SQLite logging, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.db import get_recent_predictions, get_traffic_stats, init_db, log_prediction
from src.features import build_inference_dataframe, classify_delay_risk, haversine_km


def test_haversine_distance_reasonable() -> None:
    dist = haversine_km(12.914264, 77.678400, 12.974264, 77.728400)
    assert 8.0 < dist < 9.5


def test_build_inference_dataframe_from_coords() -> None:
    df = build_inference_dataframe(
        {
            "restaurant_lat": 12.914264,
            "restaurant_lon": 77.678400,
            "delivery_lat": 12.974264,
            "delivery_lon": 77.728400,
            "order_hour": 20,
            "weather": "Sunny",
            "traffic": "High",
            "vehicle_type": "motorcycle",
            "city_type": "Metropolitan",
        }
    )
    assert df.shape == (1, 16)
    assert df["is_rush_hour"].iloc[0] == 1.0


def test_sqlite_logging_and_group_by(tmp_path: Path) -> None:
    db_file = tmp_path / "test_eta.db"
    init_db(db_file)
    row_id = log_prediction(
        {
            "distance_km": 6.5,
            "traffic": "High",
            "weather": "Sunny",
            "city": "Metropolitan",
            "vehicle_type": "motorcycle",
            "order_hour": 19,
            "multiple_deliveries": 1,
            "eta_median": 28.5,
            "eta_low": 23.0,
            "eta_high": 34.0,
            "delay_risk": "Medium",
        },
        db_path=db_file,
    )
    assert row_id == 1
    stats = get_traffic_stats(db_file)
    assert len(stats) == 1
    assert stats[0]["traffic"] == "High"
    assert stats[0]["total_orders"] == 1
    recent = get_recent_predictions(limit=5, db_path=db_file)
    assert len(recent) == 1


def test_delay_risk_classification() -> None:
    assert classify_delay_risk(20.0, 25.0) == "Low"
    assert classify_delay_risk(28.0, 33.0) == "Medium"
    assert classify_delay_risk(36.0, 44.0) == "High"


def test_api_health_and_predict(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ETA_DB_PATH", str(tmp_path / "api_test.db"))
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    pred_resp = client.post(
        "/predict",
        json={
            "distance_km": 7.5,
            "prep_time_min": 10,
            "order_hour": 20,
            "weather": "Cloudy",
            "traffic": "Jam",
            "vehicle_type": "motorcycle",
            "city_type": "Metropolitan",
        },
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["eta_low"] <= body["eta_median"] <= body["eta_high"]
    assert body["delay_risk"] in {"Low", "Medium", "High"}

    stats_resp = client.get("/stats")
    assert stats_resp.status_code == 200
    assert len(stats_resp.json()["recent_predictions"]) == 1

    bench_resp = client.get("/benchmarks")
    assert bench_resp.status_code == 200
    assert "HistGradientBoosting (Median)" in bench_resp.json()["benchmarks"]
