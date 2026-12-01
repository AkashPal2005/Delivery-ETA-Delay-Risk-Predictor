"""FastAPI backend serving Delivery ETA predictions and SQLite analytics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from src.db import get_recent_predictions, get_traffic_stats, init_db
from src.predictor import load_models, predict_eta


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite schema on API startup."""
    init_db()
    yield


app = FastAPI(
    title="Delivery ETA & Delay-Risk API",
    version="1.0.0",
    description="Predicts delivery ETA with 80% quantile intervals and logs requests to SQLite.",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    """Validated input schema for ETA prediction requests."""

    distance_km: float | None = Field(default=None, gt=0.1, le=50.0)
    restaurant_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    restaurant_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    delivery_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    delivery_lon: float | None = Field(default=None, ge=-180.0, le=180.0)

    prep_time_min: float = Field(default=10.0, ge=0.0, le=60.0)
    delivery_person_age: int = Field(default=29, ge=18, le=65)
    delivery_person_ratings: float = Field(default=4.6, ge=1.0, le=5.0)
    vehicle_condition: int = Field(default=1, ge=0, le=3)
    multiple_deliveries: int = Field(default=1, ge=0, le=3)
    order_hour: int = Field(default=19, ge=0, le=23)
    is_weekend: bool = False
    festival: bool = False

    weather: Literal["Sunny", "Cloudy", "Fog", "Stormy", "Sandstorms", "Windy"] = "Sunny"
    traffic: Literal["Low", "Medium", "High", "Jam"] = "Medium"
    vehicle_type: Literal["motorcycle", "scooter", "electric_scooter"] = "motorcycle"
    city_type: Literal["Urban", "Metropolitan", "Semi-Urban"] = "Metropolitan"

    @model_validator(mode="after")
    def validate_location(self) -> "PredictionRequest":
        """Require either direct distance_km or complete restaurant/delivery coordinates."""
        has_distance = self.distance_km is not None
        coords = [
            self.restaurant_lat,
            self.restaurant_lon,
            self.delivery_lat,
            self.delivery_lon,
        ]
        has_coords = all(c is not None for c in coords)
        if not has_distance and not has_coords:
            raise ValueError(
                "Provide either 'distance_km' or all four GPS coordinate fields."
            )
        return self


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    """Predict delivery ETA range, classify delay risk, and log to SQLite."""
    return predict_eta(request.model_dump(), save_to_db=True)


@app.get("/stats")
def stats(limit: int = 10) -> dict:
    """Return SQLite aggregated traffic stats and recent prediction logs."""
    return {
        "traffic_stats": get_traffic_stats(),
        "recent_predictions": get_recent_predictions(limit=limit),
    }


@app.get("/benchmarks")
def benchmarks() -> dict:
    """Return offline model evaluation benchmarks and metadata."""
    return load_models()["metrics"]
