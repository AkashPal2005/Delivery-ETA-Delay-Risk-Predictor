"""Data cleaning and domain feature engineering for Delivery ETA prediction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "delivery_person_age",
    "delivery_person_ratings",
    "vehicle_condition",
    "multiple_deliveries",
    "order_hour",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_rush_hour",
    "weather",
    "traffic",
    "vehicle_type",
    "city_type",
    "festival",
]

NUMERIC_FEATURES = [
    "distance_km",
    "prep_time_min",
    "delivery_person_age",
    "delivery_person_ratings",
    "vehicle_condition",
    "multiple_deliveries",
    "order_hour",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_rush_hour",
]

CATEGORICAL_FEATURES = [
    "weather",
    "traffic",
    "vehicle_type",
    "city_type",
    "festival",
]

TARGET_COLUMN = "time_taken_min"


def haversine_km(
    lat1: np.ndarray | pd.Series | float,
    lon1: np.ndarray | pd.Series | float,
    lat2: np.ndarray | pd.Series | float,
    lon2: np.ndarray | pd.Series | float,
) -> np.ndarray | float:
    """Compute great-circle distance in kilometers between lat/lon pairs."""
    earth_radius_km = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * (np.sin(dlon / 2.0) ** 2)
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_km * c


def _clean_string_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    return cleaned.replace({"NaN": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})


def _compute_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract order hour, cyclical sin/cos encodings, weekend, and prep time."""
    order_dt = pd.to_datetime(df["Order_Date"], format="%d-%m-%Y", errors="coerce")
    order_time = pd.to_timedelta(df["Time_Orderd"], errors="coerce")
    picked_time = pd.to_timedelta(df["Time_Order_picked"], errors="coerce")

    prep_minutes = (picked_time - order_time).dt.total_seconds() / 60.0
    # Handle pickups just after midnight for orders placed before midnight.
    prep_minutes = np.where(prep_minutes < 0, prep_minutes + 1440.0, prep_minutes)
    prep_minutes = np.where((prep_minutes >= 0) & (prep_minutes <= 60), prep_minutes, np.nan)

    order_hour = order_time.dt.components["hours"].astype(float)
    is_weekend = (order_dt.dt.dayofweek >= 5).astype(float)
    is_rush_hour = order_hour.isin([12, 13, 14, 19, 20, 21]).astype(float)

    df = df.copy()
    df["prep_time_min"] = prep_minutes
    df["order_hour"] = order_hour
    df["hour_sin"] = np.sin(2.0 * math.pi * order_hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * math.pi * order_hour / 24.0)
    df["is_weekend"] = is_weekend
    df["is_rush_hour"] = is_rush_hour
    return df


def clean_raw_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Kaggle delivery dataset and engineer model-ready features."""
    df = raw_df.copy()

    string_cols = [
        "Time_Orderd",
        "Time_Order_picked",
        "Order_Date",
        "Weatherconditions",
        "Road_traffic_density",
        "Type_of_vehicle",
        "Festival",
        "City_type",
        "Time_taken(min)",
    ]
    for col in string_cols:
        if col in df.columns:
            df[col] = _clean_string_series(df[col])

    df["weather"] = (
        df["Weatherconditions"]
        .astype(str)
        .str.replace("conditions", "", regex=False)
        .str.strip()
        .replace({"NaN": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})
    )
    df["traffic"] = df["Road_traffic_density"]
    df["vehicle_type"] = df["Type_of_vehicle"]
    df["city_type"] = df["City_type"].replace({"Metropolitian": "Metropolitan"})
    df["festival"] = df["Festival"]

    df[TARGET_COLUMN] = pd.to_numeric(
        df["Time_taken(min)"].astype(str).str.replace("(min)", "", regex=False).str.strip(),
        errors="coerce",
    )

    numeric_map = {
        "Delivery_person_Age": "delivery_person_age",
        "Delivery_person_Ratings": "delivery_person_ratings",
        "Vehicle_condition": "vehicle_condition",
        "multiple_deliveries": "multiple_deliveries",
        "Restaurant_latitude": "rest_lat",
        "Restaurant_longitude": "rest_lon",
        "Delivery_location_latitude": "deliv_lat",
        "Delivery_location_longitude": "deliv_lon",
    }
    for src_col, dst_col in numeric_map.items():
        df[dst_col] = pd.to_numeric(df[src_col], errors="coerce")

    # Guard against invalid placeholder coordinates (e.g. 0.0 or negative corruptions).
    valid_coords = (
        (df["rest_lat"].abs() > 1.0)
        & (df["rest_lon"].abs() > 1.0)
        & (df["deliv_lat"].abs() > 1.0)
        & (df["deliv_lon"].abs() > 1.0)
    )
    df = df.loc[valid_coords].copy()
    df["rest_lat"] = df["rest_lat"].abs()
    df["rest_lon"] = df["rest_lon"].abs()
    df["deliv_lat"] = df["deliv_lat"].abs()
    df["deliv_lon"] = df["deliv_lon"].abs()

    df["distance_km"] = haversine_km(
        df["rest_lat"], df["rest_lon"], df["deliv_lat"], df["deliv_lon"]
    )
    df = df[(df["distance_km"] > 0.1) & (df["distance_km"] <= 50.0)].copy()

    df = _compute_time_features(df)
    df = df.dropna(subset=[TARGET_COLUMN, "order_hour"]).copy()

    selected = df[FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)
    return selected


def build_inference_dataframe(payload: dict[str, Any]) -> pd.DataFrame:
    """Create a single-row feature DataFrame from API or UI input fields."""
    if payload.get("distance_km") is not None:
        distance_km = float(payload["distance_km"])
    else:
        distance_km = float(
            haversine_km(
                float(payload["restaurant_lat"]),
                float(payload["restaurant_lon"]),
                float(payload["delivery_lat"]),
                float(payload["delivery_lon"]),
            )
        )

    order_hour = int(payload["order_hour"])
    hour_sin = math.sin(2.0 * math.pi * order_hour / 24.0)
    hour_cos = math.cos(2.0 * math.pi * order_hour / 24.0)
    is_rush_hour = 1.0 if order_hour in {12, 13, 14, 19, 20, 21} else 0.0

    row = {
        "distance_km": distance_km,
        "prep_time_min": float(payload.get("prep_time_min", 10.0)),
        "delivery_person_age": float(payload.get("delivery_person_age", 29.0)),
        "delivery_person_ratings": float(payload.get("delivery_person_ratings", 4.6)),
        "vehicle_condition": float(payload.get("vehicle_condition", 1)),
        "multiple_deliveries": float(payload.get("multiple_deliveries", 1)),
        "order_hour": float(order_hour),
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "is_weekend": 1.0 if payload.get("is_weekend", False) else 0.0,
        "is_rush_hour": is_rush_hour,
        "weather": str(payload["weather"]),
        "traffic": str(payload["traffic"]),
        "vehicle_type": str(payload["vehicle_type"]),
        "city_type": str(payload["city_type"]),
        "festival": "Yes" if payload.get("festival", False) else "No",
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def classify_delay_risk(eta_median: float, eta_high: float) -> str:
    """Classify order delay risk based on predicted median and 90th-percentile ETA."""
    if eta_median >= 35.0 or eta_high >= 42.0:
        return "High"
    if eta_median >= 26.0 or eta_high >= 32.0:
        return "Medium"
    return "Low"
