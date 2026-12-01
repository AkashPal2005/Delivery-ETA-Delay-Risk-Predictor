"""Streamlit frontend for Delivery ETA & Delay-Risk Predictor."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

from src.db import get_recent_predictions, get_traffic_stats, init_db
from src.predictor import load_models, predict_eta

API_URL = os.getenv("ETA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Delivery ETA & Delay-Risk Predictor",
    page_icon="🛵",
    layout="wide",
)


def call_predict(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Try FastAPI first; fall back to local inference if API server is not running."""
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=2.5)
        resp.raise_for_status()
        return resp.json(), "FastAPI Backend"
    except requests.RequestException:
        return predict_eta(payload, save_to_db=True), "Local Pipeline (Fallback)"


def fetch_stats() -> dict[str, Any]:
    """Load SQLite stats via FastAPI or direct SQLite fallback."""
    try:
        resp = requests.get(f"{API_URL}/stats", params={"limit": 15}, timeout=2.0)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        init_db()
        return {
            "traffic_stats": get_traffic_stats(),
            "recent_predictions": get_recent_predictions(limit=15),
        }


st.title("🛵 Delivery ETA & Delay-Risk Predictor")
st.caption(
    "Quantile Gradient Boosting (10th / 50th / 90th percentiles) • FastAPI • SQLite Analytics"
)

tab_predict, tab_sql, tab_benchmarks = st.tabs(
    ["Predict ETA", "SQLite Order Analytics", "Model Benchmarks"]
)

with tab_predict:
    col_form, col_result = st.columns([1.15, 1.0], gap="large")

    with col_form:
        st.subheader("Order & Route Inputs")
        input_mode = st.radio(
            "Distance Input Mode",
            ["Direct Distance (km)", "Restaurant & Customer GPS Coordinates"],
            horizontal=True,
        )

        with st.form("eta_form"):
            if input_mode == "Direct Distance (km)":
                distance_km = st.slider("Route Distance (km)", 0.5, 30.0, 6.5, step=0.5)
                rest_lat = rest_lon = deliv_lat = deliv_lon = None
            else:
                c1, c2 = st.columns(2)
                rest_lat = c1.number_input("Restaurant Latitude", value=12.914264, format="%.6f")
                rest_lon = c2.number_input("Restaurant Longitude", value=77.678400, format="%.6f")
                deliv_lat = c1.number_input("Delivery Latitude", value=12.974264, format="%.6f")
                deliv_lon = c2.number_input("Delivery Longitude", value=77.728400, format="%.6f")
                distance_km = None

            c3, c4, c5 = st.columns(3)
            traffic = c3.selectbox("Road Traffic", ["Low", "Medium", "High", "Jam"], index=2)
            weather = c4.selectbox(
                "Weather", ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms"], index=0
            )
            city_type = c5.selectbox("City Type", ["Metropolitan", "Urban", "Semi-Urban"], index=0)

            c6, c7, c8 = st.columns(3)
            vehicle_type = c6.selectbox(
                "Vehicle", ["motorcycle", "scooter", "electric_scooter"], index=0
            )
            order_hour = c7.slider("Order Hour (24h)", 0, 23, 19)
            prep_time_min = c8.slider("Prep Time (min)", 0, 45, 10)

            c9, c10, c11 = st.columns(3)
            multiple_deliveries = c9.selectbox("Batched Orders", [0, 1, 2, 3], index=1)
            delivery_person_ratings = c10.slider("Partner Rating", 2.5, 5.0, 4.6, step=0.1)
            delivery_person_age = c11.slider("Partner Age", 18, 55, 29)

            c12, c13, c14 = st.columns(3)
            vehicle_condition = c12.selectbox("Vehicle Condition", [0, 1, 2], index=1)
            is_weekend = c13.checkbox("Weekend", value=False)
            festival = c14.checkbox("Festival Day", value=False)

            submitted = st.form_submit_button("Predict Delivery ETA", type="primary", width="stretch")

    with col_result:
        st.subheader("Prediction & Delay Risk")
        if submitted:
            payload = {
                "distance_km": distance_km,
                "restaurant_lat": rest_lat,
                "restaurant_lon": rest_lon,
                "delivery_lat": deliv_lat,
                "delivery_lon": deliv_lon,
                "prep_time_min": prep_time_min,
                "delivery_person_age": delivery_person_age,
                "delivery_person_ratings": delivery_person_ratings,
                "vehicle_condition": vehicle_condition,
                "multiple_deliveries": multiple_deliveries,
                "order_hour": order_hour,
                "is_weekend": is_weekend,
                "festival": festival,
                "weather": weather,
                "traffic": traffic,
                "vehicle_type": vehicle_type,
                "city_type": city_type,
            }
            result, source = call_predict(payload)

            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated ETA (Median)", f"{result['eta_median']} min")
            m2.metric("80% Expected Range", f"{result['eta_low']} – {result['eta_high']} min")
            m3.metric("Haversine Distance", f"{result['distance_km']} km")

            risk = result["delay_risk"]
            if risk == "High":
                st.error(f"Delay Risk: **HIGH** (Upper bound reaches {result['eta_high']} min)")
            elif risk == "Medium":
                st.warning(f"Delay Risk: **MEDIUM** (Upper bound reaches {result['eta_high']} min)")
            else:
                st.success(f"Delay Risk: **LOW** (Expected under {result['eta_high']} min)")

            st.caption(f"Served via: {source} • Logged to SQLite (Row #{result.get('log_id', '-')})")
        else:
            st.info("Configure order parameters and click **Predict Delivery ETA** to see point estimate, 80% quantile interval, and risk level.")

with tab_sql:
    st.subheader("SQLite Prediction Logs (`GROUP BY` & Recent Orders)")
    stats_data = fetch_stats()
    traffic_rows = stats_data.get("traffic_stats", [])
    recent_rows = stats_data.get("recent_predictions", [])

    if traffic_rows:
        st.markdown("**Average Predicted ETA by Traffic Density (`GROUP BY traffic`)**")
        traffic_df = pd.DataFrame(traffic_rows)
        st.dataframe(traffic_df, width="stretch", hide_index=True)
        st.bar_chart(traffic_df.set_index("traffic")["avg_eta_min"])
    else:
        st.info("No predictions logged yet. Run a prediction in the first tab to populate SQLite.")

    if recent_rows:
        st.markdown("**Last 15 Logged Predictions**")
        st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)

with tab_benchmarks:
    st.subheader("Offline Model Evaluation (20% Holdout Test Set)")
    metrics = load_models()["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", f"{metrics['rows_raw']:,}")
    c2.metric("Cleaned Rows", f"{metrics['rows_cleaned']:,}")
    c3.metric("Test Rows", f"{metrics['test_rows']:,}")
    c4.metric("80% Interval Coverage", f"{metrics['interval_80_coverage'] * 100:.1f}%")

    bench_df = pd.DataFrame(metrics["benchmarks"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(bench_df, width="stretch", hide_index=True)
    st.json({"quantile_pinball_losses": metrics["quantile_losses"]})
