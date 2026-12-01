"""Training and benchmarking pipeline for Delivery ETA prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_raw_dataframe,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "delivery_data.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation/scaling and categorical encoding."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_regression(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_all_models(
    data_path: Path | str = DEFAULT_DATA_PATH,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Clean dataset, benchmark Ridge vs RF vs Gradient Boosting, and save quantile models."""
    raw_df = pd.read_csv(data_path)
    df = clean_raw_dataframe(raw_df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    benchmarks: dict[str, dict[str, float]] = {}

    # 1. Baseline: Ridge Regression (Lectures 1-71)
    ridge_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=1.0, random_state=random_state)),
        ]
    )
    ridge_pipe.fit(X_train, y_train)
    benchmarks["Ridge Regression"] = evaluate_regression(y_test, ridge_pipe.predict(X_test))

    # 2. Random Forest Regressor
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    benchmarks["Random Forest"] = evaluate_regression(y_test, rf_pipe.predict(X_test))

    # 3. Histogram Gradient Boosting (Point Estimate + Quantile Intervals)
    hgb_mean_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=300,
                    learning_rate=0.06,
                    max_leaf_nodes=45,
                    min_samples_leaf=25,
                    random_state=random_state,
                ),
            ),
        ]
    )
    hgb_mean_pipe.fit(X_train, y_train)
    benchmarks["HistGradientBoosting (Mean)"] = evaluate_regression(
        y_test, hgb_mean_pipe.predict(X_test)
    )

    quantile_pipes: dict[str, Pipeline] = {}
    quantile_losses: dict[str, float] = {}
    for label, alpha in [("low", 0.10), ("median", 0.50), ("high", 0.90)]:
        q_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=alpha,
                        max_iter=300,
                        learning_rate=0.06,
                        max_leaf_nodes=45,
                        min_samples_leaf=25,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        q_pipe.fit(X_train, y_train)
        q_preds = q_pipe.predict(X_test)
        quantile_pipes[label] = q_pipe
        quantile_losses[f"pinball_q{int(alpha * 100)}"] = round(
            float(mean_pinball_loss(y_test, q_preds, alpha=alpha)), 3
        )
        if label == "median":
            benchmarks["HistGradientBoosting (Median)"] = evaluate_regression(y_test, q_preds)

    pred_low = quantile_pipes["low"].predict(X_test)
    pred_high = quantile_pipes["high"].predict(X_test)
    interval_coverage = float(np.mean((y_test.to_numpy() >= pred_low) & (y_test.to_numpy() <= pred_high)))

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(quantile_pipes["low"], out_dir / "eta_q10.joblib")
    joblib.dump(quantile_pipes["median"], out_dir / "eta_q50.joblib")
    joblib.dump(quantile_pipes["high"], out_dir / "eta_q90.joblib")
    joblib.dump(hgb_mean_pipe, out_dir / "eta_mean.joblib")

    metadata = {
        "rows_raw": int(len(raw_df)),
        "rows_cleaned": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_columns": FEATURE_COLUMNS,
        "benchmarks": benchmarks,
        "quantile_losses": quantile_losses,
        "interval_80_coverage": round(interval_coverage, 4),
        "categories": {
            col: sorted(df[col].dropna().unique().tolist())
            for col in CATEGORICAL_FEATURES
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    summary = train_all_models()
    print(json.dumps(summary, indent=2))
