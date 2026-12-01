# Delivery ETA & Delay-Risk Predictor

An end-to-end Machine Learning system that predicts food delivery duration with **80% prediction intervals (Quantile Gradient Boosting)**, classifies delay risk, serves predictions via **FastAPI**, logs requests to **SQLite**, and provides an interactive **Streamlit** dashboard.

## Architecture

```text
Streamlit UI (app.py)
   │  POST /predict, GET /stats
   ▼
FastAPI Backend (src/api.py)
   ├──► Feature Engineering + Scikit-Learn Quantile Pipelines (models/*.joblib)
   └──► SQLite Prediction Logs & GROUP BY Analytics (data/eta_logs.db)
```

> **Deployment-friendly fallback:** If the FastAPI service is unreachable (for example, when hosted standalone on Streamlit Community Cloud), `app.py` automatically falls back to direct local inference and SQLite logging.

## Key Engineering Highlights
- **Geospatial & Cyclical Features (`src/features.py`):** Computes Haversine distance from restaurant/customer GPS coordinates, preparation delay (`Time_Order_picked - Time_Orderd`), rush-hour flags, and cyclical $\sin/\cos$ hour encodings.
- **Model Progression (`src/train.py`):** Benchmarks **Ridge Regression** (baseline) against **Random Forest** and **HistGradientBoostingRegressor** using `ColumnTransformer` + `Pipeline`.
- **Uncertainty Quantification:** Trains three quantile models ($\alpha = 0.10, 0.50, 0.90$) to output an 80% expected ETA interval (e.g., `23.5 – 34.0 min`) and classify `Low / Medium / High` delay risk.
- **SQLite Analytics (`src/db.py`):** Persists prediction requests and computes `GROUP BY traffic` aggregates using parameterized SQL queries.

## Quick Start

1. **Activate virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Train models & generate evaluation metrics**
   ```bash
   python -m src.train
   ```

3. **Run FastAPI backend**
   ```bash
   uvicorn src.api:app --reload --port 8000
   ```

4. **Run Streamlit frontend** *(in a second terminal)*
   ```bash
   streamlit run app.py
   ```

5. **Run tests**
   ```bash
   pytest -v
   ```
