"""Lightweight SQLite persistence layer using standard SQL queries."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "eta_logs.db"


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve database path from explicit argument, ETA_DB_PATH env var, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("ETA_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row dictionary-like access."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str | None = None) -> None:
    """Create the prediction_logs table if it does not already exist."""
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS prediction_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        distance_km REAL NOT NULL,
        traffic TEXT NOT NULL,
        weather TEXT NOT NULL,
        city TEXT NOT NULL,
        vehicle_type TEXT NOT NULL,
        order_hour INTEGER NOT NULL,
        multiple_deliveries INTEGER NOT NULL,
        eta_median REAL NOT NULL,
        eta_low REAL NOT NULL,
        eta_high REAL NOT NULL,
        delay_risk TEXT NOT NULL
    );
    """
    with get_connection(db_path) as conn:
        conn.execute(create_table_sql)
        conn.commit()


def log_prediction(
    record: dict[str, Any],
    db_path: Path | str | None = None,
) -> int:
    """Insert a single ETA prediction record and return its new row id."""
    init_db(db_path)
    insert_sql = """
    INSERT INTO prediction_logs (
        created_at,
        distance_km,
        traffic,
        weather,
        city,
        vehicle_type,
        order_hour,
        multiple_deliveries,
        eta_median,
        eta_low,
        eta_high,
        delay_risk
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    created_at = record.get(
        "created_at",
        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    params = (
        created_at,
        float(record["distance_km"]),
        str(record["traffic"]),
        str(record["weather"]),
        str(record["city"]),
        str(record["vehicle_type"]),
        int(record["order_hour"]),
        int(record["multiple_deliveries"]),
        float(record["eta_median"]),
        float(record["eta_low"]),
        float(record["eta_high"]),
        str(record["delay_risk"]),
    )
    with get_connection(db_path) as conn:
        cursor = conn.execute(insert_sql, params)
        conn.commit()
        return int(cursor.lastrowid)


def get_traffic_stats(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Aggregate order counts and average predicted ETA grouped by traffic level."""
    init_db(db_path)
    stats_sql = """
    SELECT
        traffic,
        COUNT(*) AS total_orders,
        ROUND(AVG(eta_median), 1) AS avg_eta_min,
        ROUND(MIN(eta_low), 1) AS min_eta_low,
        ROUND(MAX(eta_high), 1) AS max_eta_high
    FROM prediction_logs
    GROUP BY traffic
    ORDER BY avg_eta_min DESC;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(stats_sql).fetchall()
    return [dict(row) for row in rows]


def get_recent_predictions(
    limit: int = 10,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Fetch the most recent logged predictions."""
    init_db(db_path)
    recent_sql = """
    SELECT
        id,
        created_at,
        distance_km,
        traffic,
        weather,
        city,
        vehicle_type,
        order_hour,
        eta_median,
        eta_low,
        eta_high,
        delay_risk
    FROM prediction_logs
    ORDER BY id DESC
    LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(recent_sql, (int(limit),)).fetchall()
    return [dict(row) for row in rows]
