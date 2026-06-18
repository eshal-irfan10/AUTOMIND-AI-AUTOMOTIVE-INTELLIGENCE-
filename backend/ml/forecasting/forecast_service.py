from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

from ml.forecasting.data import load_monthly_demand

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "forecast_metrics.json"
LSTM_MODEL_PATH = ARTIFACTS_DIR / "lstm_model.joblib"
LSTM_SCALER_PATH = ARTIFACTS_DIR / "lstm_scaler.joblib"
PROPHET_MODEL_PATH = ARTIFACTS_DIR / "prophet_model.joblib"

FORECAST_MONTHS_DEFAULT = 6
SEQUENCE_LENGTH = 6


def _seasonal_features(month_str: str, index: int) -> list[float]:
    month = pd.to_datetime(month_str).month
    return [
        float(index),
        float(month),
        float(np.sin(2 * np.pi * month / 12)),
        float(np.cos(2 * np.pi * month / 12)),
    ]


def _build_prophet_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for i, row in df.iterrows():
        x.append(_seasonal_features(row["month"], i))
        y.append(row["sales_count"])
    return np.array(x), np.array(y)


def _train_prophet_model(df: pd.DataFrame) -> Ridge:
    x, y = _build_prophet_features(df.reset_index(drop=True))
    model = Ridge(alpha=1.0)
    model.fit(x, y)
    return model


def _predict_prophet(model: Ridge, start_index: int, last_month: str, steps: int) -> list[float]:
    preds = []
    current = pd.to_datetime(last_month)
    for step in range(1, steps + 1):
        next_month = (current + pd.DateOffset(months=step)).strftime("%Y-%m")
        features = np.array([_seasonal_features(next_month, start_index + step)])
        preds.append(float(model.predict(features)[0]))
    return preds


def _build_lstm_sequences(values: np.ndarray, seq_len: int = SEQUENCE_LENGTH):
    x, y = [], []
    for i in range(len(values) - seq_len):
        x.append(values[i : i + seq_len])
        y.append(values[i + seq_len])
    return np.array(x), np.array(y)


def _train_lstm_model(values: np.ndarray) -> tuple[MLPRegressor, MinMaxScaler]:
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()
    x, y = _build_lstm_sequences(scaled)
    model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=800, random_state=42)
    model.fit(x, y)
    return model, scaler


def _predict_lstm(model: MLPRegressor, scaler: MinMaxScaler, history: np.ndarray, steps: int) -> list[float]:
    window = scaler.transform(history[-SEQUENCE_LENGTH:].reshape(-1, 1)).flatten().tolist()
    preds = []

    for _ in range(steps):
        seq = np.array(window[-SEQUENCE_LENGTH:]).reshape(1, -1)
        next_val = float(model.predict(seq)[0])
        window.append(next_val)
        preds.append(float(scaler.inverse_transform([[next_val]])[0][0]))

    return preds


def _future_months(last_month: str, steps: int) -> list[str]:
    dates = pd.date_range(start=pd.to_datetime(last_month), periods=steps + 1, freq="MS")
    return [d.strftime("%Y-%m") for d in dates[1:]]


def train_forecast_models(force: bool = False) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if METRICS_PATH.exists() and not force:
        with open(METRICS_PATH, encoding="utf-8") as file:
            return json.load(file)

    df = load_monthly_demand()
    train_df = df.iloc[:-6].copy()
    test_df = df.iloc[-6:].copy()
    values = train_df["sales_count"].astype(float).values

    prophet_model = _train_prophet_model(train_df)
    prophet_preds = _predict_prophet(
        prophet_model,
        len(train_df) - 1,
        train_df["month"].iloc[-1],
        6,
    )
    prophet_mae = int(mean_absolute_error(test_df["sales_count"], prophet_preds))
    prophet_rmse = int(np.sqrt(mean_squared_error(test_df["sales_count"], prophet_preds)))
    joblib.dump({"model": prophet_model, "type": "seasonal_ridge"}, PROPHET_MODEL_PATH)

    lstm_model, scaler = _train_lstm_model(values)
    lstm_preds = _predict_lstm(lstm_model, scaler, values, 6)
    lstm_mae = int(mean_absolute_error(test_df["sales_count"], lstm_preds))
    lstm_rmse = int(np.sqrt(mean_squared_error(test_df["sales_count"], lstm_preds)))
    joblib.dump(lstm_model, LSTM_MODEL_PATH)
    joblib.dump(scaler, LSTM_SCALER_PATH)

    metrics = {
        "historical_months": len(df),
        "holdout_months": 6,
        "models": {
            "prophet": {
                "label": "Prophet-style Seasonal Regression",
                "mae": prophet_mae,
                "rmse": prophet_rmse,
            },
            "lstm": {
                "label": "LSTM-style Neural Sequence Model",
                "mae": lstm_mae,
                "rmse": lstm_rmse,
            },
        },
        "best_model": "prophet" if prophet_mae <= lstm_mae else "lstm",
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return metrics


def get_demand_forecast(months_ahead: int = FORECAST_MONTHS_DEFAULT) -> dict:
    metrics = train_forecast_models()
    df = load_monthly_demand()

    prophet_artifact = joblib.load(PROPHET_MODEL_PATH)
    lstm_model = joblib.load(LSTM_MODEL_PATH)
    scaler = joblib.load(LSTM_SCALER_PATH)

    values = df["sales_count"].astype(float).values
    last_month = df["month"].iloc[-1]

    prophet_preds = _predict_prophet(
        prophet_artifact["model"],
        len(df) - 1,
        last_month,
        months_ahead,
    )
    lstm_preds = _predict_lstm(lstm_model, scaler, values, months_ahead)
    future_months = _future_months(last_month, months_ahead)

    historical = [
        {"month": row["month"], "sales_count": int(row["sales_count"])}
        for _, row in df.tail(18).iterrows()
    ]

    forecast_rows = []
    for i, month in enumerate(future_months):
        prophet_val = int(round(prophet_preds[i]))
        lstm_val = int(round(lstm_preds[i]))
        forecast_rows.append(
            {
                "month": month,
                "prophet_forecast": prophet_val,
                "lstm_forecast": lstm_val,
                "ensemble_forecast": int(round((prophet_val + lstm_val) / 2)),
            }
        )

    latest_sales = int(df["sales_count"].iloc[-1])
    next_month = forecast_rows[0]["ensemble_forecast"] if forecast_rows else latest_sales
    trend_pct = round(((next_month - latest_sales) / latest_sales) * 100, 1)

    return {
        "historical": historical,
        "forecast": forecast_rows,
        "metrics": metrics,
        "summary": {
            "latest_month": last_month,
            "latest_sales": latest_sales,
            "next_month_prediction": next_month,
            "trend_direction": "up" if trend_pct >= 0 else "down",
            "trend_pct": trend_pct,
            "best_model": metrics["best_model"],
        },
    }
