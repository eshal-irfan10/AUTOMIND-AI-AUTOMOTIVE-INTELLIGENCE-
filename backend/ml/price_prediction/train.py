from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ml.data.listings_scraper import load_listings_csv

MODELS_DIR = Path(__file__).parent / "artifacts"
METRICS_PATH = MODELS_DIR / "metrics.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

FEATURE_COLUMNS = ["brand", "model", "year", "mileage_km", "fuel_type"]
TARGET_COLUMN = "price_pkr"


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["brand", "model", "fuel_type"],
            ),
            ("numeric", "passthrough", ["year", "mileage_km"]),
        ]
    )


def _model_candidates() -> dict[str, object]:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=18,
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror",
        ),
    }


def train_price_models(force: bool = False) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if METRICS_PATH.exists() and BEST_MODEL_PATH.exists() and not force:
        with open(METRICS_PATH, encoding="utf-8") as file:
            return json.load(file)

    df = pd.DataFrame(load_listings_csv())
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    df["year"] = df["year"].astype(int)
    df["mileage_km"] = df["mileage_km"].astype(int)
    df["price_pkr"] = df["price_pkr"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURE_COLUMNS],
        df[TARGET_COLUMN],
        test_size=0.2,
        random_state=42,
    )

    metrics: dict = {
        "dataset_rows": int(len(df)),
        "models": {},
        "best_model": None,
    }

    best_model_name = None
    best_mae = float("inf")
    best_pipeline = None

    for model_name, estimator in _model_candidates().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        mae = float(mean_absolute_error(y_test, predictions))
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = float(r2_score(y_test, predictions))

        metrics["models"][model_name] = {
            "mae_pkr": int(round(mae)),
            "rmse_pkr": int(round(rmse)),
            "r2_score": round(r2, 4),
        }

        joblib.dump(pipeline, MODELS_DIR / f"{model_name}.joblib")

        if mae < best_mae:
            best_mae = mae
            best_model_name = model_name
            best_pipeline = pipeline

    metrics["best_model"] = best_model_name
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return metrics


def load_best_model() -> Pipeline:
    if not BEST_MODEL_PATH.exists():
        train_price_models(force=True)
    return joblib.load(BEST_MODEL_PATH)


def load_all_models() -> dict[str, Pipeline]:
    train_price_models()
    models = {}
    for model_name in _model_candidates().keys():
        path = MODELS_DIR / f"{model_name}.joblib"
        if path.exists():
            models[model_name] = joblib.load(path)
    return models


def load_metrics() -> dict:
    train_price_models()
    with open(METRICS_PATH, encoding="utf-8") as file:
        return json.load(file)
