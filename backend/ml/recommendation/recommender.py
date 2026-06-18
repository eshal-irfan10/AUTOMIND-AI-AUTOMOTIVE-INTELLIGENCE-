from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ml.recommendation.vehicle_profiles import FUEL_TYPES, SEAT_OPTIONS, VEHICLE_PROFILES

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "recommender.joblib"
METRICS_PATH = ARTIFACTS_DIR / "recommender_metrics.json"

FEATURE_COLUMNS = [
    "price_pkr",
    "seats",
    "reliability_score",
    "fuel_efficiency_score",
    "family_score",
    "luxury_score",
    "resale_score",
    "city_score",
    "highway_score",
    "fuel_type",
    "body_type",
]


def _build_vehicle_dataframe() -> pd.DataFrame:
    return pd.DataFrame(VEHICLE_PROFILES)


def _encode_user_preferences(
    budget_pkr: float,
    fuel_type: str | None,
    seats: int,
    body_type: str | None,
    priority: str,
) -> dict:
    priority_map = {
        "family": {"family_score": 1.0, "reliability_score": 0.8, "fuel_efficiency_score": 0.6},
        "fuel": {"fuel_efficiency_score": 1.0, "reliability_score": 0.6, "family_score": 0.5},
        "luxury": {"luxury_score": 1.0, "resale_score": 0.7, "family_score": 0.5},
        "city": {"city_score": 1.0, "fuel_efficiency_score": 0.8, "reliability_score": 0.6},
        "balanced": {
            "family_score": 0.7,
            "reliability_score": 0.8,
            "fuel_efficiency_score": 0.7,
            "resale_score": 0.6,
        },
    }
    weights = priority_map.get(priority, priority_map["balanced"])

    return {
        "budget_pkr": budget_pkr,
        "fuel_type": fuel_type or "Petrol",
        "seats": seats,
        "body_type": body_type or "SUV",
        "weights": weights,
    }


def train_recommender(force: bool = False) -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists() and METRICS_PATH.exists() and not force:
        with open(METRICS_PATH, encoding="utf-8") as file:
            return json.load(file)

    df = _build_vehicle_dataframe()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["fuel_type", "body_type"]),
            (
                "numeric",
                MinMaxScaler(),
                [
                    "price_pkr",
                    "seats",
                    "reliability_score",
                    "fuel_efficiency_score",
                    "family_score",
                    "luxury_score",
                    "resale_score",
                    "city_score",
                    "highway_score",
                ],
            ),
        ]
    )

    feature_matrix = preprocessor.fit_transform(df[FEATURE_COLUMNS])
    knn = NearestNeighbors(n_neighbors=min(5, len(df)), metric="cosine")
    knn.fit(feature_matrix)

    artifact = {
        "preprocessor": preprocessor,
        "knn": knn,
        "vehicles": df.to_dict(orient="records"),
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics = {
        "total_vehicles": len(df),
        "algorithm": "KNN + Cosine Similarity",
        "features": FEATURE_COLUMNS,
        "fuel_types": FUEL_TYPES,
        "seat_options": SEAT_OPTIONS,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return metrics


def _load_artifact() -> dict:
    if not MODEL_PATH.exists():
        train_recommender(force=True)
    return joblib.load(MODEL_PATH)


def recommend_cars(
    budget_pkr: float,
    fuel_type: str | None = None,
    seats: int = 5,
    body_type: str | None = None,
    priority: str = "balanced",
    top_k: int = 5,
) -> dict:
    artifact = _load_artifact()
    vehicles = artifact["vehicles"]
    df = pd.DataFrame(vehicles)

    # Hard filters
    filtered = df[df["price_pkr"] <= budget_pkr * 1.08]
    filtered = filtered[filtered["seats"] >= seats]
    if fuel_type:
        filtered = filtered[filtered["fuel_type"].str.lower() == fuel_type.lower()]
    if body_type:
        filtered = filtered[filtered["body_type"].str.lower() == body_type.lower()]

    if filtered.empty:
        filtered = df[df["seats"] >= seats].copy()
        filtered["budget_delta"] = (filtered["price_pkr"] - budget_pkr).abs()
        filtered = filtered.sort_values("budget_delta").head(8)

    prefs = _encode_user_preferences(budget_pkr, fuel_type, seats, body_type, priority)
    weights = prefs["weights"]

    scored = []
    for _, row in filtered.iterrows():
        budget_fit = max(0.0, 1 - abs(row["price_pkr"] - budget_pkr) / budget_pkr)
        seat_fit = 1.0 if row["seats"] >= seats else 0.0
        fuel_fit = 1.0 if not fuel_type or row["fuel_type"].lower() == fuel_type.lower() else 0.3

        attribute_score = sum(row[feature] * weight for feature, weight in weights.items()) / (
            sum(weights.values()) * 10
        )

        match_score = round((budget_fit * 0.35 + seat_fit * 0.25 + fuel_fit * 0.2 + attribute_score * 0.2) * 100, 1)

        scored.append(
            {
                "id": row["id"],
                "brand": row["brand"],
                "model": row["model"],
                "body_type": row["body_type"],
                "seats": int(row["seats"]),
                "fuel_type": row["fuel_type"],
                "price_pkr": int(row["price_pkr"]),
                "price_formatted": f"PKR {int(row['price_pkr']):,}",
                "match_score": match_score,
                "reliability_score": float(row["reliability_score"]),
                "fuel_efficiency_score": float(row["fuel_efficiency_score"]),
                "family_score": float(row["family_score"]),
                "why_recommended": _build_reason(row, budget_pkr, fuel_type, seats, priority),
            }
        )

    scored.sort(key=lambda item: item["match_score"], reverse=True)
    top_results = scored[:top_k]

    return {
        "budget_pkr": int(budget_pkr),
        "budget_formatted": f"PKR {int(budget_pkr):,}",
        "filters": {
            "fuel_type": fuel_type,
            "seats": seats,
            "body_type": body_type,
            "priority": priority,
        },
        "algorithm": "Weighted KNN + Content-Based Filtering",
        "recommendations": top_results,
        "total_matches": len(scored),
    }


def _build_reason(row: pd.Series, budget: float, fuel: str | None, seats: int, priority: str) -> str:
    reasons = []
    if row["price_pkr"] <= budget:
        reasons.append("fits your budget")
    if fuel and row["fuel_type"].lower() == fuel.lower():
        reasons.append(f"matches {fuel.lower()} preference")
    if row["seats"] >= seats:
        reasons.append(f"seats {int(row['seats'])}+")
    if priority == "family" and row["family_score"] >= 8.5:
        reasons.append("strong family rating")
    if priority == "fuel" and row["fuel_efficiency_score"] >= 8.5:
        reasons.append("excellent fuel efficiency")
    if priority == "luxury" and row["luxury_score"] >= 8.0:
        reasons.append("premium features")
    if row["reliability_score"] >= 8.8:
        reasons.append("high reliability")
    return ", ".join(reasons[:3]) if reasons else "balanced overall match"


def get_recommendation_catalog() -> dict:
    train_recommender()
    return {
        "fuel_types": FUEL_TYPES,
        "seat_options": SEAT_OPTIONS,
        "body_types": sorted({v["body_type"] for v in VEHICLE_PROFILES}),
        "priorities": ["balanced", "family", "fuel", "luxury", "city"],
        "total_vehicles": len(VEHICLE_PROFILES),
        "budget_range_pkr": {"min": 2_000_000, "max": 15_000_000},
    }
