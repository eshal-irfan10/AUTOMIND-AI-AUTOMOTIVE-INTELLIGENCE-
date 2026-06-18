from __future__ import annotations

import pandas as pd

from ml.price_prediction.train import FEATURE_COLUMNS, load_all_models, load_best_model, load_metrics


def format_pkr(amount: float | int) -> str:
    value = int(round(float(amount)))
    return f"PKR {value:,}"


def predict_price(
    brand: str,
    model: str,
    year: int,
    mileage_km: int,
    fuel_type: str,
    compare_models: bool = True,
) -> dict:
    input_row = pd.DataFrame(
        [
            {
                "brand": brand,
                "model": model,
                "year": year,
                "mileage_km": mileage_km,
                "fuel_type": fuel_type,
            }
        ]
    )

    best_pipeline = load_best_model()
    best_prediction = float(best_pipeline.predict(input_row[FEATURE_COLUMNS])[0])
    metrics = load_metrics()
    best_model_name = metrics.get("best_model", "xgboost")

    response = {
        "estimated_price_pkr": int(round(best_prediction)),
        "estimated_price_formatted": format_pkr(best_prediction),
        "best_model": best_model_name,
        "feature_importance_note": (
            "Price is estimated from brand, model, year, mileage, and fuel type "
            "using Pakistani used-car listing patterns."
        ),
        "model_predictions": {},
    }

    if compare_models:
        all_models = load_all_models()
        for model_name, pipeline in all_models.items():
            prediction = float(pipeline.predict(input_row[FEATURE_COLUMNS])[0])
            response["model_predictions"][model_name] = {
                "price_pkr": int(round(prediction)),
                "price_formatted": format_pkr(prediction),
            }

    return response
