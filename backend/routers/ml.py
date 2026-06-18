from fastapi import APIRouter, Depends

from dependencies import get_current_user
from ml.forecasting.forecast_service import get_demand_forecast, train_forecast_models
from ml.analytics.market_analytics import get_market_analytics
from ml.data.listings_scraper import get_catalog_options, load_listings_csv
from ml.price_prediction.predictor import predict_price
from ml.price_prediction.train import train_price_models
from ml.recommendation.recommender import get_recommendation_catalog, recommend_cars
from ai.car_image_service import get_car_image_url
from models import User
from schemas import (
    ModelMetricsResponse,
    DemandForecastResponse,
    MarketAnalyticsResponse,
    PriceCatalogResponse,
    PricePredictRequest,
    PricePredictResponse,
    RecommendCatalogResponse,
    RecommendRequest,
    RecommendResponse,
)

router = APIRouter(prefix="/ml", tags=["Machine Learning"])


@router.get("/price/catalog", response_model=PriceCatalogResponse)
def price_catalog(current_user: User = Depends(get_current_user)):
    catalog = get_catalog_options()
    listings = load_listings_csv()
    return PriceCatalogResponse(
        **catalog,
        total_listings=len(listings),
    )


@router.get("/price/metrics", response_model=ModelMetricsResponse)
def price_model_metrics(current_user: User = Depends(get_current_user)):
    metrics = train_price_models()
    return ModelMetricsResponse(**metrics)


@router.post("/price/predict", response_model=PricePredictResponse)
def price_predict(
    payload: PricePredictRequest,
    current_user: User = Depends(get_current_user),
):
    result = predict_price(
        brand=payload.brand,
        model=payload.model,
        year=payload.year,
        mileage_km=payload.mileage_km,
        fuel_type=payload.fuel_type,
        compare_models=payload.compare_models,
    )
    return PricePredictResponse(**result)


@router.post("/price/retrain", response_model=ModelMetricsResponse)
def retrain_price_models(current_user: User = Depends(get_current_user)):
    metrics = train_price_models(force=True)
    return ModelMetricsResponse(**metrics)


@router.get("/recommend/catalog", response_model=RecommendCatalogResponse)
def recommendation_catalog(current_user: User = Depends(get_current_user)):
    return get_recommendation_catalog()


@router.post("/recommend", response_model=RecommendResponse)
def car_recommendations(
    payload: RecommendRequest,
    current_user: User = Depends(get_current_user),
):
    result = recommend_cars(
        budget_pkr=payload.budget_pkr,
        fuel_type=payload.fuel_type,
        seats=payload.seats,
        body_type=payload.body_type,
        priority=payload.priority,
        top_k=payload.top_k,
    )

    for item in result["recommendations"]:
        image = get_car_image_url(
            title=f"{item['brand']} {item['model']}",
            brand=item["brand"],
            model=item["model"],
            body_type=item["body_type"],
        )
        item["image_url"] = image["image_url"]

    return RecommendResponse(**result)


@router.get("/analytics", response_model=MarketAnalyticsResponse)
def market_analytics(current_user: User = Depends(get_current_user)):
    return get_market_analytics()


@router.get("/forecast", response_model=DemandForecastResponse)
def demand_forecast(
    months_ahead: int = 6,
    current_user: User = Depends(get_current_user),
):
    months_ahead = max(3, min(months_ahead, 12))
    return get_demand_forecast(months_ahead=months_ahead)
