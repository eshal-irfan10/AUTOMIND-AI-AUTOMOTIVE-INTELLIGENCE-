from pydantic import BaseModel, ConfigDict, EmailStr


class UserCreate(BaseModel):
    full_name: str
    email: EmailStr
    password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MessageResponse(BaseModel):
    message: str


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    full_name: str
    email: EmailStr


class ChatRequest(BaseModel):
    message: str


class AnalyzeRequest(BaseModel):
    query: str
    budget: float | None = None
    car_type: str | None = None


class AiRecommendRequest(BaseModel):
    budget: float | None = None
    car_type: str | None = None


class SourceItem(BaseModel):
    name: str
    brand: str
    type: str
    price_usd: float | int
    snippet: str
    relevance: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    agents_used: list[str]
    mode: str


class AnalyzeResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    agents_used: list[str]
    agent_outputs: dict[str, str] | None = None
    mode: str


class ManualSourceItem(BaseModel):
    title: str
    brand: str
    model: str
    snippet: str
    relevance: float


class ManualsAskRequest(BaseModel):
    question: str


class ManualsAskResponse(BaseModel):
    answer: str
    sources: list[ManualSourceItem]
    agents_used: list[str]
    mode: str
    total_manuals_indexed: int


class ManualUploadRequest(BaseModel):
    title: str
    content: str
    brand: str = "Custom"
    model: str = "Custom"


class ManualUploadResponse(BaseModel):
    id: str
    title: str
    brand: str
    model: str
    message: str


class ManualsStatsResponse(BaseModel):
    total_manuals_indexed: int
    seed_manuals: int


class CarImageResponse(BaseModel):
    title: str
    brand: str
    model: str
    image_url: str
    source: str


class VisionAnalyzeResponse(BaseModel):
    filename: str
    detected_brand: str
    detected_model: str
    body_type: str
    confidence: float
    damage_level: str
    damage_score: float
    affected_areas: list[str]
    recommendation: str
    model_used: str
    feature_vector_dim: int


class TrendingCar(BaseModel):
    name: str
    trend: str
    price_usd: int


class ReliableCar(BaseModel):
    name: str
    reliability_score: float
    price_usd: int


class InsightsResponse(BaseModel):
    total_vehicles_tracked: int
    average_price_usd: int
    electric_models: int
    hybrid_models: int
    rising_demand: list[TrendingCar]
    most_reliable: list[ReliableCar]


class CarSummary(BaseModel):
    id: str
    name: str
    brand: str
    type: str
    price_usd: int
    fuel_type: str
    mpg: int
    reliability_score: float
    market_trend: str
    best_for: str
    image_url: str | None = None
    highlights: list[str] | None = None
    horsepower: int | None = None
    safety_rating: int | None = None
    pros: list[str] | None = None
    cons: list[str] | None = None
    summary: str | None = None


class PricePredictRequest(BaseModel):
    brand: str
    model: str
    year: int
    mileage_km: int
    fuel_type: str
    compare_models: bool = True


class ModelPrediction(BaseModel):
    price_pkr: int
    price_formatted: str


class PricePredictResponse(BaseModel):
    estimated_price_pkr: int
    estimated_price_formatted: str
    best_model: str
    feature_importance_note: str
    model_predictions: dict[str, ModelPrediction]


class ModelMetric(BaseModel):
    mae_pkr: int
    rmse_pkr: int
    r2_score: float


class ModelMetricsResponse(BaseModel):
    dataset_rows: int
    models: dict[str, ModelMetric]
    best_model: str | None


class PriceCatalogResponse(BaseModel):
    brands: list[str]
    models_by_brand: dict[str, list[str]]
    fuel_types: list[str]
    year_range: dict[str, int]
    total_listings: int


class RecommendRequest(BaseModel):
    budget_pkr: float
    fuel_type: str | None = None
    seats: int = 5
    body_type: str | None = None
    priority: str = "balanced"
    top_k: int = 5


class CarRecommendation(BaseModel):
    id: str
    brand: str
    model: str
    body_type: str
    seats: int
    fuel_type: str
    price_pkr: int
    price_formatted: str
    match_score: float
    reliability_score: float
    fuel_efficiency_score: float
    family_score: float
    why_recommended: str
    image_url: str | None = None


class RecommendResponse(BaseModel):
    budget_pkr: int
    budget_formatted: str
    filters: dict
    algorithm: str
    recommendations: list[CarRecommendation]
    total_matches: int


class RecommendCatalogResponse(BaseModel):
    fuel_types: list[str]
    seat_options: list[int]
    body_types: list[str]
    priorities: list[str]
    total_vehicles: int
    budget_range_pkr: dict[str, int]


class BrandStat(BaseModel):
    brand: str
    listings: int
    avg_price_pkr: int
    market_share_pct: float


class FuelTrend(BaseModel):
    fuel_type: str
    count: int
    percentage: float


class PriceTrendPoint(BaseModel):
    year: int
    avg_price_pkr: int
    listings: int


class EvAdoptionPoint(BaseModel):
    year: int
    ev_hybrid_pct: float
    electric_pct: float


class CityStat(BaseModel):
    city: str
    listings: int


class BodyTypeStat(BaseModel):
    body_type: str
    count: int


class MarketAnalyticsResponse(BaseModel):
    total_listings: int
    total_brands: int
    avg_market_price_pkr: int
    median_price_pkr: int
    ev_adoption_pct: float
    hybrid_adoption_pct: float
    green_adoption_pct: float
    top_brand: str
    brand_popularity: list[BrandStat]
    fuel_trends: list[FuelTrend]
    price_trends: list[PriceTrendPoint]
    ev_adoption_trend: list[EvAdoptionPoint]
    city_distribution: list[CityStat]
    body_type_mix: list[BodyTypeStat]


class HistoricalDemandPoint(BaseModel):
    month: str
    sales_count: int


class ForecastPoint(BaseModel):
    month: str
    prophet_forecast: int
    lstm_forecast: int
    ensemble_forecast: int


class ForecastModelMetric(BaseModel):
    label: str
    mae: int
    rmse: int


class ForecastMetrics(BaseModel):
    historical_months: int
    holdout_months: int
    models: dict[str, ForecastModelMetric]
    best_model: str


class ForecastSummary(BaseModel):
    latest_month: str
    latest_sales: int
    next_month_prediction: int
    trend_direction: str
    trend_pct: float
    best_model: str


class DemandForecastResponse(BaseModel):
    historical: list[HistoricalDemandPoint]
    forecast: list[ForecastPoint]
    metrics: ForecastMetrics
    summary: ForecastSummary