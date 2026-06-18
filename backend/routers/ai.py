from fastapi import APIRouter, Depends, File, UploadFile

from ai.car_image_service import get_cached_car_image_url, get_car_image_url
from ai.intelligence import (
    analyze_car_intelligence,
    chat_with_rag,
    get_market_insights,
    recommend_cars,
)
from ai.manuals_rag import ask_manuals, list_indexed_manuals, upload_manual_text
from ai.rag_service import load_cars
from ai.vision_service import analyze_car_image
from dependencies import get_current_user
from models import User
from schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CarSummary,
    ChatRequest,
    ChatResponse,
    CarImageResponse,
    InsightsResponse,
    AiRecommendRequest,
    ManualsAskRequest,
    ManualsAskResponse,
    ManualsStatsResponse,
    ManualUploadRequest,
    ManualUploadResponse,
    VisionAnalyzeResponse,
)

router = APIRouter(prefix="/ai", tags=["AI"])


@router.get("/cars", response_model=list[CarSummary])
def list_cars(current_user: User = Depends(get_current_user)):
    cars = load_cars()
    enriched = []
    for car in cars:
        model_name = car["name"].replace(car["brand"], "").strip()
        image_url = car.get("image_url")
        if not image_url:
            image_url = get_car_image_url(
                title=car["name"],
                brand=car["brand"],
                model=model_name,
                body_type=car["type"],
            )["image_url"]
        enriched.append({**car, "image_url": image_url})
    return enriched


@router.get("/car-image", response_model=CarImageResponse)
def car_image(
    title: str,
    brand: str = "",
    model: str = "",
    body_type: str = "",
    current_user: User = Depends(get_current_user),
):
    return get_car_image_url(title=title, brand=brand, model=model, body_type=body_type)


@router.get("/insights", response_model=InsightsResponse)
def market_insights(current_user: User = Depends(get_current_user)):
    return get_market_insights()


@router.post("/chat", response_model=ChatResponse)
def ai_chat(payload: ChatRequest, current_user: User = Depends(get_current_user)):
    result = chat_with_rag(payload.message)
    return ChatResponse(**result)


@router.post("/analyze", response_model=AnalyzeResponse)
def ai_analyze(payload: AnalyzeRequest, current_user: User = Depends(get_current_user)):
    result = analyze_car_intelligence(
        query=payload.query,
        budget=payload.budget,
        car_type=payload.car_type,
    )
    return AnalyzeResponse(**result)


@router.post("/recommend", response_model=list[CarSummary])
def ai_recommend(
    payload: AiRecommendRequest,
    current_user: User = Depends(get_current_user),
):
    return recommend_cars(budget=payload.budget, car_type=payload.car_type)


@router.post("/vision/analyze", response_model=VisionAnalyzeResponse)
async def vision_analyze(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    image_bytes = await file.read()
    if not image_bytes:
        from fastapi import HTTPException

        raise HTTPException(status_code=400, detail="Empty image file")
    result = analyze_car_image(image_bytes, filename=file.filename or "upload.jpg")
    return VisionAnalyzeResponse(**result)


@router.get("/manuals/stats", response_model=ManualsStatsResponse)
def manuals_stats(current_user: User = Depends(get_current_user)):
    return list_indexed_manuals()


@router.post("/manuals/ask", response_model=ManualsAskResponse)
def manuals_ask(payload: ManualsAskRequest, current_user: User = Depends(get_current_user)):
    result = ask_manuals(payload.question)
    return ManualsAskResponse(**result)


@router.post("/manuals/upload", response_model=ManualUploadResponse)
def manuals_upload(payload: ManualUploadRequest, current_user: User = Depends(get_current_user)):
    result = upload_manual_text(
        title=payload.title,
        content=payload.content,
        brand=payload.brand,
        model=payload.model,
    )
    return ManualUploadResponse(**result)
