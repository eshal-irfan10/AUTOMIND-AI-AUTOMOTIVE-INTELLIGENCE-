from ai.crew_service import run_crew_analysis
from ai.llm_helpers import call_openai, openai_available
from ai.rag_service import load_cars, retrieve_context


def chat_with_rag(message: str) -> dict:
    context, sources = retrieve_context(message, top_k=4)

    system = (
        "You are AutoMind AI, an automotive intelligence assistant. "
        "Answer using the retrieved vehicle context. Be helpful, specific, and concise. "
        "If context is insufficient, say what extra details you need."
    )
    user = f"Question: {message}\n\nRetrieved context:\n{context}"

    if openai_available():
        answer = call_openai(system, user, max_tokens=350)
        mode = "rag+openai-fast"
    else:
        top = sources[0]["name"] if sources else "our vehicle database"
        answer = (
            f"Based on AutoMind intelligence data, the closest match is **{top}**. "
            f"{sources[0]['snippet'] if sources else ''} "
            "Add OPENAI_API_KEY for full AI reasoning."
        )
        mode = "rag-local"

    return {
        "answer": answer,
        "sources": sources,
        "agents_used": ["RAG Retriever", "AutoMind Chat"],
        "mode": mode,
    }


def get_market_insights() -> dict:
    cars = load_cars()
    avg_price = round(sum(car["price_usd"] for car in cars) / len(cars))
    ev_count = len([car for car in cars if car["fuel_type"] == "Electric"])
    hybrid_count = len([car for car in cars if car["fuel_type"] == "Hybrid"])
    rising = [car for car in cars if car["market_trend"] == "Rising"]
    top_reliable = sorted(cars, key=lambda car: car["reliability_score"], reverse=True)[:3]

    return {
        "total_vehicles_tracked": len(cars),
        "average_price_usd": avg_price,
        "electric_models": ev_count,
        "hybrid_models": hybrid_count,
        "rising_demand": [
            {"name": car["name"], "trend": car["market_trend"], "price_usd": car["price_usd"]}
            for car in rising
        ],
        "most_reliable": [
            {
                "name": car["name"],
                "reliability_score": car["reliability_score"],
                "price_usd": car["price_usd"],
            }
            for car in top_reliable
        ],
    }


def recommend_cars(budget: float | None = None, car_type: str | None = None) -> list[dict]:
    cars = load_cars()
    filtered = cars

    if budget is not None:
        filtered = [car for car in filtered if car["price_usd"] <= budget]

    if car_type:
        filtered = [car for car in filtered if car["type"].lower() == car_type.lower()]

    filtered = sorted(filtered, key=lambda car: car["reliability_score"], reverse=True)

    results = []
    for car in filtered[:6]:
        results.append(
            {
                "id": car["id"],
                "name": car["name"],
                "brand": car["brand"],
                "type": car["type"],
                "price_usd": car["price_usd"],
                "fuel_type": car["fuel_type"],
                "mpg": car["mpg"],
                "reliability_score": car["reliability_score"],
                "market_trend": car["market_trend"],
                "best_for": car["best_for"],
                "highlights": car["pros"][:3],
            }
        )
    return results


def analyze_car_intelligence(
    query: str,
    budget: float | None = None,
    car_type: str | None = None,
) -> dict:
    return run_crew_analysis(query=query, budget=budget, car_type=car_type)
