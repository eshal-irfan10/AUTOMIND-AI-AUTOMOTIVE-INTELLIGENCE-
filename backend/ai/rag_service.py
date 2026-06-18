import json
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

DATA_PATH = Path(__file__).parent / "data" / "cars.json"
CHROMA_PATH = Path(__file__).parent / "chroma_db"

_cars_cache: list[dict] | None = None
_collection = None


def load_cars() -> list[dict]:
    global _cars_cache
    if _cars_cache is None:
        with open(DATA_PATH, encoding="utf-8") as file:
            _cars_cache = json.load(file)
    return _cars_cache


def _car_document(car: dict) -> str:
    return (
        f"{car['name']} by {car['brand']}. Type: {car['type']}. "
        f"Price: ${car['price_usd']:,}. Fuel: {car['fuel_type']}. "
        f"MPG/MPGe: {car['mpg']}. Horsepower: {car['horsepower']}. "
        f"Safety: {car['safety_rating']}/5. Reliability: {car['reliability_score']}/10. "
        f"Market trend: {car['market_trend']}. Best for: {car['best_for']}. "
        f"Pros: {', '.join(car['pros'])}. Cons: {', '.join(car['cons'])}. "
        f"Summary: {car['summary']}"
    )


def get_collection():
    global _collection
    if _collection is not None:
        return _collection

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    openai_key = os.getenv("OPENAI_API_KEY")

    if openai_key:
        embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=openai_key,
            model_name="text-embedding-3-small",
        )
    else:
        embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    _collection = client.get_or_create_collection(
        name="automind_cars",
        embedding_function=embedding_fn,
    )

    if _collection.count() == 0:
        cars = load_cars()
        _collection.add(
            ids=[car["id"] for car in cars],
            documents=[_car_document(car) for car in cars],
            metadatas=[
                {
                    "name": car["name"],
                    "brand": car["brand"],
                    "type": car["type"],
                    "price_usd": car["price_usd"],
                }
                for car in cars
            ],
        )

    return _collection


def retrieve_context(query: str, top_k: int = 4) -> tuple[str, list[dict]]:
    from ai.fast_retrieval import fast_retrieve_cars

    return fast_retrieve_cars(query, top_k=top_k)


def get_car_by_id(car_id: str) -> dict | None:
    for car in load_cars():
        if car["id"] == car_id:
            return car
    return None
