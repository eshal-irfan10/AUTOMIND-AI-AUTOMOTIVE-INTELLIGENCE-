"""Fast in-memory retrieval — avoids slow ChromaDB on OneDrive."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ai.rag_service import _car_document, load_cars

MANUALS_PATH = Path(__file__).parent / "data" / "manuals.json"
_manuals_cache: list[dict] | None = None


def _load_manuals_from_file() -> list[dict]:
    global _manuals_cache
    if _manuals_cache is None:
        with open(MANUALS_PATH, encoding="utf-8") as file:
            _manuals_cache = json.load(file)
    return _manuals_cache


def _query_terms(query: str) -> list[str]:
    terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2]
    # Help match common car manual questions
    extras: list[str] = []
    if "civic" in terms:
        extras.extend(["honda", "civic"])
    if "corolla" in terms:
        extras.extend(["toyota", "corolla"])
    if "sportage" in terms:
        extras.extend(["kia", "sportage"])
    if "fortuner" in terms:
        extras.extend(["toyota", "fortuner"])
    if "oil" in terms:
        extras.append("oil")
    return list(dict.fromkeys(terms + extras))


def _score_text(text: str, terms: list[str]) -> float:
    lowered = text.lower()
    if not terms:
        return 0.0
    return float(sum(lowered.count(term) for term in terms))


def fast_retrieve_cars(query: str, top_k: int = 4) -> tuple[str, list[dict]]:
    terms = _query_terms(query)
    ranked: list[tuple[float, dict, str]] = []

    for car in load_cars():
        document = _car_document(car)
        score = _score_text(document, terms)
        if score <= 0 and terms:
            continue
        ranked.append((score or 0.1, car, document))

    if not ranked and terms:
        for car in load_cars():
            document = _car_document(car)
            ranked.append((0.05, car, document))

    ranked.sort(key=lambda item: item[0], reverse=True)
    top = ranked[:top_k]

    sources = []
    documents = []
    for score, car, document in top:
        documents.append(document)
        sources.append(
            {
                "name": car["name"],
                "brand": car["brand"],
                "type": car["type"],
                "price_usd": car["price_usd"],
                "snippet": document[:220] + "...",
                "relevance": round(min(0.99, score / max(len(terms), 1)), 2),
            }
        )

    return "\n\n".join(documents), sources


def fast_retrieve_manuals(
    question: str,
    manuals: list[dict] | None = None,
    top_k: int = 4,
) -> tuple[str, list[dict]]:
    catalog = manuals if manuals is not None else _load_manuals_from_file()
    terms = _query_terms(question)
    ranked: list[tuple[float, dict, str]] = []

    for manual in catalog:
        document = f"{manual['title']}. {manual['content']}"
        score = _score_text(document, terms)
        if score <= 0 and terms:
            continue
        ranked.append((score or 0.1, manual, document))

    if not ranked:
        for manual in catalog:
            document = f"{manual['title']}. {manual['content']}"
            ranked.append((0.05, manual, document))

    ranked.sort(key=lambda item: item[0], reverse=True)
    top = ranked[:top_k]

    sources = []
    documents = []
    for score, manual, document in top:
        documents.append(document)
        sources.append(
            {
                "title": manual["title"],
                "brand": manual["brand"],
                "model": manual["model"],
                "snippet": document[:280] + "...",
                "relevance": round(min(0.99, score / max(len(terms), 1)), 2),
            }
        )

    return "\n\n".join(documents), sources
