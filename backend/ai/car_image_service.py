"""Fetch car images by title using Wikipedia, Wikimedia Commons, and optional Pexels."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests

CACHE_PATH = Path(__file__).parent / "data" / "image_cache.json"
_cache: dict[str, dict] | None = None

TYPE_FALLBACKS = {
    "sedan": "https://images.unsplash.com/photo-1621007947382-bb3c3994e3fb?w=900&q=80&auto=format&fit=crop",
    "suv": "https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?w=900&q=80&auto=format&fit=crop",
    "truck": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=900&q=80&auto=format&fit=crop",
    "wagon": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=900&q=80&auto=format&fit=crop",
    "hatchback": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=900&q=80&auto=format&fit=crop",
}


def _load_cache() -> dict[str, dict]:
    global _cache
    if _cache is not None:
        return _cache
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, encoding="utf-8") as file:
                raw = file.read().strip()
                _cache = json.loads(raw) if raw else {}
        except (json.JSONDecodeError, OSError):
            _cache = {}
    else:
        _cache = {}
    return _cache


def _save_cache() -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as file:
        json.dump(_load_cache(), file, indent=2)


def _cache_key(title: str, brand: str, model: str) -> str:
    raw = f"{brand}|{model}|{title}".strip().lower()
    return re.sub(r"[^a-z0-9|]+", "-", raw)


def _search_titles(title: str, brand: str, model: str) -> list[str]:
    clean_title = re.sub(r"\b20\d{2}\b", "", title).strip()
    candidates = []
    if brand and model:
        candidates.append(f"{brand} {model}")
    if clean_title:
        candidates.append(clean_title)
    if brand:
        candidates.append(brand)
    if model:
        candidates.append(f"{brand} {model}".strip() if brand else model)

    unique: list[str] = []
    for item in candidates:
        if item and item not in unique:
            unique.append(item)
    return unique


def _wikipedia_image(query: str) -> str | None:
    slug = quote(query.replace(" ", "_"))
    try:
        response = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            timeout=6,
            headers={"User-Agent": "AutoMindAI/1.0 (educational project)"},
        )
        if response.status_code != 200:
            return None
        thumbnail = response.json().get("thumbnail", {})
        return thumbnail.get("source")
    except requests.RequestException:
        return None


def _wikimedia_commons_image(query: str) -> str | None:
    try:
        response = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query} automobile car",
                "gsrlimit": 3,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 900,
                "format": "json",
            },
            timeout=8,
            headers={"User-Agent": "AutoMindAI/1.0 (educational project)"},
        )
        if response.status_code != 200:
            return None
        pages = response.json().get("query", {}).get("pages", {})
        for page in pages.values():
            imageinfo = page.get("imageinfo", [])
            if imageinfo and imageinfo[0].get("thumburl"):
                return imageinfo[0]["thumburl"]
    except requests.RequestException:
        return None
    return None


def _pexels_image(query: str) -> str | None:
    api_key = os.getenv("PEXELS_API_KEY")
    if not api_key:
        return None
    try:
        response = requests.get(
            "https://api.pexels.com/v1/search",
            params={"query": f"{query} car", "per_page": 1, "orientation": "landscape"},
            headers={"Authorization": api_key},
            timeout=8,
        )
        if response.status_code != 200:
            return None
        photos = response.json().get("photos", [])
        if photos:
            return photos[0].get("src", {}).get("large")
    except requests.RequestException:
        return None
    return None


def get_cached_car_image_url(
    title: str,
    brand: str = "",
    model: str = "",
) -> str | None:
    key = _cache_key(title, brand, model)
    cached = _load_cache().get(key)
    return cached.get("image_url") if cached else None


def get_car_image_url(
    title: str,
    brand: str = "",
    model: str = "",
    body_type: str = "",
) -> dict:
    key = _cache_key(title, brand, model)
    cache = _load_cache()
    if key in cache:
        return cache[key]

    image_url: str | None = None
    source = "fallback"

    for query in _search_titles(title, brand, model):
        image_url = _wikipedia_image(query)
        if image_url:
            source = "wikipedia"
            break

        image_url = _wikimedia_commons_image(query)
        if image_url:
            source = "wikimedia"
            break

        image_url = _pexels_image(query)
        if image_url:
            source = "pexels"
            break

    if not image_url:
        image_url = TYPE_FALLBACKS.get(body_type.strip().lower(), TYPE_FALLBACKS["suv"])
        source = "type-fallback"

    result = {
        "title": title,
        "brand": brand,
        "model": model,
        "image_url": image_url,
        "source": source,
    }
    cache[key] = result
    _save_cache()
    return result
