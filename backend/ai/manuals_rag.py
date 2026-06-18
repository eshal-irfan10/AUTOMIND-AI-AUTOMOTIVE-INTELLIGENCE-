"""Manuals RAG — in-memory index (seed JSON + user uploads)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from ai.fast_retrieval import fast_retrieve_manuals
from ai.llm_helpers import call_openai, openai_available

MANUALS_PATH = Path(__file__).parent / "data" / "manuals.json"
UPLOADS_PATH = Path(__file__).parent / "data" / "uploaded_manuals.json"

_seed_cache: list[dict] | None = None
_uploaded_manuals: list[dict] | None = None


def _load_seed_manuals() -> list[dict]:
    global _seed_cache
    if _seed_cache is None:
        with open(MANUALS_PATH, encoding="utf-8") as file:
            _seed_cache = json.load(file)
    return _seed_cache


def _load_uploaded_manuals() -> list[dict]:
    global _uploaded_manuals
    if _uploaded_manuals is not None:
        return _uploaded_manuals

    if UPLOADS_PATH.exists():
        with open(UPLOADS_PATH, encoding="utf-8") as file:
            _uploaded_manuals = json.load(file)
    else:
        _uploaded_manuals = []

    return _uploaded_manuals


def _save_uploaded_manuals() -> None:
    UPLOADS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(UPLOADS_PATH, "w", encoding="utf-8") as file:
        json.dump(_load_uploaded_manuals(), file, indent=2)


def get_all_manuals() -> list[dict]:
    return _load_seed_manuals() + _load_uploaded_manuals()


def _local_manual_answer(sources: list[dict]) -> str:
    if not sources:
        return "No matching manual found. Try: 'Civic 2025 oil', 'Corolla hybrid service', or upload your own manual."

    top = sources[0]
    snippet = top.get("snippet", "").replace("...", "").strip()

    # Drop duplicated title prefix when present in snippet
    title = top.get("title", "")
    if snippet.lower().startswith(title.lower()):
        snippet = snippet[len(title) :].lstrip(". ").strip()

    return (
        f"**{title}** ({top.get('brand', '')} {top.get('model', '')})\n\n"
        f"{snippet or 'See indexed manual for details.'}"
    )


def upload_manual_text(
    title: str,
    content: str,
    brand: str = "Custom",
    model: str = "Custom",
) -> dict:
    manual_id = f"upload-{uuid.uuid4().hex[:10]}"
    manual = {
        "id": manual_id,
        "title": title.strip(),
        "brand": brand.strip() or "Custom",
        "model": model.strip() or "Custom",
        "content": content.strip(),
    }

    uploads = _load_uploaded_manuals()
    uploads.append(manual)
    _save_uploaded_manuals()

    return {
        "id": manual_id,
        "title": manual["title"],
        "brand": manual["brand"],
        "model": manual["model"],
        "message": "Manual indexed successfully",
    }


def ask_manuals(question: str, top_k: int = 4) -> dict:
    all_manuals = get_all_manuals()
    context, sources = fast_retrieve_manuals(question, manuals=all_manuals, top_k=top_k)

    system = (
        "You are AutoMind Manuals Assistant. Answer using only the retrieved manual context. "
        "Be precise about oil type, intervals, tire pressure, and service specs. Max 4 sentences."
    )
    user = f"Question: {question}\n\nManual context:\n{context[:2500]}"

    if openai_available():
        try:
            answer = call_openai(system, user, max_tokens=300)
            mode = "manuals-rag+openai"
        except Exception:
            answer = _local_manual_answer(sources)
            mode = "manuals-rag-local-fallback"
    else:
        answer = _local_manual_answer(sources)
        mode = "manuals-rag-local"

    return {
        "answer": answer,
        "sources": sources,
        "agents_used": ["Manuals RAG Retriever", "NLP Answer Generator"],
        "mode": mode,
        "total_manuals_indexed": len(all_manuals),
    }


def list_indexed_manuals() -> dict:
    seed = _load_seed_manuals()
    uploaded = _load_uploaded_manuals()
    return {
        "total_manuals_indexed": len(seed) + len(uploaded),
        "seed_manuals": len(seed),
    }


# Backward-compatible alias used elsewhere
def load_manuals() -> list[dict]:
    return get_all_manuals()
