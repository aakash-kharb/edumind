from __future__ import annotations

from typing import Any


def search_faiss(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Placeholder FAISS search interface.

    This function is intentionally a stub until vector store integration is added.
    Expected return item format:
    {
        "text": str,
        "metadata": {"url": str, ...},
        "score": float,
    }
    """
    _ = (query, top_k)
    return []
