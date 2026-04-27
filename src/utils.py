"""
Utilities
Helper functions for formatting, display, and cleanup.
"""

import os
import shutil
from typing import List
from langchain.schema import Document

CHROMA_DIR = "./chroma_db"


def format_sources(source_docs: List[Document]) -> List[str]:
    """
    Format source documents into readable citation strings.

    Args:
        source_docs : list of LangChain Document objects

    Returns:
        list of formatted citation strings (deduplicated)
    """
    seen    = set()
    sources = []

    for doc in source_docs:
        meta    = doc.metadata
        source  = meta.get("source", "Unknown document")
        page    = meta.get("page",   "?")
        snippet = doc.page_content[:200].replace("\n", " ").strip()

        key = f"{source}_p{page}"
        if key not in seen:
            seen.add(key)
            sources.append(
                f"<b>📄 {source}</b> — page {page}<br>"
                f"<i>\"{snippet}…\"</i>"
            )

    return sources


def clear_vectorstore() -> None:
    """Delete the persisted ChromaDB directory."""
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)


def count_tokens_approx(text: str) -> int:
    """Rough token count estimate (1 token ≈ 4 chars)."""
    return len(text) // 4


def truncate_text(text: str, max_chars: int = 500) -> str:
    """Truncate text to max_chars with ellipsis."""
    return text[:max_chars] + "…" if len(text) > max_chars else text
