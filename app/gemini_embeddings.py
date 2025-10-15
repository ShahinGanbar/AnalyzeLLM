from __future__ import annotations

import os
from typing import Iterable, List

import google.generativeai as genai
from langchain.embeddings.base import Embeddings


def _configure_genai_if_needed() -> None:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)


class GeminiEmbeddings(Embeddings):
    """Embeddings using Google Generative AI (embedding-001)."""

    model_name: str = "models/embedding-001"

    def _embed(self, texts: List[str]) -> List[List[float]]:
        _configure_genai_if_needed()
        try:
            resp = genai.embed_content(model=self.model_name, content=texts)
        except Exception as e:
            raise RuntimeError(f"Gemini embed_content failed: {e}")

        # google-generativeai returns { 'embedding': [...] } when a single string is passed,
        # and { 'embeddings': { 'values': [...]} } when passing a list via embed_content?0.7.2 returns
        # a dict with 'embedding' for single or 'embeddings' as list of dicts.
        if isinstance(resp, dict) and "embeddings" in resp:
            return [emb.get("values") or emb.get("embedding") for emb in resp["embeddings"]]
        if isinstance(resp, dict) and "embedding" in resp:
            return [resp["embedding"]]
        # Fallback: try attribute access
        embeddings = getattr(resp, "embeddings", None)
        if embeddings:
            return [getattr(e, "values", getattr(e, "embedding", [])) for e in embeddings]
        single = getattr(resp, "embedding", None)
        if single:
            return [single]
        raise RuntimeError("Unexpected embeddings response format from google-generativeai")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]


