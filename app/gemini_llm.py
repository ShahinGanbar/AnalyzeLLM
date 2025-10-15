from __future__ import annotations

import os
from typing import Any, List, Mapping, Optional

import google.generativeai as genai
from langchain.llms.base import LLM


def _configure_genai_if_needed() -> None:
    # Prefer GOOGLE_API_KEY but allow GEMINI_API_KEY for compatibility
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        # Let downstream raise clearer error when making first call
        return
    # Idempotent; re-calls are cheap
    genai.configure(api_key=api_key)


class GeminiLLM(LLM):
    """LangChain-compatible LLM wrapper for Gemini models via google-generativeai."""

    model_name: str = "gemini-2.0-flash"
    candidate_index: int = 0

    @property
    def _llm_type(self) -> str:  # pragma: no cover - trivial
        return "gemini"

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {"model_name": self.model_name, "candidate_index": self.candidate_index}

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        _configure_genai_if_needed()
        # Allow override via env
        preferred = os.getenv("GEMINI_MODEL", self.model_name)
        candidates: List[str] = [preferred]
        # Add common alternates to improve compatibility across accounts/regions
        for alt in [
            "gemini-2.0-flash",
            "gemini-1.5-flash-001",
            "gemini-1.5-flash",
            "gemini-1.0-pro",
            "gemini-1.5-pro",
            "gemini-1.5-pro-001",
        ]:
            if alt not in candidates:
                candidates.append(alt)

        last_error: Optional[Exception] = None
        response = None
        for model_name in candidates:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content(prompt)
                self.model_name = model_name  # remember the working model
                last_error = None
                break
            except Exception as e:
                last_error = e

        if response is None:
            raise RuntimeError(f"Gemini generate_content failed: {last_error}")

        text = ""
        # google-generativeai returns .text shortcut; fall back to candidates
        if hasattr(response, "text") and response.text:
            text = response.text
        else:
            try:
                candidates = getattr(response, "candidates", None) or []
                parts = candidates[self.candidate_index].content.parts  # type: ignore[index]
                text = "".join(getattr(p, "text", "") for p in parts)
            except Exception:
                text = ""

        if stop:
            text = _apply_stop_tokens(text, stop)
        return text


def _apply_stop_tokens(text: str, stop: List[str]) -> str:
    if not stop:
        return text
    earliest = None
    for token in stop:
        idx = text.find(token)
        if idx != -1:
            earliest = idx if earliest is None else min(earliest, idx)
    return text[:earliest] if earliest is not None else text


