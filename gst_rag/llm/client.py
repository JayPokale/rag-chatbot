"""OpenAI-compatible LLM client.

Default target = Groq (free tier, serves OPEN-WEIGHT models: Llama-3.3-70B,
Gemma2, Qwen2.5, DeepSeek-distill). Groq is only the *host* — the models are
open source, satisfying the "open models only" constraint. Swap LLM_BASE_URL to
point at self-hosted vLLM/TGI in production.

Graceful degradation: no key / no network -> deterministic stub so the pipeline
and tests run offline. Stub answers are clearly marked.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import httpx

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("llm")

# Groq free endpoint + open-weight model ids.
GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_MODELS = {
    "primary": "llama-3.3-70b-versatile",
    "small": "llama-3.1-8b-instant",
    "gemma": "gemma2-9b-it",
    "qwen": "qwen-2.5-32b",
}


class LLMClient:
    def __init__(self) -> None:
        s = get_settings()
        # prefer explicit GROQ_API_KEY; else generic LLM creds
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key:
            # Groq wins when its key is set. Self-host vars apply only if key empty.
            self.base_url = GROQ_BASE
            self.api_key = groq_key
            self.model_primary = os.getenv("GROQ_MODEL", GROQ_MODELS["primary"])
            self.model_small = os.getenv("GROQ_MODEL_SMALL", GROQ_MODELS["small"])
        else:
            self.base_url = s.llm_base_url
            self.api_key = s.llm_api_key
            self.model_primary = s.llm_model
            self.model_small = s.llm_model_small
        self._real = bool(self.api_key) and self.api_key not in ("", "EMPTY")
        if self._real:
            log.info("LLM endpoint %s model=%s", self.base_url, self.model_primary)
        else:
            log.warning("LLM stub mode (no GROQ_API_KEY / LLM_API_KEY). Answers are placeholders.")

    @property
    def is_real(self) -> bool:
        return self._real

    def _model_id(self, model: str) -> str:
        return self.model_small if model == "small" else self.model_primary

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: str = "primary",
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ) -> str:
        if not self._real:
            return self._stub(prompt)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self._model_id(model),
                    "messages": msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # pragma: no cover
            log.error("LLM call failed: %s", e)
            return self._stub(prompt)

    def _stub(self, prompt: str) -> str:
        return (
            "[STUB ANSWER — no live LLM configured]\n"
            "Based on the retrieved context, the relevant provisions are cited below. "
            "Configure GROQ_API_KEY (or a vLLM endpoint) for a real grounded answer."
        )


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient()
