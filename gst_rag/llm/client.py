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
import time
from functools import lru_cache
from typing import Optional

import httpx

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("llm")


def _retry_after(resp: "httpx.Response") -> float:
    """Seconds to wait from a 429's Retry-After header (0 if absent/unparseable).

    Capped low (LLM_RETRY_CAP, default 6s): free tiers send Retry-After=30s, and
    sleeping 30s×N before failing over to the (also-free) fallback provider makes
    interactive queries feel hung. Better to give up fast and let complete() switch
    providers than to honour a 30s wait."""
    cap = float(os.getenv("LLM_RETRY_CAP", "6"))
    val = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    try:
        return min(float(val), cap) if val else 0.0
    except (TypeError, ValueError):
        return 0.0

# Groq free endpoint + open-weight model ids.
GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_MODELS = {
    "primary": "llama-3.3-70b-versatile",
    "small": "llama-3.1-8b-instant",
    "gemma": "gemma2-9b-it",
    "qwen": "qwen-2.5-32b",
}

# OpenRouter (OpenAI-compatible) — higher rate limits than Groq free tier.
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS = {
    "primary": "meta-llama/llama-3.3-70b-instruct:free",
    # NOTE: the old small id "meta-llama/llama-3.1-8b-instruct:free" now 404s on
    # OpenRouter (removed/renamed), which silently broke the small-model fallback
    # (chitchat / condense / verifier / contextual). Point it at the known-working
    # 70B :free id so the fallback chain actually serves. Override with
    # OPENROUTER_MODEL_SMALL once a valid small free id is confirmed.
    "small": "meta-llama/llama-3.3-70b-instruct:free",
}


class LLMClient:
    def __init__(self) -> None:
        s = get_settings()
        # Both providers are FREE. Precedence: Groq free tier -> OpenRouter :free
        # -> generic self-host. Groq wins because OpenRouter's :free models are
        # heavily upstream-rate-limited (429) and silently degrade to the stub.
        # Groq's free tier serves the same open-weight Llama-3.3-70B reliably.
        # On a Groq 429/error, complete() auto-falls to the OpenRouter :free
        # fallback (see _fallback) before giving up to the stub.
        groq_key = os.getenv("GROQ_API_KEY")
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self._fallback: Optional[dict] = None
        if groq_key:
            self.base_url = GROQ_BASE
            self.api_key = groq_key
            self.model_primary = os.getenv("GROQ_MODEL", GROQ_MODELS["primary"])
            self.model_small = os.getenv("GROQ_MODEL_SMALL", GROQ_MODELS["small"])
            if openrouter_key:
                self._fallback = {
                    "base_url": OPENROUTER_BASE,
                    "api_key": openrouter_key,
                    "primary": os.getenv("OPENROUTER_MODEL", OPENROUTER_MODELS["primary"]),
                    "small": os.getenv("OPENROUTER_MODEL_SMALL", OPENROUTER_MODELS["small"]),
                }
        elif openrouter_key:
            self.base_url = OPENROUTER_BASE
            self.api_key = openrouter_key
            self.model_primary = os.getenv("OPENROUTER_MODEL", OPENROUTER_MODELS["primary"])
            self.model_small = os.getenv("OPENROUTER_MODEL_SMALL", OPENROUTER_MODELS["small"])
        else:
            self.base_url = s.llm_base_url
            self.api_key = s.llm_api_key
            self.model_primary = s.llm_model
            self.model_small = s.llm_model_small
        self._real = bool(self.api_key) and self.api_key not in ("", "EMPTY")
        if self._real:
            log.info("LLM endpoint %s model=%s (fallback=%s)",
                     self.base_url, self.model_primary,
                     self._fallback["base_url"] if self._fallback else "none")
        else:
            log.warning("LLM stub mode (no GROQ_API_KEY / OPENROUTER_API_KEY). Answers are placeholders.")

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
            return self._post(self.base_url, self.api_key, self._model_id(model),
                              msgs, temperature, max_tokens)
        except Exception as e:  # pragma: no cover
            log.error("LLM primary call failed: %s", e)
            # Both free, so fall to the OpenRouter :free endpoint on a Groq error.
            if self._fallback:
                fb = self._fallback
                fb_model = fb["small"] if model == "small" else fb["primary"]
                try:
                    log.warning("falling back to %s model=%s", fb["base_url"], fb_model)
                    return self._post(fb["base_url"], fb["api_key"], fb_model,
                                      msgs, temperature, max_tokens)
                except Exception as e2:  # pragma: no cover
                    log.error("LLM fallback call failed: %s", e2)
            return self._stub(prompt)

    def stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: str = "primary",
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ):
        """Yield answer tokens as they arrive (OpenAI-compatible SSE). Falls back to
        a single whole-string yield for the stub / on stream failure."""
        if not self._real:
            yield self._stub(prompt)
            return
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        try:
            yield from self._post_stream(self.base_url, self.api_key, self._model_id(model),
                                         msgs, temperature, max_tokens)
        except Exception as e:  # pragma: no cover
            log.error("LLM stream failed (%s); falling back to non-stream", e)
            try:
                yield self.complete(prompt, system, model, temperature, max_tokens)
            except Exception:
                yield self._stub(prompt)

    @staticmethod
    def _post_stream(base_url: str, api_key: str, model: str, msgs: list,
                     temperature: float, max_tokens: int):
        import json as _json

        with httpx.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": msgs,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            },
            timeout=120,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = _json.loads(data)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, ValueError):
                    continue
                if delta:
                    yield delta

    @staticmethod
    def _post(base_url: str, api_key: str, model: str, msgs: list,
              temperature: float, max_tokens: int) -> str:
        # Free tiers (Groq / OpenRouter :free) throttle hard; a burst of verifier +
        # debate calls trips 429. Retry on 429 honouring Retry-After before giving up,
        # so transient rate-limits don't collapse the answer to a stub.
        # 1 retry by default: one quick backoff, then raise so complete() fails over
        # to the fallback provider (also free) instead of looping on a throttled one.
        retries = int(os.getenv("LLM_MAX_RETRIES", "1"))
        for attempt in range(retries + 1):
            r = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )
            if r.status_code == 429 and attempt < retries:
                wait = _retry_after(r) or min(2 ** attempt, 8)
                log.warning("429 from %s, retry %d/%d in %.1fs", base_url, attempt + 1, retries, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        r.raise_for_status()  # exhausted retries -> raise last 429
        return r.json()["choices"][0]["message"]["content"]

    def _stub(self, prompt: str) -> str:
        return (
            "[STUB ANSWER — no live LLM configured]\n"
            "Based on the retrieved context, the relevant provisions are cited below. "
            "Configure GROQ_API_KEY (or a vLLM endpoint) for a real grounded answer."
        )


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient()
