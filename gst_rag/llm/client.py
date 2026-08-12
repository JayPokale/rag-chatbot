"""OpenAI-compatible LLM client.

Default target = Groq (free tier, serves OPEN-WEIGHT models: Llama-3.3-70B,
Gemma2, Qwen2.5, DeepSeek-distill). Groq is only the *host* — the models are
open source, satisfying the "open models only" constraint. Swap LLM_BASE_URL to
point at self-hosted vLLM/TGI in production.

Graceful degradation: no key / no network -> deterministic stub so the pipeline
and tests run offline. Stub answers are clearly marked.
"""
from __future__ import annotations

import contextvars
import os
import re as _re
import time
from functools import lru_cache
from typing import Optional

import httpx

from ..config import get_settings
from ..logging_utils import get_logger

log = get_logger("llm")

# Per-request extended-thinking switch (Qwen3.x reasoning). None = fall back to the
# GST_THINKING env default. Set by the pipeline for the duration of one query; contextvars
# keep it isolated across concurrent requests.
_thinking_var: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "gst_thinking", default=None)
_THINK_BLOCK_RE = _re.compile(r"<think>.*?</think>\s*", _re.S | _re.I)
_THINK_OPEN_RE = _re.compile(r"<think>.*$", _re.S | _re.I)


def set_thinking(value: Optional[bool]):
    """Enable/disable extended thinking for the current context. Returns a reset token."""
    return _thinking_var.set(value)


def reset_thinking(token) -> None:
    try:
        _thinking_var.reset(token)
    except Exception:
        pass


def thinking_on() -> bool:
    """Resolved thinking state: per-request override > GST_THINKING env > False."""
    v = _thinking_var.get()
    if v is not None:
        return bool(v)
    return os.getenv("GST_THINKING", "off").strip().lower() in ("1", "on", "true", "yes")


def _strip_think(text: str) -> str:
    """Drop a Qwen <think>…</think> reasoning block, leaving only the answer.

    Three shapes, all observed live:
    - tagged block in the output -> remove it;
    - unclosed <think> (budget died mid-think) -> drop from the tag to the end;
    - ORPHAN </think> with no opening tag: vLLM's Qwen template with
      enable_thinking=true PREFILLS '<think>' into the prompt, so the completion
      arrives as 'reasoning…</think>answer' — tagless at the front (this is how a
      full chain-of-thought shipped to a tester as the answer, 2026-07-13). Drop
      everything through the close tag."""
    if not text:
        return text
    low = text.lower()
    if "<think>" not in low and "</think>" not in low:
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    low = cleaned.lower()
    if "<think>" in low:
        cleaned = _THINK_OPEN_RE.sub("", cleaned)
    elif "</think>" in low:
        cleaned = cleaned[low.find("</think>") + len("</think>"):]
    return cleaned.strip()


def _thinking_died(raw: str, stripped: str, base_url: str) -> bool:
    """True when a thinking-mode completion is an unterminated reasoning trace that
    _strip_think cannot make safe:
    - '<think>' opened but never closed -> strips to nothing (a blank answer);
    - NO tags at all on a non-Groq endpoint: vLLM prefilled '<think>' into the
      prompt, so a tagless body with no '</think>' IS the trace — and _strip_think
      passes it through untouched (the 2026-07-13 CoT-leak class, non-stream flavour).
    Groq is excluded from the tagless case (its clean answers are tagless by design).
    A reasoning-parser endpoint would false-positive here (pure answer, no tags);
    the cost is one doubled call, never a wrong or leaked answer."""
    if not raw:
        return False
    low = raw.lower()
    if "<think>" in low and not stripped.strip():
        return True
    return "groq" not in base_url and "<think>" not in low and "</think>" not in low


def _iter_answer_tokens(gen, emit_think: bool = False):
    """Filter a thinking-mode token stream down to ANSWER tokens. The reasoning
    phase (tagless when the template prefilled '<think>' — see _strip_think) is
    buffered, never yielded as answer, and the stream goes live at '</think>'.

    emit_think=False (default): yields plain answer strings, reasoning silently
    dropped — the original contract.
    emit_think=True: yields ('think', text) / ('answer', text) tuples so the UI
    can show the reasoning phase LIVE instead of a dead caret for the whole
    trace (staging feedback 2026-07-14: a minute of 'nothing is happening').
    Think text is surfaced with a len('</think>')-1 holdback so a close tag
    split across tokens can never leak into the think channel; the ANSWER
    channel is byte-identical to emit_think=False, so nothing new can reach the
    saved answer.

    If the tag never arrives, `gen`'s return value (finish_reason, via
    StopIteration) disambiguates the two tagless cases:
    - finish 'length': the budget died mid-reasoning — DROP the buffer. A blank
      answer beats shipping raw chain-of-thought to a tester (observed live).
    - otherwise: a reasoning-parser endpoint put the trace in .reasoning_content
      and .content was pure answer — flush the tag-stripped buffer."""
    _TAG = "</think>"
    buf, live = "", False
    sent = 0        # chars of buf already surfaced on the think channel
    finish = None
    it = iter(gen)
    while True:
        try:
            tok = next(it)
        except StopIteration as s:
            finish = s.value
            break
        if live:
            yield ("answer", tok) if emit_think else tok
            continue
        buf += tok
        low = buf.lower()
        end = low.find(_TAG)
        if end >= 0:
            if emit_think and end > sent:
                yield ("think", buf[sent:end])
            live = True
            rest = buf[end + len(_TAG):].lstrip("\n")
            if rest:
                yield ("answer", rest) if emit_think else rest
        elif emit_think:
            safe = len(buf) - (len(_TAG) - 1)
            if safe > sent:
                yield ("think", buf[sent:safe])
                sent = safe
    if not live and buf:
        if finish == "length":
            log.warning("thinking stream truncated mid-reasoning (%d chars buffered, "
                        "no </think>); dropping the trace", len(buf))
            return
        out = _strip_think(buf)
        if out:
            yield ("answer", out) if emit_think else out


def _is_reasoning_model(model_id: str) -> bool:
    """True for hybrid 'thinking' models (qwen3.x, deepseek-r1) that emit a <think>
    trace unless told otherwise. Used to auto-apply Groq reasoning_effort="none" so no
    trace leaks (and the token budget isn't burned) when one is the single model."""
    m = model_id.lower()
    # "qwen-122b" is the served id for Qwen3-122B (a thinking model) on the A100 vLLM
    # box — no "qwen3"/"qwen/qwen" substring, so it fell through and its <think>/"Thinking
    # Process:" trace leaked straight into .content (verified 2026-08-12: /no_think is
    # ignored by that build; only chat_template_kwargs.enable_thinking=false suppresses it).
    return ("qwen3" in m or "qwen/qwen" in m or "qwen-122b" in m
            or "deepseek" in m or "-r1" in m)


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

# COEFT AI-model API (self-hosted, OpenAI-ish). Self-signed cert (verify off) and a
# NON-standard non-stream response field (`message.textContent`, not `.content`); stream
# uses standard `delta.content`. `gemma-4-31b` is the working vLLM model (no CoT).
COEFT_BASE = "https://103.230.85.253/aimodelapi/v1"
# gemma-4-31b is the preferred answering model: on the 49-question golden set it scored
# 7.18/10 vs qwen3.6-27b's 6.47/10 (see tmp/model_scorecard.md), and — unlike qwen — it
# produced zero fabrications. Set COEFT_API_KEY to make it the sole provider; otherwise the
# Groq/OpenRouter chain serves. Avoid pinning GST_SINGLE_MODEL=qwen for answering.
COEFT_MODEL_DEFAULT = "gemma-4-31b"

# Groq free endpoint + open-weight model ids.
GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_MODELS = {
    "primary": "llama-3.3-70b-versatile",
    "small": "llama-3.1-8b-instant",
    "gemma": "gemma2-9b-it",
    # qwen-2.5-32b was retired by Groq (404s). Current live qwen ids below. qwen3.6-27b
    # (Apr-2026, newer gen, native document understanding) is the web-summary default —
    # faithful extractive squeeze of fetched official pages, faster + lighter on rate
    # limits than the 70B primary.
    "qwen": "qwen/qwen3-32b",
    "qwen3": "qwen/qwen3-32b",
    "qwen36": "qwen/qwen3.6-27b",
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
        # fallback chain (see _fallbacks) before giving up to the stub.
        coeft_key = os.getenv("COEFT_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        groq_key2 = os.getenv("GROQ_API_KEY_2")
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        # One-model lock: when set, every task (primary/small/web-summary) resolves to
        # this single id (see _model_id). Empty = normal per-task model selection.
        self.single_model = os.getenv("GST_SINGLE_MODEL", "").strip()
        # Ordered fallback chain tried (in order) when the primary call errors/429s.
        self._fallbacks: list[dict] = []
        # Circuit breaker (4.2): after N consecutive primary failures, skip the primary for
        # a cooldown and go straight to the fallback chain — stops hammering (and sleeping on
        # Retry-After for) a provider that's clearly down/throttled. Tunable via env.
        self._cb_threshold = int(os.getenv("LLM_CB_THRESHOLD", "3"))
        self._cb_cooldown = float(os.getenv("LLM_CB_COOLDOWN", "30"))
        self._cb_fails = 0
        self._cb_open_until = 0.0
        # TLS verification (off only for COEFT's self-signed cert).
        self._verify = True
        if coeft_key:
            # COEFT is the SOLE provider when configured ("implement only that LLM"): no
            # Groq/OpenRouter fallback. One working model -> lock every task onto it.
            self.base_url = os.getenv("COEFT_BASE_URL", COEFT_BASE)
            self.api_key = coeft_key
            self.model_primary = os.getenv("COEFT_MODEL", COEFT_MODEL_DEFAULT)
            self.model_small = self.model_primary
            self.single_model = self.model_primary    # override any stale GST_SINGLE_MODEL
            self._verify = False                       # self-signed cert
        elif groq_key:
            self.base_url = GROQ_BASE
            self.api_key = groq_key
            self.model_primary = os.getenv("GROQ_MODEL", GROQ_MODELS["primary"])
            self.model_small = os.getenv("GROQ_MODEL_SMALL", GROQ_MODELS["small"])
            # Second Groq key first: same models/endpoint, separate free-tier quota, so a
            # key-1 429 just retries on key-2 before degrading to OpenRouter's slower :free.
            if groq_key2:
                self._fallbacks.append({
                    "base_url": GROQ_BASE,
                    "api_key": groq_key2,
                    "primary": self.model_primary,
                    "small": self.model_small,
                })
            if openrouter_key:
                self._fallbacks.append({
                    "base_url": OPENROUTER_BASE,
                    "api_key": openrouter_key,
                    "primary": os.getenv("OPENROUTER_MODEL", OPENROUTER_MODELS["primary"]),
                    "small": os.getenv("OPENROUTER_MODEL_SMALL", OPENROUTER_MODELS["small"]),
                })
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
        # Real = a usable key, OR an explicitly configured self-hosted base. vLLM's
        # convention is keyless servers with clients sending the literal "EMPTY", so
        # requiring a key here left LLM_BASE_URL=<own vLLM> permanently in stub mode
        # (2026-07-07: server answered everything with "[STUB ANSWER…]" + raw web dumps).
        self._real = (bool(self.api_key) and self.api_key not in ("", "EMPTY")) \
            or bool(os.getenv("LLM_BASE_URL", "").strip())
        if self._real:
            log.info("LLM endpoint %s model=%s (fallbacks=%s)",
                     self.base_url, self.single_model or self.model_primary,
                     [f["base_url"] for f in self._fallbacks] or "none")
        else:
            log.warning("LLM stub mode (no GROQ_API_KEY / OPENROUTER_API_KEY). Answers are placeholders.")

    @property
    def is_real(self) -> bool:
        return self._real

    def _model_id(self, model: str) -> str:
        # Single-model lock (GST_SINGLE_MODEL): when the deployment is allowed only ONE
        # model id, force EVERY task onto it — primary, small, and the qwen web-summary
        # literal alike. Overrides all per-task selection below.
        if self.single_model:
            return self.single_model
        # "primary"/"small" -> the active provider's configured ids. Any other value is a
        # per-task override: a known alias (mapped via GROQ_MODELS) or a literal model id
        # passed straight through (e.g. "qwen/qwen3.6-27b" for web summarisation).
        if model == "small":
            return self.model_small
        if model == "primary":
            return self.model_primary
        mid = GROQ_MODELS.get(model, model)
        # Per-task literal ids (e.g. web_summary_model's "qwen/qwen3.6-27b") live in
        # Groq's namespace. On any other provider (self-hosted vLLM, OpenRouter) they
        # 404 -> stub -> the web tier shipped raw page dumps (2026-07-07). Resolve them
        # to the provider's own small model instead of passing them through.
        if self.base_url != GROQ_BASE and mid not in (self.model_primary, self.model_small):
            return self.model_small
        return mid

    @staticmethod
    def _reff(model_id: str) -> Optional[str]:
        # reasoning_effort to send for a hybrid thinking model (qwen3.x / deepseek).
        # Thinking OFF (default): "none" — no chain-of-thought, fast, no <think> leak, full
        # token budget on the answer. Thinking ON: None (don't suppress) so the model
        # reasons before answering — better on hard multi-provision / computation questions.
        # Non-reasoning models (llama) never get this field.
        if _is_reasoning_model(model_id):
            return None if thinking_on() else "none"
        return None

    @staticmethod
    def _apply_thinking(msgs: list, model_id: str, force: Optional[bool] = None) -> list:
        """Append the portable Qwen directive (/think or /no_think) to the last user
        message for a reasoning model — this toggles thinking on ANY server (vLLM or
        Groq), even one that ignores reasoning_effort. No-op for non-reasoning models.
        `force` overrides thinking_on() for the salvage retry after a thinking run
        that consumed its whole budget without producing an answer."""
        if not _is_reasoning_model(model_id) or not msgs:
            return msgs
        directive = "/think" if (thinking_on() if force is None else force) else "/no_think"
        out = [dict(m) for m in msgs]
        for m in reversed(out):
            if m.get("role") == "user":
                m["content"] = f"{m.get('content', '')}\n\n{directive}"
                break
        return out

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
        base = []
        if system:
            base.append({"role": "system", "content": system})
        base.append({"role": "user", "content": prompt})
        mid = self._model_id(model)
        msgs = self._apply_thinking(base, mid)   # /think or /no_think for reasoning models
        thinking = thinking_on() and _is_reasoning_model(mid)
        # thinking needs headroom: reasoning eats the token budget before the answer
        # starts (2048 proved too small — a broad question's trace consumed all of it).
        if thinking:
            max_tokens = max(max_tokens, 4096)
        # Circuit open -> skip the primary entirely and serve from the fallback chain until
        # the cooldown elapses (no fallbacks -> we still try the primary as a last resort).
        cb_open = time.monotonic() < self._cb_open_until
        if not (cb_open and self._fallbacks):
            try:
                raw = self._post(self.base_url, self.api_key, mid,
                                 msgs, temperature, max_tokens, self._reff(mid), self._verify)
                out = _strip_think(raw)
                if thinking and _thinking_died(raw, out, self.base_url):
                    # the budget died mid-reasoning; `raw` is (or hides) a bare
                    # trace the user must never see. One retry with thinking off.
                    log.warning("thinking consumed the budget (unterminated trace, "
                                "%d chars); retrying with thinking off", len(raw))
                    out = _strip_think(self._post(
                        self.base_url, self.api_key, mid,
                        self._apply_thinking(base, mid, force=False), temperature,
                        max_tokens, "none", self._verify, think_override=False))
                self._cb_fails = 0  # success resets the breaker
                return out
            except Exception as e:  # pragma: no cover
                log.error("LLM primary call failed: %s", e)
                self._cb_fails += 1
                if self._cb_fails >= self._cb_threshold:
                    self._cb_open_until = time.monotonic() + self._cb_cooldown
                    log.warning("LLM circuit breaker OPEN for %.0fs after %d failures",
                                self._cb_cooldown, self._cb_fails)
        # All free, so walk the fallback chain (Groq key-2 -> OpenRouter :free) in order.
        for fb in self._fallbacks:
            # Single-model lock applies to the Groq fallback (key-2) too; OpenRouter
            # is a different host with its own id namespace, so it keeps its own.
            if self.single_model and fb["base_url"] == GROQ_BASE:
                fb_model = self.single_model
            else:
                fb_model = fb["small"] if model == "small" else fb["primary"]
            try:
                log.warning("falling back to %s model=%s", fb["base_url"], fb_model)
                # NOTE: a working fallback does NOT reset the breaker — the counter
                # tracks PRIMARY health only. Resetting here kept the breaker from ever
                # opening while the primary was down but the fallback was fine, so every
                # call kept paying the dead-primary timeout first.
                return _strip_think(self._post(fb["base_url"], fb["api_key"], fb_model,
                                  msgs, temperature, max_tokens, self._reff(fb_model), self._verify))
            except Exception as e2:  # pragma: no cover
                log.error("LLM fallback (%s) failed: %s", fb["base_url"], e2)
        return self._stub(prompt)

    def stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        model: str = "primary",
        temperature: float = 0.1,
        max_tokens: int = 1000,
        emit_think: bool = False,
    ):
        """Yield answer tokens as they arrive (OpenAI-compatible SSE). Falls back to
        a single whole-string yield for the stub / on stream failure.

        emit_think=True changes the contract to ('think'|'answer', text) tuples on
        EVERY path (stub and error fallback included), so callers can show the
        reasoning phase live. With thinking off there are simply no 'think' items."""
        def _tag(g):
            return ((("answer", t) for t in g) if emit_think else g)
        if not self._real:
            yield from _tag([self._stub(prompt)])
            return
        base = []
        if system:
            base.append({"role": "system", "content": system})
        base.append({"role": "user", "content": prompt})
        mid = self._model_id(model)
        msgs = self._apply_thinking(base, mid)
        thinking = thinking_on() and _is_reasoning_model(mid)
        if thinking:
            # reasoning is generated BEFORE the answer out of the same budget; 2048
            # was fully eaten by the trace on a broad question (leaked to a tester)
            max_tokens = max(max_tokens, 4096)
        try:
            gen = self._post_stream(self.base_url, self.api_key, mid,
                                    msgs, temperature, max_tokens, self._reff(mid), self._verify)
            if not thinking:
                yield from _tag(gen)
                return
            # thinking mode: the reasoning phase never reaches the answer channel;
            # emit_think surfaces it as tagged 'think' items instead of dropping it
            got_answer = False
            for item in _iter_answer_tokens(gen, emit_think=emit_think):
                if not emit_think or item[0] == "answer":
                    got_answer = True
                yield item
            if not got_answer:
                # the reasoning phase ate the ENTIRE budget: _iter_answer_tokens
                # dropped the unclosed trace (correctly), so zero answer tokens
                # reached the caller and the card shipped blank (staging,
                # 2026-07-14). Retry once with thinking forced OFF on both levers
                # (/no_think + enable_thinking=false) — the whole budget goes to
                # the answer and a second runaway trace is impossible.
                log.warning("thinking consumed the full %d-token budget with no "
                            "answer; retrying with thinking off", max_tokens)
                retry = self._apply_thinking(base, mid, force=False)
                yield from _tag(self._post_stream(
                    self.base_url, self.api_key, mid, retry, temperature,
                    max_tokens, "none", self._verify, think_override=False))
        except Exception as e:  # pragma: no cover
            log.error("LLM stream failed (%s); falling back to non-stream", e)
            try:
                yield from _tag([self.complete(prompt, system, model, temperature, max_tokens)])
            except Exception:
                yield from _tag([self._stub(prompt)])

    @staticmethod
    def _post_stream(base_url: str, api_key: str, model: str, msgs: list,
                     temperature: float, max_tokens: int, reasoning_effort: Optional[str] = None,
                     verify: bool = True, think_override: Optional[bool] = None):
        import json as _json

        body = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        # reasoning_effort="none" -> qwen3.x/deepseek skip the <think> phase entirely, so
        # no reasoning tokens stream to the UI and the budget goes to the answer.
        # reasoning_effort is a Groq extension; a stock vLLM/OpenAI endpoint 400s on it.
        # Only send it to Groq — vLLM gets thinking control via the /think|/no_think
        # directive already appended to the prompt.
        if reasoning_effort and "groq" in base_url:
            body["reasoning_effort"] = reasoning_effort
        # vLLM (Qwen3.x) reasoning switch: the /no_think prompt directive isn't honoured by
        # every build, so pass the native chat_template_kwargs.enable_thinking too. OFF ->
        # the model writes .content directly instead of burning the budget on .reasoning.
        if _is_reasoning_model(model) and "groq" not in base_url:
            on = thinking_on() if think_override is None else think_override
            body["chat_template_kwargs"] = {"enable_thinking": on}
        with httpx.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=120,
            verify=verify,
        ) as r:
            r.raise_for_status()
            finish = None
            for line in r.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = _json.loads(data)["choices"][0]
                except (KeyError, IndexError, ValueError):
                    continue
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield delta
            # generator return value -> StopIteration.value; _iter_answer_tokens uses
            # it to tell a truncated reasoning trace from a parser-split answer.
            return finish

    @staticmethod
    def _content(resp_json: dict) -> str:
        # Standard OpenAI puts the text in message.content; the COEFT API uses a
        # NON-standard message.textContent (and leaves .content null). Accept either.
        msg = resp_json["choices"][0]["message"]
        # Some reasoning vLLM builds (Qwen3.x) leave .content null and put the text in
        # .reasoning — accept it as a last resort so the answer isn't lost.
        return msg.get("content") or msg.get("textContent") or msg.get("reasoning") or ""

    @staticmethod
    def _post(base_url: str, api_key: str, model: str, msgs: list,
              temperature: float, max_tokens: int, reasoning_effort: Optional[str] = None,
              verify: bool = True, think_override: Optional[bool] = None) -> str:
        # Free tiers (Groq / OpenRouter :free) throttle hard; a burst of verifier +
        # debate calls trips 429. Retry on 429 honouring Retry-After before giving up,
        # so transient rate-limits don't collapse the answer to a stub.
        # 1 retry by default: one quick backoff, then raise so complete() fails over
        # to the fallback provider (also free) instead of looping on a throttled one.
        retries = int(os.getenv("LLM_MAX_RETRIES", "1"))
        body = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # qwen3.x/deepseek are hybrid thinking models. reasoning_effort="none" turns the
        # <think> phase OFF entirely (Groq) — without it they spend the whole token budget
        # reasoning and return an EMPTY answer. Only sent when set, so non-reasoning models
        # (llama-3.3) aren't handed an unsupported field.
        # reasoning_effort is a Groq extension; a stock vLLM/OpenAI endpoint 400s on it.
        # Only send it to Groq — vLLM gets thinking control via the /think|/no_think
        # directive already appended to the prompt.
        if reasoning_effort and "groq" in base_url:
            body["reasoning_effort"] = reasoning_effort
        # vLLM (Qwen3.x) reasoning switch: the /no_think prompt directive isn't honoured by
        # every build, so pass the native chat_template_kwargs.enable_thinking too. OFF ->
        # the model writes .content directly instead of burning the budget on .reasoning.
        if _is_reasoning_model(model) and "groq" not in base_url:
            on = thinking_on() if think_override is None else think_override
            body["chat_template_kwargs"] = {"enable_thinking": on}
        for attempt in range(retries + 1):
            r = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
                timeout=60,
                verify=verify,
            )
            if r.status_code == 429 and attempt < retries:
                wait = _retry_after(r) or min(2 ** attempt, 8)
                log.warning("429 from %s, retry %d/%d in %.1fs", base_url, attempt + 1, retries, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return LLMClient._content(r.json())
        r.raise_for_status()  # exhausted retries -> raise last 429
        return LLMClient._content(r.json())

    def _stub(self, prompt: str) -> str:
        return (
            "[STUB ANSWER — no live LLM configured]\n"
            "Based on the retrieved context, the relevant provisions are cited below. "
            "Configure GROQ_API_KEY (or a vLLM endpoint) for a real grounded answer."
        )


@lru_cache
def get_llm() -> LLMClient:
    return LLMClient()
