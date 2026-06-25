# AI Model API

> Empirically tested 2026-06-24. No official docs exist (thanks, Prof).  
> Base URL: `https://103.230.85.253/aimodelapi/v1`  
> Auth: `Bearer <token>`

---

## Quick Start

```bash
curl -sk 'https://103.230.85.253/aimodelapi/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <token>' \
  -d '{
    "model": "gemma-4-31b",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 200
  }'
```

---

## Architecture

OpenAI-compatible wrapper over two backend inference engines:

| Provider ID | Engine | Status |
|---|---|---|
| 1 | LM Studio | **DOWN** (502 Bad Gateway as of 2026-06-24) |
| 2 | vLLM | **UP** |

All working models are on Provider 2 (vLLM).

---

## Models

### Working Models

| Model Name | Vision | Chain-of-Thought | Notes |
|---|---|---|---|
| `gemma-4-31b` | Yes | No | Primary model. Fast, general purpose. |
| `sarvam-30b` | No | **Yes** (`<think>` tags) | Slower. Reasoning model — exposes full CoT in response. |

### Registered but Non-Functional

| Model Name | Error |
|---|---|
| `google/gemma-3n-e4b` | `model_not_found` |
| `qwen/qwen3-vl-30b` | `model_not_found` |
| `qwen/qwen3-coder-30b` | `model_not_found` |
| `qwen/qwen3-coder-next` | `model_not_found` |
| `qwen/qwen3.6-35b-a3b` | 502 (LM Studio down) |
| `qwen2.5-coder-7b-instruct` | 502 (LM Studio down) |
| `sarvam-105b` | 502 (vLLM down) |
| `qwen3.5-27b-...-distilled` | `model_not_found` |
| `text-embedding-bge-large-en-v1.5` | `internal_error` |
| `text-embedding-bge-reranker-large` | `internal_error` |

---

## Endpoints

### `GET /v1/models`

Lists all registered models (active and inactive).

```bash
curl -sk 'https://103.230.85.253/aimodelapi/v1/models' \
  -H 'Authorization: Bearer <token>'
```

**Response schema** (custom, not standard OpenAI):
```json
[
  {
    "Id": 16,
    "Name": "gemma-4-31b",
    "Provider": 2,
    "IsVisionModel": true,
    "IsEmbeddingModel": false,
    "IsChatModel": true,
    "IsActive": true
  }
]
```

> `IsActive: true` does **not** guarantee the model works — many active models return errors.

---

### `POST /v1/chat/completions`

Main inference endpoint.

#### Request Parameters

| Parameter | Type | Works | Notes |
|---|---|---|---|
| `model` | string | ✅ | Required. See working models above. |
| `messages` | array | ✅ | Required. Supports `system`, `user`, `assistant` roles. |
| `temperature` | float | ✅ | 0.0–2.0. `0.0` = deterministic. |
| `top_p` | float | ✅ | Nucleus sampling. 0.0–1.0. |
| `top_k` | int | ✅ (accepted) | LM Studio param. Passed through, behavior unverified. |
| `min_p` | float | ✅ (accepted) | Passed through, behavior unverified. |
| `repetition_penalty` | float | ✅ (accepted) | Passed through, behavior unverified. |
| `seed` | int | ✅ | Reproducible output when combined with `temperature: 0.0`. Verified deterministic. |
| `max_tokens` | int | ⚠️ | **Partially broken.** Accepted but model often ignores limit and generates until EOS. Do not rely on for length control. |
| `stream` | bool | ✅ | SSE streaming. Works on both models. See Streaming section. |
| `response_format` | object | ⚠️ | `{"type": "json_object"}` accepted but not strictly enforced — model may wrap JSON in markdown fences. |
| `stop` | array | ❌ | Stop sequences accepted but **not honored**. Model ignores them. |
| `n` | int | ❌ | Multiple completions not supported. Always returns 1 choice. |
| `frequency_penalty` | float | ❌ | Causes request timeout (~120s). Do not use. |
| `presence_penalty` | float | ✅ (accepted) | No noticeable effect observed. |
| `logprobs` | bool | ❌ | Always returns `null`. Not supported. |
| `top_logprobs` | int | ❌ | Not supported. |
| `tools` | array | ❌ | Tool/function calling not implemented. Model ignores tools and answers directly. |
| `tool_choice` | string | ❌ | Ignored. |

#### Messages Format

Standard OpenAI roles:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
    {"role": "user", "content": "How are you?"}
  ]
}
```

Multi-turn conversations work correctly.

#### Vision / Multimodal (gemma-4-31b only)

Multimodal content array format supported:

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "<url_or_base64>"}}
    ]
  }]
}
```

**Caveats:**
- Server fetches image URLs server-side. URLs that block server IPs (e.g., Wikipedia) return 403.
- Base64 PNG tested: returned "broken data stream" — may require valid image encoding.
- `sarvam-30b` does not support vision despite what `/v1/models` says.

---

### `POST /v1/embeddings`

**Broken.** Returns `{"error":"internal_error","message":"LM Studio embeddings API error"}` for all embedding models.

---

## Response Format

### Non-Streaming

**Warning:** This API uses a **non-standard response field**. Content is in `message.textContent`, not `message.content`.

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1782302585,
  "model": "gemma-4-31b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "textContent": "Hello! How can I help you?",
      "contentArray": null,
      "images": null,
      "isMultimodal": false
    },
    "finish_reason": "stop",
    "logprobs": null
  }],
  "usage": {
    "prompt_tokens": 17,
    "completion_tokens": 83,
    "total_tokens": 100,
    "completion_tokens_details": {}
  },
  "stats": {},
  "system_fingerprint": ""
}
```

**Accessing content in Python:**
```python
response["choices"][0]["message"]["textContent"]  # NOT ["content"]
```

**`finish_reason`** — always `"stop"` regardless of why the model stopped. Even when `max_tokens` is exceeded, `"length"` is not returned.

### Streaming (SSE)

Add `"stream": true` to request. Response is Server-Sent Events.

```
data: {"id":"chatcmpl.xxx","object":"chat.completion.chunk","created":...,"model":"gemma-4-31b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl.xxx","object":"chat.completion.chunk","created":...,"model":"gemma-4-31b","choices":[{"index":0,"delta":{"content":"Hello","reasoning_content":null,"tool_calls":[]},"finish_reason":null}]}

data: [DONE]
```

**Streaming uses `delta.content`** (standard field), not `delta.textContent`. This inconsistency is intentional (or a bug — who knows).

**Parse streaming in Python:**
```python
import httpx, json

with httpx.stream("POST", url, headers=headers, json=payload) as r:
    for line in r.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            chunk = json.loads(line[6:])
            token = chunk["choices"][0]["delta"].get("content", "")
            print(token, end="", flush=True)
```

---

## Model-Specific Notes

### `gemma-4-31b`

- Fast, general-purpose, reliable.
- Vision-capable (image URL/base64 input) — but server-side URL fetching is fragile.
- Without `tools` defined, multi-turn context can cause the model to hallucinate raw tool-call syntax in responses (e.g., `<|tool_call>call:get_weather{location: "Paris"}<tool_call|>`). Avoid assistant-role messages that imply tool use.
- `seed` + `temperature: 0.0` produces identical outputs across runs (verified).

### `sarvam-30b`

- Reasoning/thinking model. All responses include a `<think>...</think>` block before the actual answer.
- The `<think>` block is verbose (often 5–10x the final answer in tokens) and is included in `textContent`.
- Streaming exposes `<think>` chunks in real-time — plan for it if streaming to a UI.
- Strip think tags before displaying to users:

```python
import re

def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
```

- Costs significantly more tokens than `gemma-4-31b` for equivalent output due to CoT verbosity.
- No vision support.

---

## Error Reference

| Error | Message | Cause |
|---|---|---|
| `model_not_found` | `Model 'X' not found` | Model registered but not loaded on any backend |
| `internal_error` | `LM Studio API error: 502 Bad Gateway` | LM Studio backend down |
| `internal_error` | `vLLM API error: 502 Bad Gateway` | vLLM backend down |
| `internal_error` | `LM Studio embeddings API error` | Embeddings broken globally |
| `internal_error` | `The request was canceled due to the configured HttpClient.Timeout of 120 seconds` | Request hit 120s server timeout (triggered by `frequency_penalty`) |
| `internal_error` | `Failed to load image: broken data stream` | Malformed base64 image |
| `internal_error` | `403 Forbidden` (image URL) | Server IP blocked by image host |

---

## Usage in Python (Requests)

```python
import requests, re

BASE_URL = "https://103.230.85.253/aimodelapi/v1"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": "Bearer <token>",
}

def chat(model: str, messages: list, **kwargs) -> str:
    payload = {"model": model, "messages": messages, **kwargs}
    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers=HEADERS,
        json=payload,
        verify=False,  # self-signed cert
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["textContent"]
    # Strip think tags if using sarvam-30b
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# Basic usage
reply = chat("gemma-4-31b", [{"role": "user", "content": "What is RAG?"}])

# With system prompt
reply = chat(
    "gemma-4-31b",
    [
        {"role": "system", "content": "Answer only in bullet points."},
        {"role": "user", "content": "What is RAG?"},
    ],
    temperature=0.7,
    top_p=0.9,
)

# Deterministic (same output every run)
reply = chat(
    "gemma-4-31b",
    [{"role": "user", "content": "Summarize this: ..."}],
    temperature=0.0,
    seed=42,
)
```

---

## OpenAI SDK Compatibility

The API is **mostly** OpenAI-compatible but will break standard SDK usage because:

1. Response content is in `message.textContent` not `message.content`
2. `finish_reason` is always `"stop"` — never `"length"` or `"tool_calls"`
3. `logprobs` always returns `null`
4. Tool calling is not implemented

**Do not use the `openai` Python library directly** without a custom response parser.

---

## Known Bugs / Limitations Summary

| Feature | Status | Workaround |
|---|---|---|
| `max_tokens` enforcement | Broken — model ignores limit | Accept variable-length responses |
| `stop` sequences | Not honored | Post-process response client-side |
| `n > 1` completions | Not supported | Make N separate requests |
| `frequency_penalty` | Causes 120s timeout | Do not use |
| `logprobs` | Always null | Not available |
| Tool calling | Not implemented | Prompt-engineer JSON output instead |
| Embeddings endpoint | Internal error | Not usable |
| Vision URL fetching | Fragile — server IP often blocked | Use base64 (format issues remain) |
| `finish_reason` | Always "stop" | Don't rely on it for length detection |
