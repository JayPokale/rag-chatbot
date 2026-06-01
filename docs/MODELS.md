# Open-Source Model Comparison + Groq Setup

All models below are **open-weight**. Groq is only a *host* (free, fast inference) —
the models it serves (Llama, Gemma, Qwen, DeepSeek) are open source, so using Groq
does NOT violate the "open models only" rule. Swap `LLM_BASE_URL` to self-hosted
vLLM/TGI in production with zero code change.

## Generation LLM — candidates

| Model | Size | License | Groq id | Notes for GST RAG |
|-------|------|---------|---------|-------------------|
| **Llama-3.3-70B-Instruct** ⭐ | 70B | Llama Community | `llama-3.3-70b-versatile` | Best grounding + instruction-following + refusal in the free tier. **Default.** |
| Llama-3.1-8B-Instruct | 8B | Llama Community | `llama-3.1-8b-instant` | Cheap tier: router, verifier, decomposition. Fast. |
| **Gemma 2 9B-it** | 9B | Gemma | `gemma2-9b-it` | Strong for size, very fast on Groq. Good cheap-tier alt; weaker long-context reasoning than 70B. |
| **Gemma 2 27B-it** | 27B | Gemma | (self-host) | Sweet spot quality/cost if self-hosting. Not on Groq free. |
| Qwen2.5-72B-Instruct | 72B | Qwen | `qwen-2.5-32b` (32B on Groq) | Excellent multilingual (Hindi/regional GST queries). Strong reasoning. |
| DeepSeek-R1-Distill-70B | 70B | MIT | `deepseek-r1-distill-llama-70b` | Reasoning-heavy; useful as the **debate judge** for ambiguous law. Slower. |
| Mistral-Small-3 (24B) | 24B | Apache-2.0 | (self-host) | Permissive license, good mid-tier. |

### On "Gemma 4"
No Gemma 4 as of this build (Jan 2026 cutoff). Current line = **Gemma 2** (9B/27B)
and **Gemma 3** previews. The registry uses `gemma2-9b-it` (Groq-available). When
Gemma 3/4 lands on Groq, just change the id in `configs/models.yaml` / env — no code
change.

### Verdict for this system
- **Generation:** Llama-3.3-70B (Groq now → self-host vLLM later).
- **Cheap tier (router/verifier/decompose):** Llama-3.1-8B-instant or Gemma2-9B-it.
- **Multilingual queries:** route to Qwen2.5.
- **Debate judge:** DeepSeek-R1-distill-70B (reasoning) when escalated.

Why not a bigger/closed model? In RAG the **knowledge lives in retrieval, not weights**.
A grounded 70B over good context beats a closed frontier model over bad context.
Spend effort on retrieval (hybrid + rerank + temporal), not model size.

## Embedding — candidates

| Model | License | Why |
|-------|---------|-----|
| **BAAI/bge-m3** ⭐ | MIT | Dense + sparse in ONE model (free hybrid) + multilingual (Hindi). **Default.** |
| intfloat/e5-large-v2 | MIT | Strong dense-only English alt. |
| nomic-embed-text-v1.5 | Apache-2.0 | Long context, open. |
| jina-embeddings-v3 | CC-BY-NC | Good but non-commercial license — avoid for prod. |

## Reranker

| Model | License | Why |
|-------|---------|-----|
| **BAAI/bge-reranker-v2-m3** ⭐ | Apache-2.0 | Best open cross-encoder; big precision lift on legal text. |
| jina-reranker-v2 | CC-BY-NC | Non-commercial — avoid. |

## Groq quick setup (current free path)

```bash
export GROQ_API_KEY=gsk_...        # from console.groq.com (free)
# client auto-targets Groq + open models when GROQ_API_KEY is set
.venv/bin/python scripts/demo_query.py "GST treatment of ITC for motor vehicles?"
```

The LLM client (`gst_rag/llm/client.py`) detects `GROQ_API_KEY` and points at
`https://api.groq.com/openai/v1` with `llama-3.3-70b-versatile`. No key → deterministic
stub (pipeline still runs for dev/tests).

## Production migration (Groq → self-host)
1. Stand up vLLM: `vllm serve meta-llama/Llama-3.3-70B-Instruct --port 8001`.
2. Set `LLM_BASE_URL=http://localhost:8001/v1`, unset `GROQ_API_KEY`.
3. Done — same OpenAI-compatible interface. Data never leaves your infra (tax-grade privacy).
