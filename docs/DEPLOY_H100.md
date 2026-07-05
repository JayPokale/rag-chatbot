# Deploy on the IITH H100 box

Target: `root@iit-hyderabad`, `/workspace/IITH_GST/`, single node — 128 vCPU · 708 GB RAM ·
1× **H100 NVL (95 GB)** · Ubuntu 22.04 · no Slurm · no sudo (you're root) · **tiny 64 MB
`/dev/shm`** (so nothing is staged in RAM — disk is fast and huge here).

On-box **vLLM** serves the answer model at `http://127.0.0.1:8001/v1`
(`Qwen/Qwen3.6-27B-FP8`, reasoning-capable). bge-m3 + reranker + NLI run on the H100.

---

## 1. Get the code onto the box (via GitHub)

The repo (with the committed statute index + OCR cache) is on GitHub:
`github.com/JayPokale/rag-chatbot`. Create a **Personal Access Token** (GitHub → Settings →
Developer settings → Fine-grained token, repo read) and clone:

```bash
cd /workspace/IITH_GST
git clone https://<YOUR_TOKEN>@github.com/JayPokale/rag-chatbot.git
cd rag-chatbot
```

> The clone already contains a working **statute index** (`qdrant_data/`, ~3302 chunks) and
> the OCR cache — so you can serve immediately (step 4) without ingesting. Re-ingest
> (step 3) only to apply the latest chunker fixes + contextual retrieval + case law.

### Transferring the raw documents (only needed if you re-ingest)

`data/raw/` (PDFs + `cases_md/`) is **git-ignored** (too large / not for the repo), so move
it directly from your laptop — this is the one thing GitHub won't carry:

```bash
# from your laptop (fast, resumable):
rsync -avz --progress data/raw/ root@<box>:/workspace/IITH_GST/rag-chatbot/data/raw/
# no ssh access to the box? tar it and move via any file channel:
tar czf raw.tgz data/raw && <upload raw.tgz>; then on the box: tar xzf raw.tgz
```

If GitHub is genuinely your only channel, you can force-add them
(`git add -f data/raw && git commit && git push`) — but expect a big repo and GitHub's
100 MB/file limit; rsync is the right tool.

---

## 1b. One-time environment setup (do this once)

```bash
bash scripts/setup_env.sh        # builds .venv, installs torch+FlagEmbedding, pre-downloads
                                 # bge-m3, and VERIFIES the embedder is real (fails loudly)
```

If it fails, it prints the real reason (import conflict vs HuggingFace-unreachable) — fix
that once and you never touch it again. After it succeeds, running the project is only
`source .venv/bin/activate` + ingest/serve.

### GPU sharing note (important on this box)

The shared vLLM is launched with `--gpu-memory-utilization 0.92`, so it holds ~88 GB of the
95 GB H100 (`nvidia-smi --query-compute-apps=...` shows it). That starves the embedding
models. Two ways to get a fast, real embed:

- **Best:** ask for the vLLM to run at `--gpu-memory-utilization 0.6` (frees ~30 GB) — then
  the ingest embeds on the H100 at full speed.
- **If you can't touch the vLLM:** embed on CPU (`INGEST_EMBED_CPU=1`). Fine for the ~3.3k
  statute chunks (a few minutes on 128 cores); the 417k-chunk **case** index is the slow one
  on CPU — give it GPU headroom or run it overnight.

## 2. Configure `.env`

```bash
cp deploy/env.server.example .env
# it already points the LLM at the on-box vLLM (127.0.0.1:8001, Qwen3.6-27B-FP8),
# puts models on the H100 (RERANK_DEVICE=cuda), and turns the query log on.
# set APP_PASSWORD in .env (or export it) to protect the public URL.
```

Confirm the vLLM is up:

```bash
curl http://127.0.0.1:8001/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.6-27B-FP8","messages":[{"role":"user","content":"Say hello!"}],"max_tokens":64}'
```

---

## 3. Ingest (optional but recommended — corrected index + contextual + cases)

```bash
# one command: statute/PDFs -> qdrant_data/, then case-law -> qdrant_data_cases/
FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh
```

- Uses the H100 for embeddings and the on-box vLLM for the per-chunk contextual lines
  (no cloud, no rate limits). Caches go to disk automatically (the 64 MB `/dev/shm` is
  detected and skipped).
- `INGEST_LLM=cloud` to use `.env` cloud keys instead; `INGEST_LLM_URL` / `INGEST_LLM_MODEL`
  to point elsewhere.
- Rates are extracted from notifications into `data/rates_extracted.json` (document-driven).
- Time on the H100: statute ~10–20 min (+ contextual), cases ~20–40 min. Resumable.

---

## 4. Serve (API + UI + public URL)

```bash
bash scripts/serve_h100.sh          # builds .venv/frontend on first run, uvicorn :8011
```

It builds the venv + frontend if missing, checks the vLLM, starts uvicorn on `:8011`,
waits for health, and prints the chunk count.

### Public URL via cloudflared

You said you'll copy the cloudflared binary + tunnel creds (`~/.cloudflared/`) over. Run the
tunnel from `/workspace/IITH_GST/Giridhar`. Two options:

```bash
# A) quick ephemeral URL (no named tunnel needed):
cloudflared tunnel --url http://localhost:8011

# B) your named tunnel (creds in ~/.cloudflared/, ingress -> http://localhost:8011):
TUNNEL=gst-demo bash scripts/serve_h100.sh
```

Make sure the tunnel's ingress maps the hostname to **`http://localhost:8011`** (the port
`serve_h100.sh` uses — override with `PORT=`). The vLLM owns `8001`, so keep them distinct.

---

## 5. Verify + review

```bash
curl -s http://127.0.0.1:8011/health | python -m json.tool   # chunks, backends, build, legal
python scripts/smoke_queries.py                              # one live query per route
python scripts/show_query_log.py --full                     # review Q/A + citations for quality
```

`/health` should show `indexed_chunks` > 0, `backends.qdrant = embedded`, and the `build`
block (version/author/commit). The query log (`data/query_log/<date>.jsonl`) captures every
question, full answer, route, confidence, and cited documents for your quality iteration.

## Notes

- **Extended thinking:** the UI has a brain toggle; when on, Qwen3.6 reasons before
  answering (better on hard multi-provision / computation questions, slower). Server-wide
  default is `GST_THINKING` in `.env` (off). Per request wins over the env.
- **No Slurm / no `/dev/shm`:** everything runs on disk + the H100; the old RAM-staging
  scripts (`serve_ram.sh`) are for the Slurm box and not needed here.
