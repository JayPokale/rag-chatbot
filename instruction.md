# GST RAG — Server Deployment Reference

Target server: `sobhan@103.42.201.28` (IIT Hyderabad HPC, Slurm)
Public URL: `https://gst.jaypokale.me` (cloudflared named tunnel `gst-demo`)

---

## Server topology

| Layer | Detail |
|-------|--------|
| Login node | `slurm-login01` — git pull here, never run the server here |
| Compute node | `slurm-comp01`, partition `gpu-a100` |
| Home disk | NFS, 500 GB, **100% full** — do NOT write to `$HOME` for caches |
| RAM disk | `/dev/shm`, ~126 GB tmpfs per job — venv + HF weights go here |
| GPU | A100 (gres `gpu:1`); CUDA visible but currently oversubscribed — server runs CPU |
| Python | System python3.10 has no `ensurepip`; use `uv` (at `~/.local/bin/uv`) for Python 3.12 |

---

## What lives where

| Thing | Location | Notes |
|-------|----------|-------|
| Repo | `~/jay_pokale/rag-chatbot` | git-cloned, `git pull` for updates |
| Statute index | `qdrant_data/` (in repo) | committed to git — 72 MB SQLite; auto-syncs on pull |
| Cases index | `qdrant_data_cases/` | ~3 GB, **NOT in git** — must be rsynced/scped manually if needed |
| HF model weights | `/dev/shm/hf_cache` | ephemeral; re-downloaded from HF every new Slurm job (~9.4 GB: bge-m3 + reranker + DeBERTa) |
| venv | `/dev/shm/venv` | ephemeral; rebuilt every new Slurm job (~5 min with uv) |
| uvicorn log | `/dev/shm/uvicorn.log` | ephemeral |
| Cloudflared config | `~/.cloudflared/` | persistent in home; tunnel `gst-demo` pre-configured |
| `.env` | repo root | gitignored — must be created manually on server |

---

## `.env` requirements

```bash
# API key (at least one LLM provider)
GROQ_API_KEY=gsk_...

# Do NOT set GST_SINGLE_MODEL=qwen/... — that pins a weak model
# Reranker must be CPU on this node
RERANK_DEVICE=cpu
```

Copy from laptop:
```bash
scp -i ~/ssh_key_coeft .env sobhan@103.42.201.28:~/jay_pokale/rag-chatbot/
```

---

## Full startup sequence (new session)

### 1. On your laptop — push latest code
```bash
git push
```

### 2. SSH → login node → pull
```bash
ssh -i ~/ssh_key_coeft sobhan@103.42.201.28
cd ~/jay_pokale/rag-chatbot
git pull --ff-only
```

### 3. Grab a compute node
```bash
srun --partition=gpu-a100 --gres=gpu:1 --cpus-per-task=8 --mem=128G --time=03:00:00 --pty bash
```

### 4. On the compute node — start everything
```bash
cd ~/jay_pokale/rag-chatbot
export APP_USERNAME=admin APP_PASSWORD='yourpass'
bash scripts/serve_ram.sh
```

That's it. `serve_ram.sh` handles venv build, index copy to RAM, uvicorn, and the cloudflared tunnel. Ctrl-C stops both.

---

## What `serve_ram.sh` does

1. Puts **everything** in `/dev/shm` (bypasses the full home disk):
   - `HF_HOME=/dev/shm/hf_cache`
   - `TMPDIR=/dev/shm/piptmp`
   - venv at `/dev/shm/venv` via `uv venv --python 3.12`
2. Installs `requirements.txt` + `requirements-ml.txt` + torch cu124 (first run ~5 min)
3. Execs `serve_demo.sh` which:
   - **Always** `rm -rf /dev/shm/qdrant_data && cp -r qdrant_data /dev/shm/` (prevents stale-copy `indexed_chunks=0`)
   - Copies cases index only if `qdrant_data_cases/` exists in repo root
   - Sets `QDRANT_PATH=/dev/shm/qdrant_data`, `RERANK_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=""`
   - Starts uvicorn on `0.0.0.0:8011`, waits for `/health` 200
   - Runs `cloudflared tunnel run --protocol http2 gst-demo` in foreground

---

## Troubleshooting

### `indexed_chunks=0` after startup
Stale or empty `/dev/shm/qdrant_data` from a prior failed run. Fixed in `serve_demo.sh` (always fresh copy). If it still happens:
```bash
rm -rf /dev/shm/qdrant_data
cp -r ~/jay_pokale/rag-chatbot/qdrant_data /dev/shm/
curl http://127.0.0.1:8011/health
```

### `[Errno 28] No space left on device`
Home disk is full. Make sure you're using `serve_ram.sh`, NOT `serve_demo.sh` directly. All writes must target `/dev/shm`.

### `python3 -m venv` fails (no ensurepip)
Expected on system python3.10. `serve_ram.sh` uses `uv venv --python 3.12` which sidesteps this entirely.

### uvicorn dies on startup
Check the log:
```bash
tail -40 /dev/shm/uvicorn.log
```
Common causes: missing `.env`, bad API key, port 8011 already in use (stale uvicorn from prior run).

### Kill stale processes before restarting
```bash
pkill -f "uvicorn gst_rag.api" 2>/dev/null
pkill -f "cloudflared tunnel" 2>/dev/null
rm -rf /dev/shm/qdrant_data /dev/shm/venv /dev/shm/hf_cache
```

### Check health manually
```bash
curl -s http://127.0.0.1:8011/health | python3 -c "import sys,json; d=json.load(sys.stdin); print(d)"
```
Expected: `indexed_chunks=3302` (statute-only) or higher if cases index is also loaded.

---

## Freeing home disk (optional but recommended)

If ~12 GB freed in `$HOME`, you can persist HF weights across jobs (avoids 9.4 GB re-download per session):
```bash
export HF_HOME=$HOME/.cache/huggingface  # before running serve_ram.sh
```

Things to delete from home to free space:
- Old conda envs: `conda env list` → `conda env remove -p <path> -y`
- Pip caches: `pip cache purge`
- Old uv cache: `rm -rf ~/.cache/uv`
- Old HF snapshots: `~/.cache/huggingface/hub/`

---

## Ingesting on the server — ONE command for everything

`scripts/ingest_all.sh` runs BOTH passes sequentially: statute/PDFs → primary index
(`qdrant_data/`), then case-law markdown → reference index (`qdrant_data_cases/`).
Two separate Qdrant indexes by design; case rerank scores are soft-discounted
(`retrieval.reference_weight: 0.85`) so statute/PDF hits outweigh case-law.

```bash
# on the compute node, with serving STOPPED (single-writer index):
#   1. put new PDFs under data/raw/, case .md under data/raw/cases_md/
#   2. run it (FIRST run after the 2026-07-03 chunker fixes MUST be FRESH=1):
FRESH=1 CONTEXTUAL=1 bash scripts/ingest_all.sh   # CONTEXTUAL=1 = best embeddings
                                                  #   (1 LLM context line per statute
                                                  #   chunk; needs a live LLM key)
#   later doc-additions: bash scripts/ingest_all.sh          (incremental, no flags)
#   statute-only rebuild: FRESH=1 FRESH_CASES=0 bash scripts/ingest_all.sh
#   3. restart serving
bash scripts/serve_ram.sh
```

The cases pass is RESUMABLE — if the Slurm job dies, re-run `ingest_all.sh`: the statute
pass no-ops (manifest) and cases continue where they stopped. Individual wrappers
(`server_ingest.sh`, `reingest_cases.sh`) still work standalone.

**Contextual ingest LLM:** with `CONTEXTUAL=1`, the per-chunk context calls default to the
on-cluster vLLM at `http://slurm-comp01:8001/v1` (model `Qwen/Qwen2.5-14B-Instruct-AWQ`) —
free, fast, no cloud rate limits. Verify it's up first:
```bash
curl http://slurm-comp01:8001/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-14B-Instruct-AWQ","messages":[{"role":"user","content":"Say hello!"}]}'
```
Override with `INGEST_LLM_URL` / `INGEST_LLM_MODEL`, or `INGEST_LLM=cloud` to use the `.env`
cloud keys instead. The ingest script blanks the cloud keys so the client uses this endpoint.

**OCR:** scanned / garbled PDF pages are auto-OCR'd at ingest (engines in
`requirements-ml.txt`: easyocr GPU-capable, pytesseract where the system binary exists;
per-page disk cache at `data/.ocr_cache.json`). The `/dev/shm` venv picks these up
automatically on the next `serve_ram.sh` rebuild after `git pull`.

Time on the A100: statute ~15-25 min (+15-40 with CONTEXTUAL=1); cases ~30-45 min —
grab a 3h Slurm allocation to be comfortable.

**Git divergence warning:** `qdrant_data/` is tracked in git. After a server-side ingest
the server's index is newer than the repo's — commit+push it *from the server*
(`git add qdrant_data && git commit && git push`), or the next `git pull` will conflict.

---

## Scripts reference

| Script | Purpose |
|--------|---------|
| `scripts/serve_ram.sh` | **Main launcher** for full-home nodes. All-in-RAM, uses uv+py3.12. |
| `scripts/serve_demo.sh` | Core server script (index→RAM, uvicorn, cloudflared). Called by serve_ram.sh. |
| `scripts/server_setup.sh` | One-time bootstrap: builds persistent `.venv` in repo dir. Use only if home disk has space. |
| `scripts/deploy.sh` | Repeatable pull+restart for systemd-managed deployments. |
| `scripts/ingest_all.sh` | **One-command full ingest**: statute/PDFs → `qdrant_data/`, then cases → `qdrant_data_cases/`. |
| `scripts/server_ingest.sh` | Statute-only pass: disk-built incremental ingest → swap into `qdrant_data/`. |
| `scripts/reingest_cases.sh` | Cases-only pass: headnote-only chunks → `qdrant_data_cases/` (resumable). |
| `deploy/gst-rag.service` | systemd unit (not usable without sudo; documented for future reference). |

---

## Index / data facts

- **Statute index**: `qdrant_data/collection/gst_chunks/storage.sqlite` — 3302 chunks, 72 MB, committed to git
- **Collection name**: `gst_chunks`
- **Cases index**: `qdrant_data_cases/` — ~3 GB, not in git, optional; enables case-law retrieval via `QDRANT_PATH_REF`
- **Port**: uvicorn on `8011` (not 8000)
- **Login gate**: set `APP_PASSWORD` env var before running to require HTTP basic auth on the public URL
