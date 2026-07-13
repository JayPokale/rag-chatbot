<div align="center">

# ⚖️ GST RAG Chatbot

**Production-grade Retrieval-Augmented Generation for Indian GST law.**

Answers questions over GST *Acts · Rules · Notifications · Circulars · Instructions · Case law* —
with citations, confidence gating, a faithfulness verifier, and honest abstention.

![Open weights](https://img.shields.io/badge/models-100%25_open--weight-2b8a3e)
![Self-hosted](https://img.shields.io/badge/LLM-self--hosted_vLLM-7048e8)
![No retrain](https://img.shields.io/badge/law_updates-zero_retraining-1971c2)
![Tests](https://img.shields.io/badge/tests-355%2B_green-2b8a3e)
![Retrieval](https://img.shields.io/badge/hit%40k-0.94-e8590c)

</div>

---

## ✨ Why this is not a toy RAG

GST isn't one retrieval problem — it's several. The pipeline **routes each query** to the engine
that can answer it correctly, retrieves legally-structured evidence, and **refuses to answer from
weak sources**.

| Query type | Engine | Touches LLM? |
| --- | --- | --- |
| 💬 **Chitchat / meta** | Direct reply | no |
| 🧮 **Computation** | Deterministic formulas — §50 interest · §47 late fee · Rule 42 reversal | no |
| 🔢 **Rate / HSN lookup** | Structured bitemporal rate table | no |
| 📖 **Provision / interpret** | Hybrid RAG (dense + sparse), dual index | yes |
| 🧭 **Procedural / how-to** | Hybrid RAG | yes |
| 🔗 **Multi-hop / cross-ref** | Deep retrieve + 2-hop citation graph | yes |

On top of routing: a **security gate** (prompt-injection scan + PII redaction, on input *and*
output), **multi-turn condensing**, **HyDE** query expansion, **weighted RRF fusion**,
**cross-encoder rerank**, **small-to-big** parent expansion, a **CRAG corrective-retrieval loop**
(grade → rewrite → re-retrieve), a **confidence gate** feeding a **blended fallback** or **honest
abstain**, a local **NLI faithfulness verifier** (DeBERTa-v3, zero API cost), a **POL gate**
(bitemporal freshness + citation coverage), **cross-device chat sync**, and **👍/👎 feedback
capture**.

Knowledge lives in the vector / graph / table stores — **not in the model weights** — so a new
notification goes live on the next query with **zero retraining**.

---

## 🧱 Open stack

| Layer | Choice |
| --- | --- |
| **LLM** | Self-hosted **vLLM** (`Qwen/Qwen3.6-27B-FP8`) — chain-of-thought disabled by default (`enable_thinking=false`); OpenRouter `:free` fallback; stub last |
| **Embeddings** | `BAAI/bge-m3` — dense **+** sparse from one model, multilingual |
| **Reranker** | `BAAI/bge-reranker-v2-m3` — cross-encoder (batched) |
| **NLI verifier** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` — local, zero API cost |
| **Vector DB** | Qdrant — hybrid dense+sparse, embedded-file or server, INT8 quantization |
| **Rates DB** | Postgres — bitemporal rate/HSN table (in-memory fallback) |
| **Graph** | Neo4j / in-memory — citation cross-reference graph |
| **Cache** | Redis — semantic cache (off by default: accuracy > latency) |
| **OCR** | Tesseract — scanned/image-only PDFs (torch-safe) |
| **Frontend** | React + Vite + Tailwind — SSE token streaming |

> Every external store has a **graceful in-memory fallback**, so the pipeline + tests run offline anywhere.

---

# Part 1 — Ingestion pipeline (offline)

Turns raw government PDFs into a clean, deduplicated, **legally-structured** knowledge base.

```mermaid
flowchart TD
    RAW[("📂 data/raw<br/>Acts · Rules · Notifications<br/>Circulars · Instructions · Case law")] --> CRAWL["🕷️ Authority-aware crawler<br/>Act › Rules › Notification › Circular › Case<br/>hash-based new/changed detection"]
    CRAWL --> PARSE["📄 PDF parsing — PyMuPDF"]
    PARSE -->|"digital text"| CHUNK
    PARSE -->|"scanned pages"| OCR["🔍 Tesseract OCR<br/>per-page-hash cache — OCR once, ever"]
    OCR --> CHUNK["⚖️ Legal-aware chunking<br/>statute · layout · case · semantic splitters<br/>breadcrumbs + parent sections + effective dates"]
    CHUNK --> DEDUP["🧹 Deduplication<br/>content-hash, intra-document"]
    DEDUP --> EMB["🧬 BGE-M3 embeddings<br/>dense ⊕ sparse · INT8 quantized"]
    EMB --> QD[("🗄️ Qdrant<br/>hybrid vector index")]
    CHUNK --> GRAPH[("🕸️ Citation graph<br/>§16 → §17 → Rule 42 → Notif 11/2017")]
    CHUNK --> RATES[("📊 Rate / HSN tables<br/>bitemporal, structured")]

    classDef store fill:#d0ebff,stroke:#1971c2,color:#111
    classDef proc fill:#f3f0ff,stroke:#7048e8,color:#111
    classDef safe fill:#d3f9d8,stroke:#2b8a3e,color:#111
    class RAW,QD,GRAPH,RATES store
    class CRAWL,PARSE,OCR,EMB proc
    class CHUNK,DEDUP safe
```

### 1 · Raw documents

All GST source PDFs (digital + scanned) live under `data/raw/`:

```
data/raw/
├── statutes/                  ← CGST/IGST/UTGST Acts + Rules, split PER-ACT
├── GSTCouncil/cgst_circulars/ ← 283 circulars (2017–2025, English only)
├── *.pdf                      ← notifications, instructions, guidelines (loose)
└── (case law → data_cases/, its OWN Qdrant index)
```

> **Why statutes are split per-Act:** breadcrumbs and graph provision keys are *not* namespaced by
> Act. Ingesting one combined PDF would merge **CGST §12** (time of supply) with **IGST §12** (place
> of supply) into a single "Section 12" — the exact collision behind IGST hallucinations. One file
> per Act keeps them distinct. Fetch statutes with `scripts/fetch_statutes.py`, circulars with
> `scripts/fetch_gst_circulars.py` (Hindi duplicates auto-skipped).

### 2 · Authority-aware crawler

Walks files in **legal-priority order** (Act › Rules › Notifications › Circulars › Case law),
detects new/modified files by hash, skips unchanged ones. Authority order decides *who wins* if
cross-document dedup is ever enabled.

### 3 · PDF parsing — PyMuPDF with OCR fallback

- **Digital PDFs** → PyMuPDF text extraction (fast).
- **Scanned PDFs** (PyMuPDF returns ~nothing) → Tesseract OCR, **cached per page-hash** — a page is
  OCR'd once and never again unless it changes.

### 4 · Legal-aware chunking — the core stage

Naive fixed-size chunking **breaks law**: split §17(5) mid-list and *"ITC is blocked on motor
vehicles"* separates from the proviso that un-blocks it → the retriever feeds the model half a rule
→ confident wrong answer. **Solution: route each document to a splitter that matches its structure.**

| Splitter | For | How |
| --- | --- | --- |
| **A · Statute** | Acts/Rules (≥3 Section/Rule anchors) | one section = one chunk; an over-budget section splits at clause `(a)/(b)` **and proviso** boundaries, with the **chapeau (framing sentence) prepended to every clause** — each clause stays self-contained |
| **B · Layout** | Circulars / instructions | split at font/bold-detected headings from the PDF layout |
| **C · Case** | 17k judgments | index **headnote + holding only** → ~2–3 chunks per case, 40–74% smaller index — lawyers search holdings |
| **D · Semantic** | Unstructured prose | sentence-embedding cosine-drop split at topic shifts |

Every chunk carries metadata:

```
breadcrumb:       CGST Act > Chapter V > Section 17 > Clause (5)(b)
parent section:   full section text   (small-to-big retrieval)
source document · effective date
```

→ exact citations, section-aware ranking, and *match the precise clause, feed the LLM the whole
section*. Token budget 480, capped to bge-m3's 512-token window — **nothing silently truncates**.

### 5 · Deduplication

Content-hash based, **intra-document by default**: repeated headers / footers / boilerplate inside a
doc are dropped, but identical text across *different* docs is **kept** — a provision quoted in both
the bare Rules and a Guidelines doc stays citable from both. (Cross-doc dedup collapsed citation
diversity when tried; it remains a config switch, off by default.)

### 6 · Dense + sparse embeddings — BGE-M3

Each chunk becomes **two vectors from one model**:

- **Dense** — semantic meaning: *"ITC"* ≈ *"Input Tax Credit"* land near each other.
- **Sparse** — exact keywords: *"Section 74A"* keeps `74A` strong, which dense underweights.

Quantized to **INT8** → lower memory, faster search, negligible accuracy loss.

### 7 · Storage — three specialized indexes

- **Qdrant** — dense + sparse vectors, metadata, breadcrumbs, parent sections, dates.
- **Citation graph** — provision cross-references (`§16 → §17 → Rule 42 → Notification 11/2017`)
  power 2-hop multi-provision reasoning. A second, offline-built **case-citation index**
  (`case_graph.json`) maps every provision to the judgments citing it, ranked by **anchor
  intersection** — a case citing *both* §16 and Rule 86A outranks a hub case citing §16 alone.
- **Rate/HSN tables** — rates as structured rows: *"GST on mobile phones"* is a **table lookup**,
  not semantic retrieval → exact, un-hallucinatable, instant, trivially updatable.

---

# Part 2 — Query pipeline (online, streamed)

Turns a question into the right evidence, then hands it to the LLM — **or answers without one**.

```mermaid
flowchart TD
    Q(["💬 User query + chat history"]) --> SEC["🛡️ Security gate<br/>prompt-injection strip · PII redaction"]
    SEC --> MT["🔗 Multi-turn condense<br/>follow-up → standalone question"]
    MT --> U["🧠 Query understanding — zero LLM<br/>typo + form-code normalize · jargon expand<br/>extract sections / rules / HSN / dates · concept anchors"]
    U --> R{"🧭 Router"}

    R -->|"chitchat / meta"| CHAT["💬 Direct reply — no retrieval"]
    R -->|"vague topic"| CLR["🙋 Clarify — one question + quick-reply chips"]
    R -->|"computation"| COMP["🧮 Deterministic engine<br/>interest §50 · late fee §47 · ITC reversal Rule 42"]
    R -->|"rate / HSN"| TBL["🔢 Bitemporal rate-table lookup"]
    R -->|"provision / procedural"| STD["📖 Standard retrieve"]
    R -->|"multi-hop / cross-ref"| DEEP["🔗 Deep retrieve<br/>decompose · named-provision fetch · 2-hop graph · case-law citations"]

    STD --> CORE
    DEEP --> CORE
    subgraph CORE["🔎 Shared retrieval core"]
        direction TB
        HYDE["🔮 HyDE — hypothetical statutory passage joins the search text"]
        HYDE --> HYB["⚡ Hybrid search — dense ⊕ sparse · weighted RRF<br/>dual index: statute primary + case-law reference"]
        HYB --> RR["🎯 Cross-encoder rerank<br/>section boost · statute-first preference"]
        RR --> S2B["🔭 Small-to-big — matched clause → full parent section"]
        S2B --> DIV["🎲 Diversify — per-provision cap"]
    end

    CORE --> CRAG{"🔄 CRAG grader<br/>score · provision coverage · term overlap"}
    CRAG -->|"weak · up to 2 retries"| FIX["✏️ Rewrite abbreviations · relax doc-types · HyDE variant"]
    FIX --> HYB
    CRAG -->|"strong"| GATE{"🚦 Confidence gate"}
    COMP --> GATE
    TBL --> GATE

    GATE -->|"pass"| GEN["✍️ Grounded generation — streamed<br/>numbered citations · practitioner-style structure"]
    GATE -->|"fail"| BLEND["🌐 Blended fallback — ONE streamed pass<br/>corpus extracts + official web page + model knowledge<br/>trust order: corpus › web › memory"]

    GEN --> VFY["🔬 Faithfulness verify<br/>local NLI DeBERTa-v3 · LLM verifier"]
    VFY --> CITE["📎 Citation resolver<br/>renumber · dedupe · section-level labels"]
    CITE --> POL{"📅 POL gate<br/>bitemporal freshness · citation coverage"}
    POL -->|"stale / not-in-force"| ABST["🛑 Honest abstain"]
    BLEND -->|"LLM down"| ABST
    POL -->|"ok"| OUT["🧹 Output scan — redact leaked PII"]
    BLEND --> OUT
    CHAT --> OUT
    CLR --> OUT
    OUT --> ANS(["📜 Streamed answer<br/>citations · confidence · route badge · as-of date · 👍/👎"])
    ABST --> ANS

    classDef gate fill:#ffe8cc,stroke:#e8590c,color:#111
    classDef engine fill:#d3f9d8,stroke:#2b8a3e,color:#111
    classDef llm fill:#f3f0ff,stroke:#7048e8,color:#111
    classDef guard fill:#ffdeeb,stroke:#c2255c,color:#111
    class R,CRAG,GATE,POL gate
    class CHAT,CLR,COMP,TBL engine
    class HYDE,GEN,BLEND,VFY llm
    class SEC,OUT,ABST guard
```

> **Default path shown.** Off-by-default tiers (semantic cache, ColBERT late-interaction, true MMR,
> rerank calibration, LLM debate escalation, the hierarchical controller) are **eval-gated** — they
> ship in the codebase but only turn on when a measured eval proves they win on this corpus.

<details>
<summary><b>Text version</b></summary>

```
Query → SECURITY GATE → MULTI-TURN CONDENSE → UNDERSTAND (normalize · expand · anchor)
      → ROUTER ─┬─ chitchat     → direct reply (no retrieval)
                ├─ vague topic  → clarify (one question + chips)
                ├─ computation  → deterministic engine (§50 / §47 / Rule 42)
                ├─ rate / HSN   → bitemporal rate-table lookup
                └─ provision / procedural / multi-hop:
                     HyDE → HYBRID (dense ⊕ sparse · weighted RRF · dual index)
                     → CROSS-ENCODER RERANK (+ section boost) → SMALL-TO-BIG → DIVERSIFY
                     → CRAG grade ─┬─ strong → CONFIDENCE GATE
                                   └─ weak → rewrite / relax / HyDE-variant (≤2×) → re-retrieve
      → CONFIDENCE GATE ─┬─ pass → GROUNDED GENERATION (numbered citations, streamed)
                         │          → NLI VERIFY → CITATION RESOLVE → POL GATE
                         └─ fail → BLENDED FALLBACK (corpus + web + memory, one streamed pass)
      → OUTPUT SCAN → ANSWER (citations · confidence · route badge · as-of · feedback)
      → honest ABSTAIN only when even the fallback cannot answer
```

</details>

### 1 · Security gate
Strip prompt-injection directives, redact PII (GSTIN / PAN / Aadhaar / phone / email) — on the way
**in and out**. Deterministic, zero LLM.

### 2 · Understand — zero LLM
Normalize typos and form codes (`GSTR 01` / `GSTR-1` / `GSTR01` → canonical; `u/s 74` →
`section 74`), expand jargon (ITC → input tax credit), extract sections / rules / HSN / dates, and
**anchor concepts** — a user asking *"blocked credits"* without citing §17(5) still gets the
governing provision anchored, so retrieval can find it.

### 3 · Route — pick the engine
Chitchat, **computation** (§50 / §47 / Rule 42) and **rate/HSN** never touch the LLM → exact,
un-hallucinatable, millisecond answers. Everything else retrieves. **Named-provision guard:** a
query citing a §/Rule ignores rate/procedural keyword hijacks — it wants the law interpreted.

### 4 · Hybrid search
Dense (semantic) + sparse (lexical) searches over Qdrant, fused by **weighted RRF** (~60
candidates). **HyDE:** the LLM drafts a short hypothetical statutory answer and the search runs on
`query + passage` — vague questions get pulled toward real statutory language. Cached.
**Case-law citation leg:** on multi-hop queries (and whenever the user asks for judgments), the
case-citation graph fetches the cases citing the seed provisions — ranked by how many seeds each
case cites, so the focused judgment on §16(4) beats an omnibus order that name-drops forty
sections. Embedding similarity alone can't do this: headnotes paraphrase facts, not statute words.

### 5 · Cross-encoder rerank
Candidates re-scored by bge-reranker-v2-m3 reading query + chunk *together*. Layered on top:
**section boost** (a chunk that *is* §17 beats one that merely *cross-references* it),
**small-to-big** (swap the matched clause for its full parent section), **diversity cap**
(≤2 chunks per provision).

### 6 · CRAG self-check
Grade the evidence before trusting it: empty? top score too low? scores clustered? named §X
missing from results? key terms absent? **Weak → re-retrieve** with a new strategy (rewrite
abbreviations / relax doc-type filters / HyDE variant), re-grade — up to 2 corrective rounds.

### 7 · Confidence gate → generate, fall back, or abstain
Below threshold → **don't generate from bad evidence**. Run one **blended fallback**: a single
streamed generation over low-confidence corpus extracts (citable), one fetched official/web page
(attributed by URL), and model knowledge — trust-ordered **corpus › web › memory**, labelled by
route badge. Honest abstain only if even that fails (LLM down). Above threshold → grounded
generation with numbered citations, then **NLI verify → citation resolve → POL gate**.

### 🏷️ Answer regimes — the reader always knows the source

| Regime | When | Provenance |
| --- | --- | --- |
| **Grounded** (default) | retrieval passes the gate | statute-cited, numbered markers resolved to real provisions, NLI-verified |
| **Blended fallback** | corpus miss | corpus extracts + official/web source + general knowledge in one pass; route badge (`web` / `internet` / `general`) + disclaimer field |
| **Abstain** | even the fallback can't answer | honest *"insufficient authoritative source"* |

Answers follow a **practitioner style spec**: structured headings (Direct Answer → Purpose →
Procedure → Forms → Legal Basis), comparison tables for sibling provisions (73 vs 74 vs 74A),
worked examples, and a Legal Basis footer — never bare statute recitation. Style never licenses
invented specifics: a fact the evidence rules forbid is **omitted, not fabricated**.

---

## 🚀 Quick start

```bash
# 1 ─ infra (qdrant · postgres · neo4j · redis) — optional, falls back to in-memory
make up

# 2 ─ python env (.venv) + editable install   (ALWAYS use .venv/bin, never bare python)
make install

# 3 ─ init stores
make init

# 4 ─ fetch + refresh the corpus (statutes split per-Act, circulars sans Hindi)
python scripts/fetch_statutes.py          # → data/raw/statutes/
python scripts/fetch_gst_circulars.py     # → data/raw/GSTCouncil/cgst_circulars/

# 5 ─ ingest   (Qdrant server up → shares with API; embedded fallback → stop `make serve` first)
make ingest
python scripts/check_corpus_coverage.py   # confirm §7 / §74A / IGST sections present

# 5b ─ case-law citation graph (once, after the case corpus is ingested)
QDRANT_PATH_REF=<cases-qdrant-dir> python scripts/build_case_graph.py   # → case_graph.json

# 6 ─ run API + UI
make app                                   # web-build + serve

# 7 ─ smoke battery (RUN AFTER ANY PIPELINE CHANGE)
python scripts/smoke_queries.py            # 8 live queries — routes, citations, abstention
```

> **Gotchas:** always launch via `.venv/bin/uvicorn` / `.venv/bin/python` (system python lacks
> `python-dotenv` → keys don't load → stub answers). Embedded Qdrant is single-writer — never run
> ingest while the embedded-mode API holds the lock, and never use `--reload` on the index.

---

## 💬 Cross-device chat sync

Chats are shared server-side (`/chats` endpoints, `data/chats.json`): every logged-in device pulls
the same history on load, on window focus, **and on a light poll while the tab is visible** — a
question asked on one device appears on another within seconds, and its answer follows when it
completes. PUT merges by id — parallel devices can't clobber each other, and an in-flight local
stream is never overwritten (the freshest copy per chat wins). DELETE leaves a **tombstone**, so a
stale copy on another device can't resurrect a deleted chat — while **Undo deliberately does** (a
fresh `updatedAt` beats the tombstone).

---

## 🌳 Project layout

```
gst_rag/
├── api/            FastAPI app · SSE streaming · /chats sync · /health · /metrics
├── query/          understanding · router · normalize · condense · clarify · security · chitchat
├── retrieval/      core · hybrid · reranker · hyde · grader (CRAG) · colbert
├── chunking/       legal_splitter · semantic · contextual · tokenize · markers
├── ingestion/      crawler · parser · ocr · layout · pipeline · dedup · rate_tables
├── llm/            client (vLLM) · generate · prompts · verifier · confidence
├── graph/          graph_store · amendments (citation + amendment graph)
├── compute/        engine · route (deterministic §50 / §47 / Rule 42)
├── rates/          bitemporal rate/HSN table
├── verify/         pol (policy + freshness + coverage gate)
└── citations/      resolver (renumber · dedupe · section-level labels)
scripts/            fetch_statutes · fetch_gst_circulars · smoke_queries · check_corpus_coverage · eval
frontend/           React + Vite + Tailwind (SSE streaming UI)
configs/            pipeline.yaml (all tunables)
tests/              355+ unit tests · 150-item golden eval set
```

---

## 🔄 Updating the law — no retrain

Drop a new notification / circular into `data/raw/`, run `make ingest` — it's live on the next
query. Knowledge is in the stores, not the weights. Bitemporal *as-of-date* answers respect
effective dates, so *"the rate in 2019"* and *"the rate now"* return different, correct results.

---

## 📊 Measured

| Metric | Value |
| --- | --- |
| Retrieval hit@k | **0.94** (150-item golden set) |
| Provision recall@k | **0.79** |
| Main index | ~3,300 statute / circular / instruction chunks |
| Case index | **17,662 cases**, headnote+holding only (separate Qdrant) |
| Tests | **355+ unit tests** green · 8-query live smoke battery per pipeline change |
| Live battery | 50/50 answered, 0 errors — 27 provision · 10 multi-hop · 8 fallback |
| Sovereignty | LLM fully self-hosted — no external API, data stays on our infra |

---

## ⚠️ Disclaimer

Generated answers are **informational, not legal advice.** Always verify against the primary
source. Low-confidence queries fall back to a clearly-labelled blended answer or abstain — they
never fabricate citations.
