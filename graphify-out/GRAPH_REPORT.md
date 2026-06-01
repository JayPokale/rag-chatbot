# Graph Report - .  (2026-05-31)

## Corpus Check
- Corpus is ~10,100 words - fits in a single context window. You may not need a graph.

## Summary
- 318 nodes · 480 edges · 27 communities detected
- Extraction: 85% EXTRACTED · 15% INFERRED · 0% AMBIGUOUS · INFERRED: 74 edges (avg confidence: 0.54)
- Token cost: 0 input · 36,311 output

## Community Hubs (Navigation)
- [[_COMMUNITY_LLM Client & Debate Gate|LLM Client & Debate Gate]]
- [[_COMMUNITY_GST Legal Concepts (ITCBlocked Credits)|GST Legal Concepts (ITC/Blocked Credits)]]
- [[_COMMUNITY_Vector Store (Qdrant Hybrid)|Vector Store (Qdrant Hybrid)]]
- [[_COMMUNITY_API & Response Models|API & Response Models]]
- [[_COMMUNITY_RateHSN SQL Engine|Rate/HSN SQL Engine]]
- [[_COMMUNITY_Ingestion Crawler & Parsing|Ingestion Crawler & Parsing]]
- [[_COMMUNITY_Legal Chunking & Supersession|Legal Chunking & Supersession]]
- [[_COMMUNITY_Config & Hybrid Retrieval|Config & Hybrid Retrieval]]
- [[_COMMUNITY_Schema & Metadata Extraction|Schema & Metadata Extraction]]
- [[_COMMUNITY_Model Selection & Rationale|Model Selection & Rationale]]
- [[_COMMUNITY_Embedding (bge-m3)|Embedding (bge-m3)]]
- [[_COMMUNITY_Query Understanding & Routing|Query Understanding & Routing]]
- [[_COMMUNITY_Cross-Reference Graph|Cross-Reference Graph]]
- [[_COMMUNITY_Router Tests|Router Tests]]
- [[_COMMUNITY_Store Initialization|Store Initialization]]
- [[_COMMUNITY_Schema Tests|Schema Tests]]
- [[_COMMUNITY_Chunker Tests|Chunker Tests]]
- [[_COMMUNITY_Demo Query Script|Demo Query Script]]
- [[_COMMUNITY_Evaluation Harness|Evaluation Harness]]
- [[_COMMUNITY_Non-Commercial License Models|Non-Commercial License Models]]
- [[_COMMUNITY_Package Root|Package Root]]
- [[_COMMUNITY_Semantic Cache (Redis)|Semantic Cache (Redis)]]
- [[_COMMUNITY_Community 22|Community 22]]
- [[_COMMUNITY_Community 23|Community 23]]
- [[_COMMUNITY_Community 24|Community 24]]
- [[_COMMUNITY_Community 25|Community 25]]
- [[_COMMUNITY_Community 26|Community 26]]

## God Nodes (most connected - your core abstractions)
1. `Chunk` - 17 edges
2. `RetrievalHit` - 16 edges
3. `DocMeta` - 13 edges
4. `Answer` - 12 edges
5. `_MemoryStore` - 11 edges
6. `VectorStore` - 11 edges
7. `LegalSplitter` - 9 edges
8. `RatesDB` - 8 edges
9. `Embedder` - 8 edges
10. `SemanticCache` - 8 edges

## Surprising Connections (you probably didn't know these)
- `End-to-end smoke test on in-memory backends (no infra, no live LLM).` --uses--> `RateRow`  [INFERRED]
  tests/test_pipeline_smoke.py → gst_rag/schema.py
- `Ingest all docs from data/raw (or a given path). Loads rate seed too.` --uses--> `RateRow`  [INFERRED]
  scripts/ingest.py → gst_rag/schema.py
- `GST RAG Chatbot System` --references--> `fastapi`  [INFERRED]
  README.md → requirements.txt
- `Motor Vehicles (≤13 persons)` --conceptually_related_to--> `Provision Route (Hybrid RAG)`  [INFERRED]
  data/raw/cgst_sec17_blocked_credits.txt → README.md
- `Chunk + embed + upsert one already-parsed doc. Returns chunk count.` --uses--> `DocMeta`  [INFERRED]
  gst_rag/ingestion/pipeline.py → gst_rag/schema.py

## Hyperedges (group relationships)
- **End-to-End Query Pipeline** — readme_understanding, readme_router, readme_confidence_gate, readme_verifier, readme_feedback_loop [EXTRACTED 0.90]
- **Three-Route Query Dispatch** — readme_route_provision, readme_route_rate, readme_route_multihop, readme_router [EXTRACTED 0.90]
- **ITC Eligibility and Blocked Credit Cross-Reference** — cgst_section16, cgst_section17_5, cgst_input_tax_credit, cgst_motor_vehicles, cgst_rule_42 [EXTRACTED 0.85]

## Communities

### Community 0 - "LLM Client & Debate Gate"
Cohesion: 0.07
Nodes (21): get_llm(), LLMClient, OpenAI-compatible LLM client.  Default target = Groq (free tier, serves OPEN-WEI, Confidence gate. Tax law: a wrong answer is worse than no answer., Blend top score + score spread + coverage into a 0..1 confidence., score_confidence(), needs_debate(), Debate escalation tier (defend / oppose / judge).  NOT default. Triggered only f (+13 more)

### Community 1 - "GST Legal Concepts (ITC/Blocked Credits)"
Cohesion: 0.07
Nodes (33): Blocked Credits, Electronic Credit Ledger, Input Tax Credit (ITC), Motor Vehicles (≤13 persons), Rule 36 CGST Rules, Rule 42 CGST Rules, Rule 43 CGST Rules, CGST Section 16 ITC Eligibility (+25 more)

### Community 2 - "Vector Store (Qdrant Hybrid)"
Cohesion: 0.13
Nodes (12): active_filter(), _cosine(), get_store(), _MemoryStore, Qdrant hybrid store (dense + sparse) with metadata + bitemporal filtering.  Grac, Standard bitemporal filter: only law in force (optionally as of a date)., Fallback store. Keeps full fidelity of the interface, not the speed., # NOTE: real qdrant collection setup (named vectors dense+sparse) lives in (+4 more)

### Community 3 - "API & Response Models"
Cohesion: 0.13
Nodes (14): BaseModel, feedback(), FeedbackIn, QueryIn, FastAPI service. POST /query -> grounded answer + citations + confidence., Feedback loop hook: logged for hard-negative mining + embed fine-tune., Answer, Citation (+6 more)

### Community 4 - "Rate/HSN SQL Engine"
Cohesion: 0.11
Nodes (11): get_rates_db(), RatesDB, Bitemporal rate/HSN store. Exact numbers belong in SQL, not fuzzy vectors.  Post, load_rates(), main(), Ingest all docs from data/raw (or a given path). Loads rate seed too., RateRow, Structured rate/HSN fact — feeds Postgres, queried via text-to-SQL. (+3 more)

### Community 5 - "Ingestion Crawler & Parsing"
Cohesion: 0.11
Nodes (18): fetch(), Source crawler stub. Production: scheduled Scrapy/Playwright pollers per source, Yield ingestable files from data/raw (drop-folder ingestion)., Download one source doc. Stubbed-safe: returns None on failure., walk_local(), audit(), get_logger(), Lightweight structured logging + per-query audit trail (legal accountability). (+10 more)

### Community 6 - "Legal Chunking & Supersession"
Cohesion: 0.14
Nodes (13): find_superseded(), Detect amendments/supersession when a new notification arrives.  If a new doc su, Return existing docs the `new` doc supersedes., _est_tokens(), _find_cross_refs(), LegalSplitter, Legal hierarchy-aware splitter.  Generic fixed-size chunking destroys statute me, Split into (header, body) legal units. Falls back to paragraph split. (+5 more)

### Community 7 - "Config & Hybrid Retrieval"
Cohesion: 0.12
Nodes (13): get_settings(), Central config: merges .env + configs/*.yaml. Single source of truth., Env-backed runtime settings + yaml knobs., Nested pipeline.yaml getter: settings.p('retrieval','rerank_top_n')., Settings, _yaml(), hybrid_retrieve(), Hybrid retrieval: dense (semantic) + sparse (exact section/notification IDs) fus (+5 more)

### Community 8 - "Schema & Metadata Extraction"
Cohesion: 0.16
Nodes (11): Enum, _classify(), extract_meta(), _parse_date(), Extract DocMeta from parsed text. Regex-first (cheap, deterministic); LLM fallba, Map [n] markers in the answer to retrieved-chunk metadata. Every answer must exp, Route, DocType (+3 more)

### Community 9 - "Model Selection & Rationale"
Cohesion: 0.12
Nodes (18): BAAI/bge-m3 Embedding, intfloat/e5-large-v2, Groq Inference Host, Llama-3.3-70B-Instruct, LLM Client (gst_rag/llm/client.py), nomic-embed-text-v1.5, Rationale: Open Models Only / Groq is Host, Qwen2.5-72B-Instruct (+10 more)

### Community 10 - "Embedding (bge-m3)"
Cohesion: 0.24
Nodes (4): Embedder, get_embedder(), bge-m3 embedder: dense + sparse in one model (free hybrid).  Graceful degradatio, Lexical sparse weights (term-id -> weight) for hybrid search.

### Community 11 - "Query Understanding & Routing"
Cohesion: 0.27
Nodes (7): Decompose multi-hop legal questions into retrievable sub-queries.  Uses the smal, Route classifier: provision | rate | multi_hop | procedural.  Cheap rule-based f, _expand(), _parse_as_of(), QueryAnalysis, Query understanding: normalize, expand GST abbreviations, extract entities., understand()

### Community 12 - "Cross-Reference Graph"
Cohesion: 0.21
Nodes (6): get_graph(), GraphStore, _normalize_ref(), Cross-reference graph. GST = a web of links (amends, supersedes, refers_to, clar, Register node + edges from cross_refs., Return chunk_ids reachable within `hops` of any seed node.

### Community 13 - "Router Tests"
Cohesion: 0.4
Nodes (0): 

### Community 14 - "Store Initialization"
Cohesion: 0.5
Nodes (1): Initialize Qdrant collection (named dense+sparse vectors) and Postgres rates. Sa

### Community 15 - "Schema Tests"
Cohesion: 0.67
Nodes (0): 

### Community 16 - "Chunker Tests"
Cohesion: 0.67
Nodes (0): 

### Community 17 - "Demo Query Script"
Cohesion: 0.67
Nodes (1): One-shot query against the pipeline. Usage: python scripts/demo_query.py "..."

### Community 18 - "Evaluation Harness"
Cohesion: 0.67
Nodes (1): Eval harness. Runs golden_set through the pipeline, checks route + citation + ke

### Community 19 - "Non-Commercial License Models"
Cohesion: 0.67
Nodes (3): jina-embeddings-v3, jina-reranker-v2, Rationale: Avoid Non-Commercial Licenses for Prod

### Community 20 - "Package Root"
Cohesion: 1.0
Nodes (1): GST RAG — open-source bitemporal multi-route retrieval system.

### Community 21 - "Semantic Cache (Redis)"
Cohesion: 1.0
Nodes (2): Semantic Cache, redis

### Community 22 - "Community 22"
Cohesion: 1.0
Nodes (0): 

### Community 23 - "Community 23"
Cohesion: 1.0
Nodes (1): Gemma 2 9B-it

### Community 24 - "Community 24"
Cohesion: 1.0
Nodes (1): Gemma 2 27B-it

### Community 25 - "Community 25"
Cohesion: 1.0
Nodes (1): Mistral-Small-3 (24B)

### Community 26 - "Community 26"
Cohesion: 1.0
Nodes (1): sentence-transformers

## Knowledge Gaps
- **66 isolated node(s):** `Initialize Qdrant collection (named dense+sparse vectors) and Postgres rates. Sa`, `One-shot query against the pipeline. Usage: python scripts/demo_query.py "..."`, `Eval harness. Runs golden_set through the pipeline, checks route + citation + ke`, `Core data models. Bitemporal metadata is the backbone of GST correctness.`, `Per-document metadata. Bitemporal: issue/effective + valid_from/valid_to.` (+61 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Package Root`** (2 nodes): `__init__.py`, `GST RAG — open-source bitemporal multi-route retrieval system.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Semantic Cache (Redis)`** (2 nodes): `Semantic Cache`, `redis`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 22`** (1 nodes): `__init__.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 23`** (1 nodes): `Gemma 2 9B-it`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 24`** (1 nodes): `Gemma 2 27B-it`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 25`** (1 nodes): `Mistral-Small-3 (24B)`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 26`** (1 nodes): `sentence-transformers`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Chunk` connect `Vector Store (Qdrant Hybrid)` to `Schema & Metadata Extraction`, `API & Response Models`, `Cross-Reference Graph`, `Legal Chunking & Supersession`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Why does `RateRow` connect `Rate/HSN SQL Engine` to `Schema & Metadata Extraction`, `API & Response Models`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **Why does `RetrievalHit` connect `Vector Store (Qdrant Hybrid)` to `Schema & Metadata Extraction`, `LLM Client & Debate Gate`, `API & Response Models`, `Config & Hybrid Retrieval`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `Chunk` (e.g. with `GraphStore` and `Cross-reference graph. GST = a web of links (amends, supersedes, refers_to, clar`) actually correct?**
  _`Chunk` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Are the 14 inferred relationships involving `RetrievalHit` (e.g. with `Map [n] markers in the answer to retrieved-chunk metadata. Every answer must exp` and `Small-to-big: search precise small chunks, feed the LLM the parent provision.  P`) actually correct?**
  _`RetrievalHit` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Are the 9 inferred relationships involving `DocMeta` (e.g. with `Ingestion orchestration: parse -> metadata -> chunk -> embed -> upsert (vector +` and `Chunk + embed + upsert one already-parsed doc. Returns chunk count.`) actually correct?**
  _`DocMeta` has 9 INFERRED edges - model-reasoned connections that need verification._
- **Are the 10 inferred relationships involving `Answer` (e.g. with `Ingestion orchestration: parse -> metadata -> chunk -> embed -> upsert (vector +` and `Return (hits, route_name). Imports are local to keep startup light.`) actually correct?**
  _`Answer` has 10 INFERRED edges - model-reasoned connections that need verification._