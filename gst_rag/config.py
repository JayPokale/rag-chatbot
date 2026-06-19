"""Central config: merges .env + configs/*.yaml. Single source of truth."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    # Load the project-root .env explicitly so the key is found no matter the
    # process cwd (uvicorn workers, background launches, tests run from elsewhere).
    load_dotenv(ROOT / ".env")
except Exception:  # dotenv optional
    pass
CONFIG_DIR = ROOT / "configs"
# DATA_DIR holds run-local persistent writes (ingest manifest, definitions.json,
# rates seed, failures). Override with GST_DATA_DIR to ingest a SEPARATE corpus
# (e.g. case-law) without polluting the live statute data dir / definitions.
DATA_DIR = Path(os.getenv("GST_DATA_DIR") or (ROOT / "data"))


def _yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


class Settings:
    """Env-backed runtime settings + yaml knobs."""

    def __init__(self) -> None:
        # endpoints
        self.llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1")
        self.llm_api_key = os.getenv("LLM_API_KEY", "EMPTY")
        self.llm_model = os.getenv("LLM_MODEL", "meta-llama/Llama-3.3-70B-Instruct:free")
        self.llm_model_small = os.getenv("LLM_MODEL_SMALL", "meta-llama/Llama-3.1-8B-Instruct:free")
        self.embed_model = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
        self.rerank_model = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        # In-project persistent store: when set, Qdrant runs in embedded file mode
        # (no Docker) and vectors persist on disk across restarts until next ingest.
        self.qdrant_path = os.getenv("QDRANT_PATH", "")
        self.qdrant_collection = os.getenv("QDRANT_COLLECTION", "gst_chunks")
        # Optional SECONDARY / reference index (e.g. case-law) queried alongside the
        # primary at a lower weight. Unset = single-index behaviour (no change).
        self.qdrant_path_ref = os.getenv("QDRANT_PATH_REF", "")
        self.qdrant_collection_ref = os.getenv("QDRANT_COLLECTION_REF", self.qdrant_collection)
        self.pg_dsn = os.getenv("PG_DSN", "postgresql://gst:gst@localhost:5432/gst")
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD", "gstgraph")
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")

        # behavior flags
        self.debate_enabled = os.getenv("DEBATE_ENABLED", "true").lower() == "true"
        self.cache_enabled = os.getenv("CACHE_ENABLED", "true").lower() == "true"

        # yaml knobs
        self.pipeline = _yaml("pipeline.yaml")
        self.models = _yaml("models.yaml")

        self.confidence_threshold = float(
            os.getenv("CONFIDENCE_THRESHOLD")
            or self.pipeline.get("confidence", {}).get("threshold", 0.45)
        )

    def p(self, *keys: str, default: Any = None) -> Any:
        """Nested pipeline.yaml getter: settings.p('retrieval','rerank_top_n')."""
        node: Any = self.pipeline
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


@lru_cache
def get_settings() -> Settings:
    return Settings()
