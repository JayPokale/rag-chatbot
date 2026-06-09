.PHONY: install install-ml up down init ingest serve test eval eval-baseline demo web-install web-dev web-build app

VENV=.venv/bin

install:
	python3 -m venv .venv
	$(VENV)/pip install -U pip
	$(VENV)/pip install -r requirements.txt
	$(VENV)/pip install -e .

install-ml:
	$(VENV)/pip install -r requirements-ml.txt

up:
	docker compose -f docker/docker-compose.yml up -d

down:
	docker compose -f docker/docker-compose.yml down

init:
	$(VENV)/python scripts/init_db.py

ingest:
	$(VENV)/python scripts/ingest.py

serve:
	# NO --reload: embedded Qdrant is single-writer; uvicorn's reloader restart-storms
	# corrupt segments (lost §17(5), 3239<->3302 flip-flop). Use serve-dev only when
	# NOT touching the index.
	$(VENV)/uvicorn gst_rag.api.main:app --port 8000

serve-dev:
	$(VENV)/uvicorn gst_rag.api.main:app --reload --port 8000

test:
	$(VENV)/pytest

# Offline eval harness. STOP the uvicorn server first (embedded Qdrant is
# single-writer). Exits non-zero on any metric regression vs tests/eval/baseline.json.
eval:
	$(VENV)/python scripts/eval.py

eval-baseline:
	$(VENV)/python scripts/eval.py --update-baseline

demo:
	$(VENV)/python scripts/demo_query.py "What is the GST treatment of input tax credit for motor vehicles?"

# --- frontend (React + Vite + Tailwind + shadcn/ui + magicui) ---
web-install:
	cd frontend && npm install

web-dev:
	cd frontend && npm run dev          # http://localhost:5173 (proxies API to :8000)

web-build:
	cd frontend && npm run build        # outputs frontend/dist/, served by `make serve`

# build UI then serve API + UI from one process at http://localhost:8000
app: web-build serve
