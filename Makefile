.PHONY: install install-ml up down init ingest serve test demo web-install web-dev web-build app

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
	$(VENV)/uvicorn gst_rag.api.main:app --reload --port 8000

test:
	$(VENV)/pytest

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
