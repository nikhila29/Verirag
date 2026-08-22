.PHONY: install backend frontend seed test

install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

backend:
	.venv/bin/uvicorn backend.main:app --reload --port 8000

frontend:
	.venv/bin/streamlit run frontend/app.py

seed:
	.venv/bin/python scripts_seed.py

test:
	.venv/bin/pytest -q
