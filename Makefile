# Convenience targets (Windows users: run the python commands directly).
PY ?= .venv/Scripts/python.exe
DATASET ?= synthetic

.PHONY: pipeline test test-all lint api web snapshot fixtures
pipeline:            ## full pipeline on $(DATASET)
	$(PY) -m oncopatent run all --set project.dataset=$(DATASET)
windows:             ## rerun labels + model at 7 and 10 years
	$(PY) -m oncopatent run labels,devmodel --set labels.window_years=7
	$(PY) -m oncopatent run labels,devmodel --set labels.window_years=10
test:                ## fast offline tests
	$(PY) -m pytest -m "not network and not slow"
test-all:
	$(PY) -m pytest
lint:
	$(PY) -m ruff check src tests
api:
	$(PY) -m uvicorn oncopatent.api.app:app --port 8000
web:
	cd web && npm run dev
snapshot:
	$(PY) scripts/snapshot.py --set project.dataset=$(DATASET)
