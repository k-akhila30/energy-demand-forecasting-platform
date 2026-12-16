.PHONY: install data pipeline test api dashboard
install:
	pip install -e ".[dev]"
data:
	python scripts/download_data.py
pipeline:
	python -m energy_forecasting.pipeline
test:
	pytest -q
api:
	uvicorn energy_forecasting.api:app --reload --port 8000
dashboard:
	streamlit run app/streamlit_app.py
