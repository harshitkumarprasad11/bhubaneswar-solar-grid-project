# SuryaGrid Bhubaneswar — Rooftop Solar Forecast & Grid Variability Platform

Production-structured Python + AI Smart-Grid platform for Bhubaneswar urban clusters (TPCODL / OERC).

## Architecture & Folder Structure
```text
bhubaneswar_solar_grid_project/
├── app.py                  # Multi-page glassmorphic Streamlit UI (5 core pages + 4 live weather animations + 1-min ramp smoother & BTM visibility)
├── api.py                  # FastAPI SCADA/DMS REST microservice (/api/v1/health, /voltage, /schemes, /ask)
├── config.py               # Bhubaneswar urban clusters & verified Odisha Govt benchmarks
├── data_fetcher.py         # Live SLDC Odisha telemetry, rolling 48h Open-Meteo & 90-day ERA5 archive
├── solar_model.py          # Hybrid pvlib + XGBoost, 3-Model Benchmark, Skill Score & Feature Importance
├── grid_engine.py          # 6-Bus LinDistFlow radial power flow, IEEE 1547 Volt-VAR, I²R losses & Anomaly Detector
├── analytics_engine.py     # Hosting Capacity Meter, P2P Sharing, ₹/CO₂ Impact, AI Auto-Optimizer & Home Checker
├── schemes_and_ai.py       # Daily-synced India & Odisha Govt Schemes + Free TF-IDF RAG AI Advisor
├── tests/
│   └── test_grid_engine.py # Automated pytest verification suite
├── .streamlit/config.toml
└── requirements.txt
```

## Run Locally
```powershell
cd bhubaneswar_solar_grid_project
python -m pip install -r requirements.txt

# 1. Launch Streamlit Dashboard
python -m streamlit run app.py

# 2. Launch FastAPI SCADA/DMS REST API (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn api:app --reload

# 3. Run Automated Engineering Unit Tests
pytest -v
```
