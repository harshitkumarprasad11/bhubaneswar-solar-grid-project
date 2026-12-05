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
├── derms_controller.py     # 4-Tier Preventive DERMS/ADMS Layer, 60s Watchdog Failsafe, Modbus/MQTT Payloads & SHA-256 Audit Log
├── hardware/
│   └── esp32_derms_node.ino # ESP32 MQTT Hardware-in-the-Loop (HIL) demo sketch (BESS, Curtailment, OLTC relays + Watchdog)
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

## Preventive Grid Control (DERMS / ADMS Layer)
- **Strict Protection Boundary:** Primary 33/11 kV transformer/feeder breaker tripping remains strictly on dedicated substation hardware **ANSI 59/27 numerical protection relays** (20–50 ms). Software never issues primary breaker TRIP commands.
- **4-Tier Preventive Control (`derms_controller.py`):**
  1. **Tier 0 — Normal (`0.96–1.03 p.u.`):** Telemetry logging only.
  2. **Tier 1 — Soft Auto-Control (`1.03–1.05 p.u.` or `<0.96 p.u.`):** Automated IEEE 1547 Volt-VAR + BESS charge/discharge.
  3. **Tier 2 — Active Preventive Dispatch (`1.05–1.07 p.u.`):** OLTC `-1 tap` recommendation + 10–25% rooftop inverter curtailment.
  4. **Tier 3 — Critical Pre-Trip + HITL (`>1.07 p.u.` or `<0.92 p.u.`):** Operator Human-in-the-Loop Approve/Reject + explicit ANSI 59/27 hardware relay handoff at `1.10 p.u.`.
- **60s Watchdog Failsafe:** Stale heartbeats (`>60s`) automatically revert inverters & BESS to local autonomous IEEE 1547 droop.
- **FastAPI DERMS Endpoints (`api.py`):** `POST /api/v1/derms/evaluate`, `POST /api/v1/derms/execute`, `GET /api/v1/derms/audit-log`, `GET /api/v1/derms/status`.
- **Deployment Note:** Streamlit Community Cloud uses the built-in `VirtualGridDeviceBus` simulator. In production, `derms_controller.py` + `api.py` run on an on-premise substation edge IPC; for hackathon hardware demos, flash `hardware/esp32_derms_node.ino` to an ESP32 over MQTT.
