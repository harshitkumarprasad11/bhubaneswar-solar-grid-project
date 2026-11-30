"""Production FastAPI SCADA/DMS REST Microservice for SuryaGrid Bhubaneswar."""

from fastapi import FastAPI, HTTPException

from analytics_engine import compute_hosting_capacity, generate_tpcodl_dispatch_log
from config import CLUSTERS
from data_fetcher import fetch_daily_odisha_benchmarks, fetch_open_meteo_forecast, fetch_sldc_odisha_live, now_ist
from grid_engine import detect_physics_residual_anomalies, solve_6bus_lindistflow
from schemes_and_ai import SCHEMES_CATALOG, ask_suryagrid_ai

app = FastAPI(
    title="SuryaGrid Bhubaneswar Grid-Ops API",
    description="SCADA/DMS-ready REST API for Bhubaneswar rooftop solar forecasting, 6-Bus LinDistFlow voltage analysis, and DER dispatch.",
    version="2.0.0",
)


def _resolve_cluster(cluster_slug: str):
    slug = cluster_slug.lower().strip()
    for name, cfg in CLUSTERS.items():
        if slug in name.lower():
            return name, cfg
    raise HTTPException(status_code=404, detail=f"Cluster '{cluster_slug}' not found. Valid examples: patia, chandrasekharpur, saheed, khandagiri, jaydev")


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "service": "SuryaGrid Bhubaneswar API",
        "timestamp_ist": now_ist().isoformat(),
        "clusters_monitored": len(CLUSTERS),
    }


@app.get("/api/v1/clusters")
def list_clusters():
    return {"clusters": CLUSTERS, "odisha_benchmarks": fetch_daily_odisha_benchmarks()}


@app.get("/api/v1/voltage/{cluster_slug}")
def get_cluster_voltage_profile(cluster_slug: str, reverse_kw: float = 120.0, enable_volt_var: bool = True):
    name, cfg = _resolve_cluster(cluster_slug)
    pf = solve_6bus_lindistflow(
        p_rev_total_kw=reverse_kw,
        r_total_ohm=cfg["r_ohm"],
        x_total_ohm=cfg["x_ohm"],
        solar_cap_kwp=cfg["solar_kwp"],
        enable_volt_var=enable_volt_var,
    )
    return {
        "cluster": name,
        "dt_kva": cfg["dt_kva"],
        "reverse_injection_kw": reverse_kw,
        "volt_var_enabled": enable_volt_var,
        "bus_voltages_pu": pf["bus_voltages_pu"].tolist(),
        "tail_voltage_pu": pf["tail_voltage_pu"],
        "reactive_q_kvar": pf["total_q_kvar"],
        "line_losses_kw": pf["line_losses_kw"],
        "within_ieee_oerc_band": 0.95 <= pf["tail_voltage_pu"] <= 1.05,
    }


@app.get("/api/v1/schemes")
def get_govt_schemes(scope: str = "all"):
    s = scope.lower()
    items = [x for x in SCHEMES_CATALOG if s == "all" or s in x["scope"].lower()]
    return {"count": len(items), "schemes": items}


@app.get("/api/v1/ask")
def ask_ai_endpoint(q: str, cluster_slug: str = "patia"):
    name, cfg = _resolve_cluster(cluster_slug)
    sldc = fetch_sldc_odisha_live()
    ctx = {
        "cluster": name,
        "solar_kwp": cfg["solar_kwp"],
        "dt_kva": cfg["dt_kva"],
        "peak_rev": 85.0,
        "peak_v": 1.024,
        "peak_ramp": 4.2,
        "hc_homes": 14,
        "hc_limit": "Voltage Limit (1.05 p.u.)",
        "savings_48h": 18500.0,
        "curtailment_saved": 4200.0,
        "co2_kg": 2100.0,
        "sldc_demand": sldc["state_demand_mw"],
        "tpcodl_demand": sldc["tpcodl_demand_mw"],
    }
    return {"query": q, "cluster": name, "answer": ask_suryagrid_ai(q, ctx)}
