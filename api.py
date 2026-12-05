"""Production FastAPI SCADA/DMS & Preventive DERMS REST Microservice for SuryaGrid Bhubaneswar."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analytics_engine import compute_hosting_capacity, generate_tpcodl_dispatch_log
from config import CLUSTERS
from data_fetcher import fetch_daily_odisha_benchmarks, fetch_open_meteo_forecast, fetch_sldc_odisha_live, now_ist
from derms_controller import (
    DERMSAuditLog,
    VirtualGridDeviceBus,
    evaluate_preventive_control,
    execute_derms_command,
)
from grid_engine import detect_physics_residual_anomalies, solve_6bus_lindistflow
from schemes_and_ai import SCHEMES_CATALOG, ask_suryagrid_ai

app = FastAPI(
    title="SuryaGrid Bhubaneswar Grid-Ops & DERMS API",
    description=(
        "SCADA/DMS-ready REST API for Bhubaneswar rooftop solar forecasting, 6-Bus LinDistFlow "
        "voltage analysis, and 4-tier Preventive DERMS supervisory dispatch (Modbus TCP / MQTT)."
    ),
    version="2.1.0",
)

# Stateful in-memory virtual field device bus & hash-chained command audit log
DERMS_DEVICE_BUS = VirtualGridDeviceBus()
DERMS_AUDIT_LOG = DERMSAuditLog()


class DERMSEvaluateRequest(BaseModel):
    cluster_slug: str = Field(default="patia", description="Cluster name or slug (e.g. patia, chandrasekharpur)")
    voltage_pu: float = Field(..., ge=0.80, le=1.20, description="Measured or predicted tail-end bus voltage (p.u.)")
    ramp_kw_per_min: float = Field(default=0.0, description="1-min solar generation ramp rate (kW/min)")
    bess_soc_pct: float = Field(default=55.0, ge=0.0, le=100.0, description="Feeder BESS State of Charge (%)")
    oltc_tap: int = Field(default=0, ge=-4, le=4, description="Current OLTC tap position (-4 to +4)")
    heartbeat_age_sec: float = Field(default=2.0, ge=0.0, description="Seconds since last SCADA/DERMS watchdog heartbeat")


class DERMSExecuteRequest(DERMSEvaluateRequest):
    operator_id: str = Field(default="TPCODL-OPS-01", description="Substation operator ID for HITL audit trail")
    decision: str = Field(default="APPROVE", description="APPROVE or REJECT")
    protocol: str = Field(default="VIRTUAL_SIM", description="VIRTUAL_SIM, MODBUS_TCP, or MQTT")


def _resolve_cluster(cluster_slug: str):
    slug = cluster_slug.lower().strip()
    for name, cfg in CLUSTERS.items():
        if slug in name.lower():
            return name, cfg
    raise HTTPException(
        status_code=404,
        detail=f"Cluster '{cluster_slug}' not found. Valid examples: patia, chandrasekharpur, saheed, khandagiri, jaydev",
    )


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "service": "SuryaGrid Bhubaneswar API",
        "timestamp_ist": now_ist().isoformat(),
        "clusters_monitored": len(CLUSTERS),
        "derms_audit_chain_valid": DERMS_AUDIT_LOG.verify_chain_integrity(),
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


@app.post("/api/v1/derms/evaluate")
def derms_evaluate(req: DERMSEvaluateRequest):
    """Evaluate 4-tier Preventive DERMS actions, Watchdog status, and Modbus/MQTT payloads."""
    name, cfg = _resolve_cluster(req.cluster_slug)
    return evaluate_preventive_control(
        cluster_name=name,
        voltage_pu=req.voltage_pu,
        ramp_kw_per_min=req.ramp_kw_per_min,
        solar_kwp=cfg["solar_kwp"],
        bess_soc_pct=req.bess_soc_pct,
        oltc_tap=req.oltc_tap,
        heartbeat_age_sec=req.heartbeat_age_sec,
    )


@app.post("/api/v1/derms/execute")
def derms_execute(req: DERMSExecuteRequest):
    """Execute or reject preventive DERMS dispatch and append to hash-chained Audit Log."""
    name, cfg = _resolve_cluster(req.cluster_slug)
    eval_res = evaluate_preventive_control(
        cluster_name=name,
        voltage_pu=req.voltage_pu,
        ramp_kw_per_min=req.ramp_kw_per_min,
        solar_kwp=cfg["solar_kwp"],
        bess_soc_pct=req.bess_soc_pct,
        oltc_tap=req.oltc_tap,
        heartbeat_age_sec=req.heartbeat_age_sec,
    )
    exec_res = execute_derms_command(
        eval_result=eval_res,
        device_bus=DERMS_DEVICE_BUS,
        audit_log=DERMS_AUDIT_LOG,
        operator_id=req.operator_id,
        decision=req.decision,
        protocol=req.protocol.upper(),
    )
    return {
        "evaluation": eval_res,
        "execution": exec_res,
        "audit_chain_valid": DERMS_AUDIT_LOG.verify_chain_integrity(),
    }


@app.get("/api/v1/derms/audit-log")
def derms_audit_log(limit: int = 50):
    """Return immutable SHA-256 hash-chained DERMS command audit log."""
    return {
        "chain_valid": DERMS_AUDIT_LOG.verify_chain_integrity(),
        "count": len(DERMS_AUDIT_LOG.get_entries(limit=limit)),
        "entries": DERMS_AUDIT_LOG.get_entries(limit=limit),
    }


@app.get("/api/v1/derms/status")
def derms_device_status():
    """Return current live state of virtual Inverter, BESS, OLTC, and Watchdog."""
    return DERMS_DEVICE_BUS.snapshot()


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
