"""Automated pytest verification suite for SuryaGrid Bhubaneswar engineering & AI modules."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics_engine import compute_hosting_capacity, evaluate_prosumer_home
from config import CLUSTERS
from grid_engine import ieee1547_volt_var_q_kvar, solve_6bus_lindistflow
from schemes_and_ai import ask_suryagrid_ai, retrieve_rag_context


def test_ieee1547_volt_var_droop_direction():
    # Over-voltage must absorb reactive power (negative kVAR); deadband returns 0
    assert ieee1547_volt_var_q_kvar(1.00, 300.0) == 0.0
    assert ieee1547_volt_var_q_kvar(1.06, 300.0) < 0.0
    assert ieee1547_volt_var_q_kvar(0.94, 300.0) > 0.0


def test_6bus_lindistflow_voltage_and_losses():
    cfg = CLUSTERS["Chandrasekharpur & Sailashree Vihar"]
    pf_no_vv = solve_6bus_lindistflow(180.0, cfg["r_ohm"], cfg["x_ohm"], cfg["solar_kwp"], enable_volt_var=False)
    pf_vv = solve_6bus_lindistflow(180.0, cfg["r_ohm"], cfg["x_ohm"], cfg["solar_kwp"], enable_volt_var=True)
    # Reverse flow raises tail-end voltage above 1.00 p.u.; Volt-VAR reduces it
    assert pf_no_vv["tail_voltage_pu"] > 1.00
    assert pf_vv["tail_voltage_pu"] < pf_no_vv["tail_voltage_pu"]
    assert pf_no_vv["line_losses_kw"] >= 0.0
    assert pf_vv["line_losses_kw"] >= 0.0
    assert len(pf_vv["bus_voltages_pu"]) == 6


def test_hosting_capacity_and_prosumer_subsidy():
    cfg = CLUSTERS["Patia (IT + High-Rise Residential)"]
    times = pd.date_range("2026-11-30", periods=24, freq="h")
    dummy = pd.DataFrame({"timestamp": times, "load_mit_kw": np.full(24, 210.0)})
    hc = compute_hosting_capacity(cfg, dummy)
    assert hc["max_safe_kwp"] > 0
    res_3kw = evaluate_prosumer_home("Patia", cfg, hc, 3.0)
    res_12kw = evaluate_prosumer_home("Patia", cfg, hc, 12.0)
    assert res_3kw["central_subsidy_inr"] == 78000
    assert "Instant Approval" in res_3kw["oerc_approval"]
    assert "Feasibility Check" in res_12kw["oerc_approval"]


def test_tfidf_rag_retrieval_and_greeting():
    hits_kusum = retrieve_rag_context("farmer solar pump subsidy PM-KUSUM")
    assert len(hits_kusum) >= 1 and "KUSUM" in hits_kusum[0][0]
    hits_rdss = retrieve_rag_context("prepaid smart meters DISCOM RDSS")
    assert len(hits_rdss) >= 1 and "RDSS" in hits_rdss[0][0]
    ctx = {
        "cluster": "Patia", "solar_kwp": 420, "dt_kva": 500, "peak_rev": 45.0, "peak_v": 1.018,
        "peak_ramp": 3.5, "hc_homes": 12, "hc_limit": "Voltage Limit", "savings_48h": 18000,
        "curtailment_saved": 3500, "co2_kg": 1900, "sldc_demand": 5564.4, "tpcodl_demand": 1480.0,
    }
    greet = ask_suryagrid_ai("hii", ctx)
    assert "Hello" in greet or "SuryaGrid AI" in greet
