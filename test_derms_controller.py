"""Automated pytest suite for the 4-tier Preventive DERMS/ADMS Controller and FastAPI endpoints."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api import DERMSEvaluateRequest, DERMSExecuteRequest, derms_audit_log, derms_evaluate, derms_execute
from derms_controller import (
    DERMSAuditLog,
    VirtualGridDeviceBus,
    evaluate_preventive_control,
    execute_derms_command,
)


def test_tier0_normal_band_no_control_command():
    res = evaluate_preventive_control("Patia", voltage_pu=1.01, ramp_kw_per_min=2.0, solar_kwp=420.0)
    assert res["tier"] == 0
    assert res["execution_mode"] == "MONITOR_ONLY"
    assert res["commands"]["bess_cmd_kw"] == 0.0
    assert res["commands"]["curtailment_pct"] == 0.0
    assert res["commands"]["oltc_tap_delta"] == 0
    assert res["software_trip_permitted"] is False


def test_tier1_soft_auto_control_over_and_under_voltage():
    over = evaluate_preventive_control("Patia", voltage_pu=1.042, ramp_kw_per_min=3.0, solar_kwp=420.0, bess_soc_pct=50.0)
    assert over["tier"] == 1
    assert over["execution_mode"] == "AUTO_EXECUTED"
    assert over["requires_operator_approval"] is False
    assert over["commands"]["volt_var_q_kvar"] < 0.0
    assert over["commands"]["bess_cmd_kw"] > 0.0  # Charging to absorb surplus
    assert over["commands"]["curtailment_pct"] == 0.0
    assert over["projected_voltage_pu"] < over["voltage_pu"]

    under = evaluate_preventive_control("Patia", voltage_pu=0.945, ramp_kw_per_min=-5.0, solar_kwp=420.0, bess_soc_pct=60.0)
    assert under["tier"] == 1
    assert under["commands"]["volt_var_q_kvar"] > 0.0
    assert under["commands"]["bess_cmd_kw"] < 0.0  # Discharging to support voltage
    assert under["projected_voltage_pu"] > under["voltage_pu"]


def test_tier2_active_preventive_dispatch_oltc_and_curtailment():
    res = evaluate_preventive_control("Patia", voltage_pu=1.062, solar_kwp=420.0, bess_soc_pct=55.0, oltc_tap=0)
    assert res["tier"] == 2
    assert res["requires_operator_approval"] is True
    assert res["commands"]["oltc_tap_delta"] == -1
    assert 10.0 <= res["commands"]["curtailment_pct"] <= 25.0
    assert res["projected_voltage_pu"] < res["voltage_pu"]
    assert res["protocols"]["mqtt"]["payload"]["trip_breaker"] is False


def test_tier3_critical_hitl_and_hardware_relay_boundary():
    res = evaluate_preventive_control("Patia", voltage_pu=1.11, solar_kwp=420.0, bess_soc_pct=55.0, oltc_tap=0)
    assert res["tier"] == 3
    assert res["execution_mode"] == "HITL_APPROVAL_REQUIRED"
    assert res["requires_operator_approval"] is True
    assert res["software_trip_permitted"] is False
    assert res["hardware_relay_status"] == "ANSI_59_HARDWARE_OVERVOLTAGE_TRIP_ZONE"
    assert res["commands"]["curtailment_pct"] == 25.0
    assert res["commands"]["oltc_tap_delta"] == -2


def test_watchdog_failsafe_timeout_reverts_to_local_droop():
    res = evaluate_preventive_control("Patia", voltage_pu=1.065, solar_kwp=420.0, heartbeat_age_sec=75.0)
    assert res["tier"] == -1
    assert res["watchdog_ok"] is False
    assert res["execution_mode"] == "FAILSAFE_AUTONOMOUS"
    assert res["commands"]["bess_mode"] == "AUTONOMOUS_LOCAL_DROOP"
    assert res["commands"]["curtailment_pct"] == 0.0
    assert res["protocols"]["modbus_tcp"]["holding_registers"]["40302_FailsafeMode"] == 1


def test_virtual_device_bus_and_hash_chained_audit_log():
    bus = VirtualGridDeviceBus()
    log = DERMSAuditLog()

    ev1 = evaluate_preventive_control("Patia", voltage_pu=1.042, solar_kwp=420.0)
    r1 = execute_derms_command(ev1, bus, log, operator_id="AUTO", decision="APPROVE", protocol="VIRTUAL_SIM")
    assert r1["status"] == "AUTO_EXECUTED"
    assert r1["ack"]["device_ack"] is True

    ev2 = evaluate_preventive_control("Patia", voltage_pu=1.082, solar_kwp=420.0)
    r2 = execute_derms_command(ev2, bus, log, operator_id="TPCODL-ENG-07", decision="REJECT", protocol="MODBUS_TCP")
    assert r2["status"] == "REJECTED"
    assert r2["ack"]["device_ack"] is False

    assert log.verify_chain_integrity() is True
    entries = log.get_entries()
    assert len(entries) == 2
    assert entries[0]["approval_status"] == "REJECTED"
    assert entries[1]["approval_status"] == "AUTO_EXECUTED"


def test_fastapi_derms_endpoints_direct():
    ev = derms_evaluate(DERMSEvaluateRequest(cluster_slug="patia", voltage_pu=1.06, ramp_kw_per_min=6.0))
    assert ev["tier"] == 2
    ex = derms_execute(
        DERMSExecuteRequest(
            cluster_slug="patia",
            voltage_pu=1.06,
            operator_id="TPCODL-SHIFT-A",
            decision="APPROVE",
            protocol="MQTT",
        )
    )
    assert ex["execution"]["status"] == "APPROVED"
    assert ex["audit_chain_valid"] is True
    audit = derms_audit_log(limit=10)
    assert audit["chain_valid"] is True
    assert audit["count"] >= 1
