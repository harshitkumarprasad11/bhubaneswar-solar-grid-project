"""Preventive Grid Control (DERMS / ADMS Supervisory Layer) for SuryaGrid Bhubaneswar.

Engineering Boundary:
- Primary 33/11 kV transformer/feeder fault protection (ANSI 59/27, 50/51, 87) remains
  strictly on dedicated substation hardware numerical protection relays (20–50 ms).
- This module implements the predictive supervisory DERMS/ADMS control layer above
  protection relays: soft Volt-VAR + BESS dispatch, OLTC tap recommendations, temporary
  rooftop inverter curtailment, Human-in-the-Loop (HITL) escalation, 60s Watchdog failsafe,
  Modbus TCP / MQTT protocol payload builders, and a SHA-256 hash-chained Command Audit Log.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

try:
    from grid_engine import ieee1547_volt_var_q_kvar
except ImportError:
    def ieee1547_volt_var_q_kvar(v_pu: float, s_rated_kva: float) -> float:
        """Standalone IEEE 1547-2018 Category B Volt-VAR droop fallback for lightweight edge IPCs."""
        q_max = 0.44 * s_rated_kva
        if v_pu <= 0.92:
            return q_max
        if v_pu < 0.98:
            return q_max * ((0.98 - v_pu) / (0.98 - 0.92))
        if v_pu <= 1.02:
            return 0.0
        if v_pu < 1.08:
            return -q_max * ((v_pu - 1.02) / (1.08 - 1.02))
        return -q_max

IST = timezone(timedelta(hours=5, minutes=30))

# Control thresholds (per-unit voltage & ramp rate)
WATCHDOG_TIMEOUT_SEC = 60.0
NORMAL_V_LOW = 0.96
NORMAL_V_HIGH = 1.03
TIER1_V_HIGH = 1.05
TIER2_V_HIGH = 1.07
TIER3_V_LOW = 0.92
HW_RELAY_OVER_V = 1.10
HW_RELAY_UNDER_V = 0.88
RAMP_TRIGGER_KW_PER_MIN = 8.0

# Each OLTC tap step shifts secondary voltage by 1.25% (0.0125 p.u.)
OLTC_STEP_PU = 0.0125
OLTC_MIN_TAP = -4
OLTC_MAX_TAP = 4


def _now_ist_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def evaluate_preventive_control(
    cluster_name: str,
    voltage_pu: float,
    ramp_kw_per_min: float = 0.0,
    solar_kwp: float = 400.0,
    bess_soc_pct: float = 55.0,
    oltc_tap: int = 0,
    heartbeat_age_sec: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate 4-tier preventive DERMS control actions with 60s Watchdog failsafe.

    Never issues a primary transformer breaker TRIP command.
    """
    v = round(float(voltage_pu), 4)
    ramp = round(float(ramp_kw_per_min), 2)
    soc = max(0.0, min(100.0, float(bess_soc_pct)))
    tap = max(OLTC_MIN_TAP, min(OLTC_MAX_TAP, int(oltc_tap)))
    hb_age = max(0.0, float(heartbeat_age_sec))

    # 1. Watchdog / Failsafe Heartbeat Check (> 60s -> autonomous local safe fallback)
    if hb_age > WATCHDOG_TIMEOUT_SEC:
        return {
            "cluster": cluster_name,
            "timestamp_ist": _now_ist_iso(),
            "tier": -1,
            "tier_label": "FAILSAFE — WATCHDOG TIMEOUT",
            "severity": "WARNING",
            "execution_mode": "FAILSAFE_AUTONOMOUS",
            "requires_operator_approval": False,
            "watchdog_ok": False,
            "heartbeat_age_sec": hb_age,
            "voltage_pu": v,
            "ramp_kw_per_min": ramp,
            "hardware_relay_status": _hardware_relay_status(v),
            "software_trip_permitted": False,
            "summary": (
                f"Watchdog heartbeat stale ({hb_age:.0f}s > {WATCHDOG_TIMEOUT_SEC:.0f}s). "
                "Remote DERMS setpoints cancelled; inverters & BESS reverted to autonomous "
                "local IEEE 1547-2018 Volt-VAR droop curve."
            ),
            "commands": {
                "volt_var_enabled": True,
                "volt_var_q_kvar": 0.0,
                "bess_mode": "AUTONOMOUS_LOCAL_DROOP",
                "bess_cmd_kw": 0.0,
                "curtailment_pct": 0.0,
                "oltc_tap_delta": 0,
                "oltc_target_tap": tap,
                "inverter_wmax_pct": 100.0,
            },
            "projected_voltage_pu": v,
            "protocols": _build_protocol_payloads(
                cluster_name, -1, 0.0, 0.0, 0.0, tap, failsafe=True
            ),
        }

    # Base reactive power from IEEE 1547 Volt-VAR curve
    q_kvar = round(float(ieee1547_volt_var_q_kvar(v, solar_kwp)), 2)
    hw_status = _hardware_relay_status(v)

    # 2. Tier 3: Critical Pre-Trip + Hardware Handoff (> 1.07 p.u. or < 0.92 p.u.)
    if v > TIER2_V_HIGH or v < TIER3_V_LOW:
        is_over = v > TIER2_V_HIGH
        tap_delta = -2 if is_over else 2
        target_tap = max(OLTC_MIN_TAP, min(OLTC_MAX_TAP, tap + tap_delta))
        actual_tap_delta = target_tap - tap

        curtail_pct = 25.0 if is_over else 0.0
        bess_kw = _compute_bess_cmd(is_over=is_over, magnitude_kw=min(120.0, solar_kwp * 0.30), soc=soc)
        bess_mode = "MAX_CHARGE_ABSORB" if bess_kw > 0 else ("MAX_DISCHARGE_SUPPORT" if bess_kw < 0 else "SOC_LIMIT_HOLD")

        proj_v = _estimate_post_action_voltage(v, q_kvar, bess_kw, curtail_pct, actual_tap_delta, solar_kwp)
        hw_note = (
            " Voltage is in Hardware ANSI 59/27 Relay Trip Zone — substation numerical relay handles primary breaker trip in 20–50 ms; software never trips primary breakers."
            if hw_status != "STANDBY_SAFE"
            else " Primary protection remains on substation ANSI 59/27 hardware relays."
        )
        return {
            "cluster": cluster_name,
            "timestamp_ist": _now_ist_iso(),
            "tier": 3,
            "tier_label": "Tier 3 — Critical Pre-Trip + HITL Escalation",
            "severity": "CRITICAL",
            "execution_mode": "HITL_APPROVAL_REQUIRED",
            "requires_operator_approval": True,
            "watchdog_ok": True,
            "heartbeat_age_sec": hb_age,
            "voltage_pu": v,
            "ramp_kw_per_min": ramp,
            "hardware_relay_status": hw_status,
            "software_trip_permitted": False,
            "summary": (
                f"Critical voltage excursion ({v:.3f} p.u.). Operator approval required for "
                f"OLTC {actual_tap_delta:+d} tap + {curtail_pct:.0f}% inverter curtailment + "
                f"BESS {bess_kw:+.0f} kW.{hw_note}"
            ),
            "commands": {
                "volt_var_enabled": True,
                "volt_var_q_kvar": q_kvar,
                "bess_mode": bess_mode,
                "bess_cmd_kw": bess_kw,
                "curtailment_pct": curtail_pct,
                "oltc_tap_delta": actual_tap_delta,
                "oltc_target_tap": target_tap,
                "inverter_wmax_pct": round(100.0 - curtail_pct, 1),
            },
            "projected_voltage_pu": proj_v,
            "protocols": _build_protocol_payloads(
                cluster_name, 3, q_kvar, bess_kw, curtail_pct, target_tap, failsafe=False
            ),
        }

    # 3. Tier 2: Active Preventive Dispatch (1.05 < V <= 1.07 p.u.)
    if v > TIER1_V_HIGH:
        # Scale curtailment smoothly between 10% (at 1.05 p.u.) and 25% (at 1.07 p.u.)
        frac = min(1.0, max(0.0, (v - TIER1_V_HIGH) / (TIER2_V_HIGH - TIER1_V_HIGH)))
        curtail_pct = round(10.0 + 15.0 * frac, 1)
        target_tap = max(OLTC_MIN_TAP, tap - 1)
        actual_tap_delta = target_tap - tap
        bess_kw = _compute_bess_cmd(is_over=True, magnitude_kw=min(90.0, solar_kwp * 0.22), soc=soc)
        bess_mode = "CHARGE_PEAK_SHAVE" if bess_kw > 0 else "SOC_LIMIT_HOLD"
        proj_v = _estimate_post_action_voltage(v, q_kvar, bess_kw, curtail_pct, actual_tap_delta, solar_kwp)

        return {
            "cluster": cluster_name,
            "timestamp_ist": _now_ist_iso(),
            "tier": 2,
            "tier_label": "Tier 2 — Active Preventive Dispatch",
            "severity": "WARNING",
            "execution_mode": "SEMI_AUTO_OLTC_ADVISORY",
            "requires_operator_approval": True,
            "watchdog_ok": True,
            "heartbeat_age_sec": hb_age,
            "voltage_pu": v,
            "ramp_kw_per_min": ramp,
            "hardware_relay_status": hw_status,
            "software_trip_permitted": False,
            "summary": (
                f"Over-voltage ({v:.3f} p.u. > 1.05 p.u.). Recommend OLTC {actual_tap_delta:+d} tap "
                f"+ {curtail_pct:.1f}% rooftop inverter curtailment + BESS charge {bess_kw:+.0f} kW "
                f"+ Volt-VAR {q_kvar:+.1f} kVAR."
            ),
            "commands": {
                "volt_var_enabled": True,
                "volt_var_q_kvar": q_kvar,
                "bess_mode": bess_mode,
                "bess_cmd_kw": bess_kw,
                "curtailment_pct": curtail_pct,
                "oltc_tap_delta": actual_tap_delta,
                "oltc_target_tap": target_tap,
                "inverter_wmax_pct": round(100.0 - curtail_pct, 1),
            },
            "projected_voltage_pu": proj_v,
            "protocols": _build_protocol_payloads(
                cluster_name, 2, q_kvar, bess_kw, curtail_pct, target_tap, failsafe=False
            ),
        }

    # 4. Tier 1: Soft Auto-Control (1.03 < V <= 1.05, or 0.92 <= V < 0.96, or fast ramp >= 8 kW/min)
    if v > NORMAL_V_HIGH or v < NORMAL_V_LOW or abs(ramp) >= RAMP_TRIGGER_KW_PER_MIN:
        is_over = v > NORMAL_V_HIGH or (NORMAL_V_LOW <= v <= NORMAL_V_HIGH and ramp >= RAMP_TRIGGER_KW_PER_MIN)
        bess_mag = min(65.0, max(20.0, abs(ramp) * 3.5, solar_kwp * 0.14))
        bess_kw = _compute_bess_cmd(is_over=is_over, magnitude_kw=bess_mag, soc=soc)
        bess_mode = (
            "AUTO_CHARGE_SMOOTH" if bess_kw > 0 else ("AUTO_DISCHARGE_SUPPORT" if bess_kw < 0 else "SOC_LIMIT_HOLD")
        )
        # Ensure non-zero soft reactive support even inside mild ramp/1.035 region
        if q_kvar == 0.0 and v > NORMAL_V_HIGH:
            q_kvar = round(-0.08 * solar_kwp, 2)
        elif q_kvar == 0.0 and v < NORMAL_V_LOW:
            q_kvar = round(0.08 * solar_kwp, 2)

        proj_v = _estimate_post_action_voltage(v, q_kvar, bess_kw, 0.0, 0, solar_kwp)
        trigger_txt = (
            f"voltage {v:.3f} p.u."
            if (v > NORMAL_V_HIGH or v < NORMAL_V_LOW)
            else f"solar ramp {ramp:+.1f} kW/min"
        )
        return {
            "cluster": cluster_name,
            "timestamp_ist": _now_ist_iso(),
            "tier": 1,
            "tier_label": "Tier 1 — Soft Auto-Control",
            "severity": "ADVISORY",
            "execution_mode": "AUTO_EXECUTED",
            "requires_operator_approval": False,
            "watchdog_ok": True,
            "heartbeat_age_sec": hb_age,
            "voltage_pu": v,
            "ramp_kw_per_min": ramp,
            "hardware_relay_status": hw_status,
            "software_trip_permitted": False,
            "summary": (
                f"Soft preventive trigger ({trigger_txt}). Auto-dispatching IEEE 1547 Volt-VAR "
                f"({q_kvar:+.1f} kVAR) + BESS ({bess_kw:+.0f} kW) with zero curtailment and zero blackout risk."
            ),
            "commands": {
                "volt_var_enabled": True,
                "volt_var_q_kvar": q_kvar,
                "bess_mode": bess_mode,
                "bess_cmd_kw": bess_kw,
                "curtailment_pct": 0.0,
                "oltc_tap_delta": 0,
                "oltc_target_tap": tap,
                "inverter_wmax_pct": 100.0,
            },
            "projected_voltage_pu": proj_v,
            "protocols": _build_protocol_payloads(
                cluster_name, 1, q_kvar, bess_kw, 0.0, tap, failsafe=False
            ),
        }

    # 5. Tier 0: Normal Band (0.96 - 1.03 p.u., calm ramp)
    return {
        "cluster": cluster_name,
        "timestamp_ist": _now_ist_iso(),
        "tier": 0,
        "tier_label": "Tier 0 — Normal Band (Monitor Only)",
        "severity": "NORMAL",
        "execution_mode": "MONITOR_ONLY",
        "requires_operator_approval": False,
        "watchdog_ok": True,
        "heartbeat_age_sec": hb_age,
        "voltage_pu": v,
        "ramp_kw_per_min": ramp,
        "hardware_relay_status": hw_status,
        "software_trip_permitted": False,
        "summary": (
            f"Feeder voltage ({v:.3f} p.u.) and ramp ({ramp:+.1f} kW/min) within normal band "
            "(0.96–1.03 p.u.). Telemetry logging only; no DER control command required."
        ),
        "commands": {
            "volt_var_enabled": True,
            "volt_var_q_kvar": 0.0,
            "bess_mode": "STANDBY",
            "bess_cmd_kw": 0.0,
            "curtailment_pct": 0.0,
            "oltc_tap_delta": 0,
            "oltc_target_tap": tap,
            "inverter_wmax_pct": 100.0,
        },
        "projected_voltage_pu": v,
        "protocols": _build_protocol_payloads(
            cluster_name, 0, 0.0, 0.0, 0.0, tap, failsafe=False
        ),
    }


def _hardware_relay_status(v_pu: float) -> str:
    if v_pu >= HW_RELAY_OVER_V:
        return "ANSI_59_HARDWARE_OVERVOLTAGE_TRIP_ZONE"
    if v_pu <= HW_RELAY_UNDER_V:
        return "ANSI_27_HARDWARE_UNDERVOLTAGE_TRIP_ZONE"
    if v_pu > TIER2_V_HIGH or v_pu < TIER3_V_LOW:
        return "ARMED_PRE_TRIP_MARGIN"
    return "STANDBY_SAFE"


def _compute_bess_cmd(is_over: bool, magnitude_kw: float, soc: float) -> float:
    """Positive kW = Charge (absorb solar surplus); Negative kW = Discharge (support voltage)."""
    mag = round(float(magnitude_kw), 1)
    if is_over:
        return mag if soc < 90.0 else 0.0
    return -mag if soc > 20.0 else 0.0


def _estimate_post_action_voltage(
    v_pu: float,
    q_kvar: float,
    bess_kw: float,
    curtail_pct: float,
    tap_delta: int,
    solar_kwp: float,
) -> float:
    """Estimate resulting feeder tail voltage after preventive DERMS actions."""
    # Sensitivity heuristics calibrated to 11/0.415 kV Bhubaneswar distribution clusters
    dv_var = (q_kvar / max(100.0, solar_kwp)) * 0.028  # negative Q lowers V; positive Q raises V
    dv_bess = -(bess_kw / max(100.0, solar_kwp)) * 0.032  # charging (+kW) lowers V; discharging raises V
    dv_curt = -(curtail_pct / 100.0) * 0.045  # curtailment lowers reverse-flow voltage rise
    dv_oltc = tap_delta * OLTC_STEP_PU  # -1 tap = -0.0125 p.u.
    return round(max(0.85, min(1.15, v_pu + dv_var + dv_bess + dv_curt + dv_oltc)), 4)


def _build_protocol_payloads(
    cluster_name: str,
    tier: int,
    q_kvar: float,
    bess_kw: float,
    curtail_pct: float,
    oltc_tap: int,
    failsafe: bool,
) -> Dict[str, Any]:
    """Generate SunSpec Modbus TCP register map and MQTT JSON payload."""
    slug = cluster_name.split(" (")[0].lower().replace(" ", "_").replace("&", "and")
    wmax_pct_x10 = int(round((100.0 - curtail_pct) * 10))
    epoch_sec = int(datetime.now(timezone.utc).timestamp())

    modbus_registers = {
        "unit_id": 1,
        "protocol": "SunSpec Modbus TCP (Port 502)",
        "holding_registers": {
            "40001_WMaxLimPct_x10": wmax_pct_x10,
            "40002_VArSetpoint_kVAR_x10": int(round(q_kvar * 10)),
            "40101_BESS_Cmd_kW_x10": int(round(bess_kw * 10)),
            "40201_OLTC_TargetTap": int(oltc_tap),
            "40301_DERMS_Tier": int(tier),
            "40302_FailsafeMode": 1 if failsafe else 0,
            "40999_WatchdogEpoch_Low16": epoch_sec & 0xFFFF,
        },
    }

    mqtt_payload = {
        "topic": f"suryagrid/bbsr/{slug}/derms/cmd",
        "qos": 1,
        "retain": False,
        "payload": {
            "cluster": slug,
            "tier": tier,
            "failsafe_revert": failsafe,
            "inverter_wmax_pct": round(100.0 - curtail_pct, 1),
            "volt_var_q_kvar": round(q_kvar, 2),
            "bess_cmd_kw": round(bess_kw, 1),
            "oltc_target_tap": int(oltc_tap),
            "heartbeat_epoch": epoch_sec,
            "trip_breaker": False,  # Hardcoded False by design
        },
    }
    return {"modbus_tcp": modbus_registers, "mqtt": mqtt_payload}


@dataclass
class VirtualGridDeviceBus:
    """In-memory virtual field-device simulator (Smart Inverter + BESS + OLTC).

    Allows live interactive demonstration of DERMS dispatch & device ACKs without
    requiring a physical substation connection on Streamlit Community Cloud.
    """

    inverter_wmax_pct: float = 100.0
    inverter_q_kvar: float = 0.0
    bess_cmd_kw: float = 0.0
    bess_mode: str = "STANDBY"
    oltc_tap: int = 0
    failsafe_active: bool = False
    last_heartbeat_ist: str = field(default_factory=_now_ist_iso)
    last_ack_status: str = "IDLE"

    def apply_evaluation(self, eval_result: Dict[str, Any], protocol: str = "VIRTUAL_SIM") -> Dict[str, Any]:
        cmds = eval_result["commands"]
        self.inverter_wmax_pct = float(cmds["inverter_wmax_pct"])
        self.inverter_q_kvar = float(cmds["volt_var_q_kvar"])
        self.bess_cmd_kw = float(cmds["bess_cmd_kw"])
        self.bess_mode = str(cmds["bess_mode"])
        self.oltc_tap = int(cmds["oltc_target_tap"])
        self.failsafe_active = not bool(eval_result["watchdog_ok"])
        self.last_heartbeat_ist = _now_ist_iso()
        self.last_ack_status = f"ACK_OK ({protocol})"

        # Deterministic low-latency ACK simulation (14–38 ms)
        latency_ms = 14 + (abs(hash(eval_result["timestamp_ist"] + protocol)) % 25)
        return {
            "device_ack": True,
            "ack_status": self.last_ack_status,
            "ack_latency_ms": latency_ms,
            "devices_updated": ["INV-CLUSTER-01", "BESS-FEEDER-01", "OLTC-DT-01"],
            "device_state": self.snapshot(),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "INV-CLUSTER-01": {
                "protocol": "SunSpec Modbus TCP / IEEE 2030.5",
                "wmax_limit_pct": self.inverter_wmax_pct,
                "volt_var_q_kvar": self.inverter_q_kvar,
                "mode": "LOCAL_IEEE1547_FAILSAFE" if self.failsafe_active else "DERMS_SUPERVISED",
            },
            "BESS-FEEDER-01": {
                "protocol": "Modbus TCP",
                "active_power_cmd_kw": self.bess_cmd_kw,
                "mode": self.bess_mode,
            },
            "OLTC-DT-01": {
                "protocol": "IEC 61850 / DNP3 Gateway",
                "tap_position": self.oltc_tap,
                "tap_voltage_offset_pct": round(self.oltc_tap * OLTC_STEP_PU * 100.0, 2),
                "primary_breaker_control": "LOCKED_TO_HARDWARE_RELAY_ONLY",
            },
            "watchdog_failsafe_active": self.failsafe_active,
            "last_heartbeat_ist": self.last_heartbeat_ist,
            "last_ack_status": self.last_ack_status,
        }


class DERMSAuditLog:
    """Append-only, SHA-256 hash-chained Command Audit Log for regulatory compliance."""

    GENESIS_HASH = "0" * 64

    def __init__(self) -> None:
        self._entries: List[Dict[str, Any]] = []

    def append(
        self,
        eval_result: Dict[str, Any],
        operator_id: str,
        approval_status: str,
        protocol: str,
        device_ack: bool,
        ack_latency_ms: int,
    ) -> Dict[str, Any]:
        prev_hash = self._entries[-1]["entry_hash"] if self._entries else self.GENESIS_HASH
        entry_core = {
            "seq": len(self._entries) + 1,
            "command_id": f"DERMS-{uuid.uuid4().hex[:8].upper()}",
            "timestamp_ist": _now_ist_iso(),
            "cluster": eval_result["cluster"],
            "tier": eval_result["tier"],
            "tier_label": eval_result["tier_label"],
            "operator_id": operator_id,
            "approval_status": approval_status,
            "protocol": protocol,
            "pre_voltage_pu": eval_result["voltage_pu"],
            "post_voltage_pu": (
                eval_result["projected_voltage_pu"]
                if approval_status in ("AUTO_EXECUTED", "APPROVED")
                else eval_result["voltage_pu"]
            ),
            "commands": eval_result["commands"],
            "device_ack": bool(device_ack),
            "ack_latency_ms": int(ack_latency_ms),
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(entry_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = hashlib.sha256(canonical).hexdigest()
        full_entry = {**entry_core, "entry_hash": entry_hash}
        self._entries.append(full_entry)
        return full_entry

    def get_entries(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(reversed(self._entries[-limit:]))

    def verify_chain_integrity(self) -> bool:
        expected_prev = self.GENESIS_HASH
        for entry in self._entries:
            if entry.get("prev_hash") != expected_prev:
                return False
            core = {k: v for k, v in entry.items() if k != "entry_hash"}
            canonical = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if hashlib.sha256(canonical).hexdigest() != entry.get("entry_hash"):
                return False
            expected_prev = entry["entry_hash"]
        return True


def execute_derms_command(
    eval_result: Dict[str, Any],
    device_bus: VirtualGridDeviceBus,
    audit_log: DERMSAuditLog,
    operator_id: str = "SYSTEM_AUTO",
    decision: str = "APPROVE",
    protocol: str = "VIRTUAL_SIM",
) -> Dict[str, Any]:
    """Execute, reject, or failsafe-revert a DERMS evaluation and log to hash-chained audit trail."""
    decision_norm = decision.upper().strip()

    if not eval_result["watchdog_ok"]:
        ack = device_bus.apply_evaluation(eval_result, protocol=protocol)
        log_entry = audit_log.append(
            eval_result=eval_result,
            operator_id="WATCHDOG_FAILSAFE",
            approval_status="FAILSAFE_REVERTED",
            protocol=protocol,
            device_ack=ack["device_ack"],
            ack_latency_ms=ack["ack_latency_ms"],
        )
        return {"status": "FAILSAFE_REVERTED", "ack": ack, "audit_entry": log_entry}

    if decision_norm == "REJECT":
        log_entry = audit_log.append(
            eval_result=eval_result,
            operator_id=operator_id or "OPERATOR_UNKNOWN",
            approval_status="REJECTED",
            protocol=protocol,
            device_ack=False,
            ack_latency_ms=0,
        )
        return {"status": "REJECTED", "ack": {"device_ack": False, "ack_status": "OPERATOR_REJECTED"}, "audit_entry": log_entry}

    approval_status = "AUTO_EXECUTED" if not eval_result["requires_operator_approval"] else "APPROVED"
    ack = device_bus.apply_evaluation(eval_result, protocol=protocol)
    log_entry = audit_log.append(
        eval_result=eval_result,
        operator_id=operator_id if approval_status == "APPROVED" else "DERMS_AUTO_TIER1",
        approval_status=approval_status,
        protocol=protocol,
        device_ack=ack["device_ack"],
        ack_latency_ms=ack["ack_latency_ms"],
    )
    return {"status": approval_status, "ack": ack, "audit_entry": log_entry}
