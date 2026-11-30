"""Advanced analytics for SuryaGrid Bhubaneswar: Hosting Capacity, P2P Sharing, Financial/CO2 Impact & TPCODL Dispatch Log."""

import numpy as np
import pandas as pd


def compute_hosting_capacity(cluster_cfg: dict, sim_df: pd.DataFrame) -> dict:
    """Estimate maximum safe rooftop solar hosting capacity (kWp) before 1.05 p.u. or 80% DT thermal limit."""
    dt_kva = float(cluster_cfg["dt_kva"])
    installed_kwp = float(cluster_cfg["solar_kwp"])
    r_ohm = float(cluster_cfg["r_ohm"])
    k_v = 0.00038 * (r_ohm / 0.24)

    # Min midday load (11 AM - 3 PM) dictates worst-case reverse power flow
    midday = sim_df[sim_df["timestamp"].dt.hour.between(11, 15)]
    min_midday_load = float(midday["load_mit_kw"].min()) if len(midday) else float(cluster_cfg["base_load_kw"] * 0.5)

    # Max reverse flow allowed before 1.05 p.u. (dV = 0.05 p.u.)
    max_rev_voltage_kw = 0.05 / max(k_v, 1e-6)
    # Max reverse flow allowed before 80% DT rating
    max_rev_thermal_kw = 0.80 * dt_kva
    safe_rev_limit_kw = min(max_rev_voltage_kw, max_rev_thermal_kw)

    # Peak solar output is ~0.78 * installed_kwp in Bhubaneswar midday heat
    max_safe_kwp = (safe_rev_limit_kw + min_midday_load) / 0.78
    remaining_kwp = max(0.0, max_safe_kwp - installed_kwp)
    utilization_pct = min(130.0, (installed_kwp / max(max_safe_kwp, 1.0)) * 100.0)
    safe_new_3kw_homes = int(remaining_kwp // 3.0)

    return {
        "installed_kwp": round(installed_kwp, 1),
        "max_safe_kwp": round(max_safe_kwp, 1),
        "remaining_kwp": round(remaining_kwp, 1),
        "utilization_pct": round(utilization_pct, 1),
        "safe_new_3kw_homes": safe_new_3kw_homes,
        "limiting_factor": "Voltage Limit (1.05 p.u.)" if max_rev_voltage_kw < max_rev_thermal_kw else "DT Thermal Limit (80%)",
    }


def compute_p2p_and_financial_impact(sim_df: pd.DataFrame, enable_p2p: bool) -> dict:
    """Compute P2P local solar sharing, Rupee savings (Odisha tariff), curtailment saved, and CO2 offset."""
    total_solar_kwh = float(sim_df["solar_actual_kw"].sum())
    base_rev = np.maximum(0.0, sim_df["reverse_base_kw"].values)
    mit_rev = np.maximum(0.0, sim_df["reverse_mit_kw"].values)

    # Virtual P2P sharing absorbs up to 35% of midday residential excess into nearby commercial/EV loads
    p2p_absorbed_kwh = float(np.sum(base_rev) * 0.35) if enable_p2p else 0.0
    bess_charged_kwh = float(np.sum(np.maximum(0.0, sim_df["bess_kw"].values)))

    # Indicative Odisha domestic/commercial blended tariff (INR 6.20/kWh) & India grid CO2 factor (0.716 kg/kWh)
    tariff_inr = 6.20
    co2_factor = 0.716

    prosumer_savings_48h_inr = total_solar_kwh * tariff_inr
    monthly_projected_inr = prosumer_savings_48h_inr * 15.0
    curtailment_saved_kwh = max(0.0, float(np.sum(base_rev) - np.sum(mit_rev))) + p2p_absorbed_kwh * 0.5
    curtailment_saved_inr = curtailment_saved_kwh * tariff_inr
    co2_avoided_kg = total_solar_kwh * co2_factor
    trees_equiv = max(1, int(round(co2_avoided_kg / 21.0)))  # ~21 kg CO2 per mature tree/year

    return {
        "total_solar_kwh": round(total_solar_kwh, 1),
        "p2p_absorbed_kwh": round(p2p_absorbed_kwh, 1),
        "bess_charged_kwh": round(bess_charged_kwh, 1),
        "prosumer_savings_48h_inr": round(prosumer_savings_48h_inr, 0),
        "monthly_projected_inr": round(monthly_projected_inr, 0),
        "curtailment_saved_inr": round(curtailment_saved_inr, 0),
        "co2_avoided_kg": round(co2_avoided_kg, 1),
        "trees_equiv": trees_equiv,
    }


def generate_tpcodl_dispatch_log(
    sim_df: pd.DataFrame,
    cluster_name: str,
    cluster_cfg: dict,
    enable_p2p: bool,
    kalbaisakhi_active: bool,
) -> pd.DataFrame:
    """Generate timestamped automated TPCODL Grid-Ops dispatch commands for shift engineers."""
    dt_kva = float(cluster_cfg["dt_kva"])
    events = []

    for i, row in sim_df.iterrows():
        ts = row["timestamp"].strftime("%d %b %H:%M IST")
        v_base = float(row["voltage_base_pu"])
        v_mit = float(row["voltage_mit_pu"])
        rev_base = float(row["reverse_base_kw"])
        bess_kw = float(row["bess_kw"])
        ramp = float(row["ramp_base"])

        if kalbaisakhi_active and ramp >= 6.0:
            events.append(
                {
                    "Timestamp": ts,
                    "Severity": "CRITICAL",
                    "Cluster": cluster_name.split(" (")[0],
                    "Grid Trigger": f"Kalbaisakhi Cloud Wall (-{ramp:.1f} kW/min ramp)",
                    "Automated TPCODL Action": f"BESS Microgrid Discharge {abs(bess_kw):.1f} kW; protect critical hospital/pump feeder",
                    "Post-Action Voltage": f"{v_mit:.3f} p.u.",
                }
            )
        elif v_base > 1.05:
            p2p_note = " + P2P Route to Commercial/EV" if enable_p2p else ""
            events.append(
                {
                    "Timestamp": ts,
                    "Severity": "CRITICAL",
                    "Cluster": cluster_name.split(" (")[0],
                    "Grid Trigger": f"Over-Voltage Forecast ({v_base:.3f} p.u., +{rev_base:.0f} kW reverse)",
                    "Automated TPCODL Action": f"BESS Charge +{max(0.0, bess_kw):.1f} kW + Volt-VAR Q-Absorption{p2p_note}",
                    "Post-Action Voltage": f"{v_mit:.3f} p.u.",
                }
            )
        elif rev_base > 0.22 * dt_kva:
            events.append(
                {
                    "Timestamp": ts,
                    "Severity": "WARNING",
                    "Cluster": cluster_name.split(" (")[0],
                    "Grid Trigger": f"High Reverse Injection ({rev_base:.0f} kW on {dt_kva:.0f} kVA DT)",
                    "Automated TPCODL Action": f"Pre-charge Community BESS (+{max(0.0, bess_kw):.1f} kW) & Midday EV Load Shift",
                    "Post-Action Voltage": f"{v_mit:.3f} p.u.",
                }
            )
        elif ramp >= 4.5:
            events.append(
                {
                    "Timestamp": ts,
                    "Severity": "WARNING",
                    "Cluster": cluster_name.split(" (")[0],
                    "Grid Trigger": f"Cloud-Edge Ramp Swing ({ramp:.1f} kW/min)",
                    "Automated TPCODL Action": f"BESS Ramp Smoothing ({bess_kw:+.1f} kW) active",
                    "Post-Action Voltage": f"{v_mit:.3f} p.u.",
                }
            )

    if not events:
        events.append(
            {
                "Timestamp": sim_df.iloc[0]["timestamp"].strftime("%d %b %H:%M IST"),
                "Severity": "INFO",
                "Cluster": cluster_name.split(" (")[0],
                "Grid Trigger": "All 48-hr feeder parameters within OERC/IEEE limits",
                "Automated TPCODL Action": "Standard net-metering dispatch; no emergency curtailment needed",
                "Post-Action Voltage": f"{float(sim_df['voltage_mit_pu'].max()):.3f} p.u.",
            }
        )

    return pd.DataFrame(events[:14])


def auto_optimize_der_settings(
    weather_df: pd.DataFrame,
    cluster_cfg: dict,
    xgb_model,
    tpcodl_live_mw: float,
    cloud_drop_pct: int,
    cloud_hour: int,
) -> dict:
    """Fast grid-search optimizer finding minimum-cost DER settings keeping voltage <= 1.048 p.u."""
    from grid_engine import simulate_feeder_and_mitigation

    best = None
    for bess_kwh in (80, 120, 180, 240, 320, 400):
        for cap_pct in (100, 90, 80, 70, 60):
            sim = simulate_feeder_and_mitigation(
                weather_df,
                cluster_cfg,
                xgb_model,
                tpcodl_live_mw,
                cloud_drop_pct,
                cloud_hour,
                enable_bess=True,
                bess_kwh=float(bess_kwh),
                enable_volt_var=True,
                export_cap_pct=cap_pct,
                enable_dr=True,
                enable_p2p=True,
            )
            v_peak = float(sim["voltage_mit_pu"].max())
            ramp_peak = float(sim["ramp_mit"].max())
            # Prefer zero voltage violations, minimal curtailment (higher cap_pct), and smaller BESS
            if v_peak <= 1.048:
                return {
                    "bess_kwh": bess_kwh,
                    "export_cap_pct": cap_pct,
                    "enable_bess": True,
                    "enable_volt_var": True,
                    "enable_dr": True,
                    "enable_p2p": True,
                    "peak_v_pu": round(v_peak, 3),
                    "peak_ramp": round(ramp_peak, 1),
                    "status": "Optimal Safe Lock Achieved",
                }
            if best is None or v_peak < best["peak_v_pu"]:
                best = {
                    "bess_kwh": bess_kwh,
                    "export_cap_pct": cap_pct,
                    "enable_bess": True,
                    "enable_volt_var": True,
                    "enable_dr": True,
                    "enable_p2p": True,
                    "peak_v_pu": round(v_peak, 3),
                    "peak_ramp": round(ramp_peak, 1),
                    "status": "Best Available Stabilization",
                }
    return best


def evaluate_prosumer_home(cluster_name: str, cluster_cfg: dict, hc_stats: dict, kw_size: float) -> dict:
    """Evaluate a Bhubaneswar homeowner's rooftop solar system under PM Surya Ghar & OERC rules."""
    if kw_size <= 1.0:
        subsidy_inr = 30000
    elif kw_size <= 2.0:
        subsidy_inr = 60000
    else:
        subsidy_inr = 78000  # Max Central PM Surya Ghar CFA for >= 3 kW residential

    oerc_approval = (
        "Instant Approval (No Feasibility Study <= 10 kW)"
        if kw_size <= 10.0
        else "TPCODL DT Technical Feasibility Check Required (> 10 kW)"
    )
    monthly_kwh = kw_size * 4.2 * 30.0  # Bhubaneswar avg ~4.2 kWh/kWp/day
    monthly_savings_inr = monthly_kwh * 6.20
    remaining = float(hc_stats["remaining_kwp"])

    if remaining >= kw_size:
        grid_verdict = f"SAFE TO CONNECT: {cluster_name.split(' (')[0]} has +{remaining:.0f} kWp spare DT headroom."
        safe_flag = True
    else:
        grid_verdict = (
            f"SMART INVERTER RECOMMENDED: {cluster_name.split(' (')[0]} is near voltage limit — "
            "enable Volt-VAR / Hybrid BESS per OERC rules."
        )
        safe_flag = False

    return {
        "kw_size": kw_size,
        "central_subsidy_inr": subsidy_inr,
        "oerc_approval": oerc_approval,
        "monthly_kwh": round(monthly_kwh, 0),
        "monthly_savings_inr": round(monthly_savings_inr, 0),
        "grid_verdict": grid_verdict,
        "safe_flag": safe_flag,
    }


def compute_btm_visibility(sim_df: pd.DataFrame) -> dict:
    """Reconstruct Behind-the-Meter (BTM) hidden rooftop solar vs. blind feeder net meter."""
    dt_h = 0.25 if len(sim_df) > 60 else 1.0
    solar = sim_df["solar_actual_kw"].clip(lower=0.0)
    gross_load = sim_df["load_base_kw"].clip(lower=1.0)
    net_blind = (sim_df["load_base_kw"] - sim_df["solar_actual_kw"])

    peak_idx = int(solar.idxmax())
    peak_hidden_kw = float(solar.iloc[peak_idx])
    true_gross_at_peak = float(gross_load.iloc[peak_idx])
    blind_net_at_peak = float(net_blind.iloc[peak_idx])
    visibility_gap_pct = float((peak_hidden_kw / max(true_gross_at_peak, 1.0)) * 100.0)
    total_hidden_kwh = float(solar.sum() * dt_h)

    return {
        "peak_hidden_btm_kw": round(peak_hidden_kw, 1),
        "true_gross_at_peak_kw": round(true_gross_at_peak, 1),
        "blind_net_at_peak_kw": round(blind_net_at_peak, 1),
        "max_visibility_gap_pct": round(visibility_gap_pct, 1),
        "total_hidden_solar_kwh": round(total_hidden_kwh, 1),
        "peak_timestamp": str(sim_df["timestamp"].iloc[peak_idx]),
    }


def simulate_1min_cloud_ramp(
    cluster_cfg: dict,
    cloud_drop_pct: int,
    enable_bess: bool,
    bess_kwh: float,
) -> tuple[pd.DataFrame, dict]:
    """Simulate a 60-minute midday partly-cloudy window at 1-min resolution (40-60% swings in minutes)."""
    kwp = float(cluster_cfg["solar_kwp"])
    clear_base = kwp * 0.84
    drop_amp = max(0.52, min(0.88, cloud_drop_pct / 100.0)) if cloud_drop_pct > 0 else 0.54
    ramp_limit_kw_min = kwp * 0.10  # 10%/min CEA/IEEE ramp-rate ceiling

    mins = np.arange(60)
    labels = [f"12:{m:02d}" for m in mins]
    # Realistic Bhubaneswar cumulus cloud-edge sequence: 3 rapid drops & recoveries over 60 minutes
    transmittance = np.ones(60, dtype=float)
    # Cloud 1 (mins 10-18): rapid 48-55% drop in 2 minutes
    transmittance[10] = 1.0 - 0.35 * drop_amp
    transmittance[11] = 1.0 - 0.82 * drop_amp
    transmittance[12:16] = 1.0 - drop_amp
    transmittance[16] = 1.0 - 0.60 * drop_amp
    transmittance[17] = 1.0 - 0.22 * drop_amp
    # Cloud 2 (mins 28-37): sharp cloud-edge dip + brief cloud-enhancement spike (+6%)
    transmittance[27] = 1.05
    transmittance[28] = 1.0 - 0.45 * drop_amp
    transmittance[29] = 1.0 - 0.95 * drop_amp
    transmittance[30:35] = 1.0 - min(0.92, drop_amp * 1.06)
    transmittance[35] = 1.0 - 0.55 * drop_amp
    transmittance[36] = 1.0 - 0.18 * drop_amp
    # Cloud 3 (mins 46-52): shorter passing convective cloud
    transmittance[46] = 1.0 - 0.42 * drop_amp
    transmittance[47:50] = 1.0 - 0.78 * drop_amp
    transmittance[50] = 1.0 - 0.30 * drop_amp

    # Gentle deterministic ripple
    ripple = 1.0 + 0.015 * np.sin(mins * 0.7)
    raw_solar = np.clip(clear_base * transmittance * ripple, 0.0, kwp)

    # Fast BESS ramp-rate limiter (slew-rate clamping to <= 10%/min)
    max_bess_power_kw = (bess_kwh * 0.65) if enable_bess else 0.0
    smoothed = np.zeros(60, dtype=float)
    bess_kw = np.zeros(60, dtype=float)
    smoothed[0] = raw_solar[0]
    for i in range(1, 60):
        delta = raw_solar[i] - smoothed[i - 1]
        if abs(delta) > ramp_limit_kw_min and enable_bess:
            target = smoothed[i - 1] + np.sign(delta) * (ramp_limit_kw_min * 0.85)
            req_bess = target - raw_solar[i]
            actual_bess = float(np.clip(req_bess, -max_bess_power_kw, max_bess_power_kw))
            bess_kw[i] = actual_bess
            smoothed[i] = raw_solar[i] + actual_bess
        else:
            smoothed[i] = raw_solar[i]
            bess_kw[i] = 0.0

    ramp_raw = np.abs(np.diff(raw_solar, prepend=raw_solar[0]))
    ramp_smooth = np.abs(np.diff(smoothed, prepend=smoothed[0]))

    viol_raw = int((ramp_raw > ramp_limit_kw_min).sum())
    viol_smooth = int((ramp_smooth > ramp_limit_kw_min).sum())
    oltc_taps_saved = max(0, int(round((viol_raw - viol_smooth) * 1.5)))

    ramp_df = pd.DataFrame({
        "minute": labels,
        "raw_solar_kw": np.round(raw_solar, 1),
        "smoothed_solar_kw": np.round(smoothed, 1),
        "bess_ramp_kw": np.round(bess_kw, 1),
        "ramp_raw_kw_min": np.round(ramp_raw, 1),
        "ramp_smooth_kw_min": np.round(ramp_smooth, 1),
    })

    summary = {
        "ramp_limit_kw_min": round(ramp_limit_kw_min, 1),
        "max_raw_ramp_kw_min": round(float(ramp_raw.max()), 1),
        "max_raw_ramp_pct_min": round(float(ramp_raw.max() / max(kwp, 1.0) * 100.0), 1),
        "max_smooth_ramp_kw_min": round(float(ramp_smooth.max()), 1),
        "max_smooth_ramp_pct_min": round(float(ramp_smooth.max() / max(kwp, 1.0) * 100.0), 1),
        "violations_raw": viol_raw,
        "violations_smooth": viol_smooth,
        "oltc_taps_saved": oltc_taps_saved,
        "peak_drop_pct": round(drop_amp * 100.0, 0),
    }
    return ramp_df, summary


def compute_bidirectional_protection_metrics(sim_df: pd.DataFrame, cluster_cfg: dict) -> dict:
    """Assess unidirectional feeder protection & reverse power flow risk before vs. after DER."""
    dt_h = 0.25 if len(sim_df) > 60 else 1.0
    dt_kva = float(cluster_cfg["dt_kva"])

    rev_raw = (-(sim_df["load_base_kw"] - sim_df["solar_actual_kw"])).clip(lower=0.0)
    rev_mit = sim_df["reverse_mit_kw"].clip(lower=0.0)

    rev_hours_raw = float((rev_raw > 1.0).sum() * dt_h)
    rev_hours_mit = float((rev_mit > 1.0).sum() * dt_h)
    peak_rev_raw_kw = float(rev_raw.max())
    peak_rev_mit_kw = float(rev_mit.max())
    peak_rev_raw_pct = float((peak_rev_raw_kw / max(dt_kva, 1.0)) * 100.0)
    peak_rev_mit_pct = float((peak_rev_mit_kw / max(dt_kva, 1.0)) * 100.0)
    rev_energy_raw_kwh = float(rev_raw.sum() * dt_h)
    rev_energy_mit_kwh = float(rev_mit.sum() * dt_h)

    def _status(pct: float) -> str:
        if pct >= 50.0:
            return "PROTECTION BLINDING RISK"
        if pct >= 20.0:
            return "REVERSE-FLOW RELAY WARNING"
        return "UNIDIRECTIONAL SAFE"

    return {
        "reverse_hours_raw": round(rev_hours_raw, 1),
        "reverse_hours_mit": round(rev_hours_mit, 1),
        "peak_reverse_raw_kw": round(peak_rev_raw_kw, 1),
        "peak_reverse_mit_kw": round(peak_rev_mit_kw, 1),
        "peak_reverse_raw_pct_dt": round(peak_rev_raw_pct, 1),
        "peak_reverse_mit_pct_dt": round(peak_rev_mit_pct, 1),
        "reverse_energy_raw_kwh": round(rev_energy_raw_kwh, 1),
        "reverse_energy_mit_kwh": round(rev_energy_mit_kwh, 1),
        "reverse_energy_saved_kwh": round(max(0.0, rev_energy_raw_kwh - rev_energy_mit_kwh), 1),
        "protection_status_raw": _status(peak_rev_raw_pct),
        "protection_status_mit": _status(peak_rev_mit_pct),
    }
