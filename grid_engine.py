"""Electrical 6-Bus LinDistFlow radial power-flow solver, IEEE 1547-2018 Volt-VAR droop, P2P sharing & Physics-Residual Anomaly Detector."""

import numpy as np
import pandas as pd

from solar_model import compute_pvlib_ac_kw


def ieee1547_volt_var_q_kvar(v_pu: float, s_rated_kva: float) -> float:
    """IEEE 1547-2018 Category B piecewise-linear Volt-VAR droop curve Q(V) in kVAR (+inject / -absorb)."""
    q_max = 0.44 * s_rated_kva
    if v_pu <= 0.92:
        return q_max
    if v_pu < 0.98:
        return q_max * ((0.98 - v_pu) / (0.98 - 0.92))
    if v_pu <= 1.02:
        return 0.0  # Deadband
    if v_pu < 1.08:
        return -q_max * ((v_pu - 1.02) / (1.08 - 1.02))
    return -q_max


def solve_6bus_lindistflow(
    p_rev_total_kw: float,
    r_total_ohm: float,
    x_total_ohm: float,
    solar_cap_kwp: float,
    enable_volt_var: bool = True,
    v_sub_pu: float = 1.00,
    v_base_kv: float = 0.415,
) -> dict:
    """
    6-Bus Radial Feeder LinDistFlow Solver (Bus 0 Substation -> Bus 5 Tail-End).
    Computes per-bus voltages (p.u.), branch reactive compensation (kVAR), and I^2*R line losses (kW).
    """
    n_seg = 5
    r_seg = r_total_ohm / n_seg
    x_seg = x_total_ohm / n_seg
    # Scale impedance to 415V equivalent three-phase base (V_base^2 in kV^2 -> 1000*V_base^2 for kW)
    v_base_sq_kw = (v_base_kv ** 2) * 1000.0
    # Effective LV/MV feeder distribution factor calibrated to urban Bhubaneswar 400V/11kV clusters
    scale = 0.16

    # Distribute net reverse injection across Buses 1..5 (weighted slightly toward residential tail)
    weights = np.array([0.15, 0.18, 0.20, 0.22, 0.25])
    p_bus = p_rev_total_kw * weights
    q_bus = np.zeros(n_seg)

    v_pu = np.full(n_seg + 1, v_sub_pu, dtype=float)
    # 3 fixed-point iterations to converge IEEE 1547 Volt-VAR Q(V) feedback
    for _ in range(3):
        if enable_volt_var and solar_cap_kwp > 0:
            for idx in range(n_seg):
                q_bus[idx] = ieee1547_volt_var_q_kvar(v_pu[idx + 1], solar_cap_kwp * weights[idx])
        else:
            q_bus[:] = 0.0

        # Backward sweep: cumulative branch flows P_ij, Q_ij from tail to substation
        p_branch = np.cumsum(p_bus[::-1])[::-1]
        q_branch = np.cumsum(q_bus[::-1])[::-1]

        # Forward sweep: bus voltages via LinDistFlow V_j^2 = V_i^2 + 2*(R*P_rev + X*Q_inj)/V_base^2
        v_sq = v_sub_pu ** 2
        v_pu[0] = v_sub_pu
        for b in range(n_seg):
            dv_sq = 2.0 * scale * (r_seg * p_branch[b] + x_seg * q_branch[b]) / max(v_base_sq_kw, 1.0)
            v_sq = max(0.84, min(1.26, v_sq + dv_sq))
            v_pu[b + 1] = float(np.sqrt(v_sq))

    # Real I^2*R branch line losses (kW)
    p_branch = np.cumsum(p_bus[::-1])[::-1]
    q_branch = np.cumsum(q_bus[::-1])[::-1]
    s_sq = p_branch ** 2 + q_branch ** 2
    losses_kw = float(np.sum(scale * r_seg * s_sq / (v_base_sq_kw * np.maximum(v_pu[1:] ** 2, 0.85))))

    # Unbalanced 3-Phase Indian LT Feeder Approximation (48% Phase R, 30% Phase Y, 22% Phase B single-phase PV split)
    dv = v_pu - v_sub_pu
    v_phase_r = np.clip(v_sub_pu + dv * 1.44, 0.90, 1.15)  # Heavily loaded single-phase solar feeder phase
    v_phase_y = np.clip(v_sub_pu + dv * 0.90, 0.90, 1.15)
    v_phase_b = np.clip(v_sub_pu + dv * 0.66, 0.90, 1.15)
    tail_triplet = np.array([v_phase_r[-1], v_phase_y[-1], v_phase_b[-1]])
    v_mean = float(np.mean(tail_triplet))
    vuf_pct = float((np.max(np.abs(tail_triplet - v_mean)) / max(v_mean, 1e-6)) * 100.0)

    return {
        "bus_voltages_pu": np.round(v_pu, 4),
        "bus_phase_r": np.round(v_phase_r, 4),
        "bus_phase_y": np.round(v_phase_y, 4),
        "bus_phase_b": np.round(v_phase_b, 4),
        "vuf_pct": round(vuf_pct, 2),
        "tail_voltage_pu": round(float(v_pu[-1]), 4),
        "total_q_kvar": round(float(np.sum(q_bus)), 2),
        "line_losses_kw": round(max(0.0, losses_kw), 2),
    }


def detect_physics_residual_anomalies(sim_df: pd.DataFrame, cluster_cfg: dict) -> pd.DataFrame:
    """Physics-Residual Anomaly Detector flagging cloud-edge drops, inverter clipping, and soiling degradation."""
    day = sim_df[sim_df["ghi"] > 50].copy()
    if len(day) == 0:
        return pd.DataFrame(columns=["Timestamp", "Anomaly Type", "Residual (kW)", "Z-Score", "Recommended Action"])

    residuals = day["solar_actual_kw"].values - day["solar_forecast_kw"].values
    std = float(np.std(residuals))
    mean = float(np.mean(residuals))
    z_scores = (residuals - mean) / max(std, 1.0)

    records = []
    for idx, (_, row) in enumerate(day.iterrows()):
        res_kw = float(residuals[idx])
        z = float(z_scores[idx])
        ts = row["timestamp"].strftime("%d %b %H:%M IST")
        if res_kw < -0.35 * cluster_cfg["solar_kwp"] or z < -2.0:
            records.append(
                {
                    "Timestamp": ts,
                    "Anomaly Type": "Severe Cloud-Wall / Inverter Trip",
                    "Residual (kW)": round(res_kw, 1),
                    "Z-Score": round(z, 2),
                    "Recommended Action": "Verify string inverter telemetry & hold BESS discharge reserve",
                }
            )
        elif row["voltage_base_pu"] > 1.055 and row["solar_actual_kw"] > 0.55 * cluster_cfg["solar_kwp"]:
            records.append(
                {
                    "Timestamp": ts,
                    "Anomaly Type": "Over-Voltage Inverter Clipping Risk",
                    "Residual (kW)": round(res_kw, 1),
                    "Z-Score": round(z, 2),
                    "Recommended Action": "Enable IEEE 1547 Volt-VAR Q-absorption to avoid inverter trip",
                }
            )
        elif row["ghi"] > 450 and (row["solar_actual_kw"] / max(cluster_cfg["solar_kwp"], 1.0)) < 0.30:
            records.append(
                {
                    "Timestamp": ts,
                    "Anomaly Type": "Panel Soiling / Dust Degradation",
                    "Residual (kW)": round(res_kw, 1),
                    "Z-Score": round(z, 2),
                    "Recommended Action": "Schedule rooftop PV cleaning cycle for affected cluster",
                }
            )

    if not records:
        records.append(
            {
                "Timestamp": day.iloc[0]["timestamp"].strftime("%d %b %H:%M IST"),
                "Anomaly Type": "Healthy Physics Alignment",
                "Residual (kW)": 0.0,
                "Z-Score": 0.0,
                "Recommended Action": "No inverter trips or abnormal soiling residuals detected",
            }
        )
    return pd.DataFrame(records[:10])


def build_cluster_load_profile(
    hours: np.ndarray, base_kw: float, profile_type: str, tpcodl_live_mw: float
) -> np.ndarray:
    """Urban Bhubaneswar feeder demand scaled dynamically by live SLDC TPCODL load factor."""
    sldc_scale = float(np.clip(tpcodl_live_mw / 1480.0, 0.80, 1.25))
    if profile_type == "residential":
        shape = (
            0.55
            + 0.22 * np.exp(-0.5 * ((hours - 8.5) / 1.8) ** 2)
            - 0.12 * np.exp(-0.5 * ((hours - 13.0) / 2.0) ** 2)
            + 0.55 * np.exp(-0.5 * ((hours - 20.5) / 2.5) ** 2)
        )
    elif profile_type == "commercial":
        shape = (
            0.42
            + 0.65 * np.exp(-0.5 * ((hours - 14.0) / 3.2) ** 2)
            + 0.20 * np.exp(-0.5 * ((hours - 19.5) / 2.0) ** 2)
        )
    else:
        shape = (
            0.50
            + 0.30 * np.exp(-0.5 * ((hours - 12.5) / 3.0) ** 2)
            + 0.48 * np.exp(-0.5 * ((hours - 20.0) / 2.5) ** 2)
        )
    return base_kw * shape * sldc_scale


def simulate_feeder_and_mitigation(
    df: pd.DataFrame,
    cluster_cfg: dict,
    xgb_model,
    tpcodl_live_mw: float,
    cloud_drop_pct: int,
    cloud_hour: int,
    enable_bess: bool,
    bess_kwh: float,
    enable_volt_var: bool,
    export_cap_pct: int,
    enable_dr: bool,
    enable_p2p: bool = True,
) -> pd.DataFrame:
    """Simulate solar forecast, 6-Bus LinDistFlow voltages, IEEE 1547 Volt-VAR, I^2*R losses, P2P & BESS."""
    cap_kwp = cluster_cfg["solar_kwp"]
    dt_kva = cluster_cfg["dt_kva"]
    hours = df["timestamp"].dt.hour.values
    months = df["timestamp"].dt.month.values

    pv_phys = compute_pvlib_ac_kw(df, cluster_cfg["lat"], cluster_cfg["lon"], cap_kwp)
    X_feat = pd.DataFrame(
        {
            "hour": hours,
            "month": months,
            "ghi": df["ghi"].values,
            "dni": df["dni"].values,
            "dhi": df["dhi"].values,
            "cloud_cover": df["cloud_cover"].values,
            "temp_c": df["temp_c"].values,
            "humidity": df["humidity"].values,
        }
    )
    pv_xgb = np.clip(xgb_model.predict(X_feat), 0.0, 1.0) * cap_kwp
    solar_forecast = 0.5 * pv_phys + 0.5 * pv_xgb
    solar_forecast[df["ghi"].values < 5] = 0.0

    solar_actual = solar_forecast.copy()
    if cloud_drop_pct > 0:
        if cloud_drop_pct >= 80:
            storm_mask = (np.arange(len(df)) < 24) & (hours >= cloud_hour) & (hours <= cloud_hour + 1)
            solar_actual[storm_mask] *= 1.0 - (cloud_drop_pct / 100.0)
        else:
            day1_mask = (np.arange(len(df)) < 24) & (hours == cloud_hour)
            solar_actual[day1_mask] *= 1.0 - (cloud_drop_pct / 100.0)

    load_base = build_cluster_load_profile(hours, cluster_cfg["base_load_kw"], cluster_cfg["profile"], tpcodl_live_mw)
    reverse_flow_base = solar_actual - load_base
    dt_min = max(1.0, float((df["timestamp"].iloc[1] - df["timestamp"].iloc[0]).total_seconds() / 60.0)) if len(df) > 1 else 15.0
    dt_hr = dt_min / 60.0
    ramp_base_kw_min = np.abs(np.diff(solar_actual, prepend=solar_actual[0])) / dt_min

    # DER Mitigation
    load_mit = load_base.copy()
    if enable_dr:
        midday = (hours >= 11) & (hours <= 15)
        evening = (hours >= 19) & (hours <= 22)
        load_mit[midday] += 0.14 * cluster_cfg["base_load_kw"]
        load_mit[evening] -= 0.08 * cluster_cfg["base_load_kw"]

    p2p_routed = np.zeros(len(df))
    if enable_p2p:
        surplus = np.maximum(0.0, solar_actual - load_mit)
        p2p_routed = 0.35 * surplus
        load_mit = load_mit + p2p_routed

    solar_mit = solar_actual.copy()
    if enable_volt_var and export_cap_pct < 100:
        max_export = (export_cap_pct / 100.0) * cap_kwp
        solar_mit = np.minimum(solar_mit, load_mit + max_export)

    bess_power = np.zeros(len(df))
    soc = np.zeros(len(df))
    curr_soc = 0.45
    bess_max_kw = bess_kwh * 0.5
    reverse_after_bess = solar_mit - load_mit

    for i in range(len(df)):
        if enable_bess and bess_kwh > 0:
            rev = reverse_after_bess[i]
            if rev > 0.15 * dt_kva and curr_soc < 0.90:
                charge_kw = min(rev - 0.15 * dt_kva, bess_max_kw, (0.90 - curr_soc) * bess_kwh)
                bess_power[i] = charge_kw
                curr_soc += (charge_kw * dt_hr) / bess_kwh
            elif i > 0 and (solar_actual[i - 1] - solar_actual[i]) > 0.25 * cap_kwp and curr_soc > 0.15:
                drop_kw = solar_actual[i - 1] - solar_actual[i]
                smooth_kw = min(0.65 * drop_kw, bess_max_kw, (curr_soc - 0.15) * bess_kwh)
                bess_power[i] = -smooth_kw
                curr_soc -= (smooth_kw * dt_hr) / bess_kwh
            elif rev < -0.55 * dt_kva and curr_soc > 0.15:
                discharge_kw = min(abs(rev) - 0.55 * dt_kva, bess_max_kw, (curr_soc - 0.15) * bess_kwh)
                bess_power[i] = -discharge_kw
                curr_soc -= (discharge_kw * dt_hr) / bess_kwh
        soc[i] = curr_soc * 100.0

    reverse_flow_mit = (solar_mit - bess_power) - load_mit
    net_gen_mit = solar_mit - bess_power
    ramp_mit_kw_min = np.abs(np.diff(net_gen_mit, prepend=net_gen_mit[0])) / dt_min

    # Solve 6-Bus LinDistFlow + IEEE 1547 Volt-VAR for every hour (Baseline vs Mitigated)
    v_base_arr = np.zeros(len(df))
    v_mit_arr = np.zeros(len(df))
    loss_base_arr = np.zeros(len(df))
    loss_mit_arr = np.zeros(len(df))
    q_kvar_arr = np.zeros(len(df))

    for i in range(len(df)):
        pf_base = solve_6bus_lindistflow(
            float(reverse_flow_base[i]), cluster_cfg["r_ohm"], cluster_cfg["x_ohm"], cap_kwp, enable_volt_var=False
        )
        pf_mit = solve_6bus_lindistflow(
            float(reverse_flow_mit[i]), cluster_cfg["r_ohm"], cluster_cfg["x_ohm"], cap_kwp, enable_volt_var=enable_volt_var
        )
        v_base_arr[i] = pf_base["tail_voltage_pu"]
        v_mit_arr[i] = pf_mit["tail_voltage_pu"]
        loss_base_arr[i] = pf_base["line_losses_kw"]
        loss_mit_arr[i] = pf_mit["line_losses_kw"]
        q_kvar_arr[i] = pf_mit["total_q_kvar"]

    rel_unc = 0.06 + 0.18 * (df["cloud_cover"].values / 100.0)
    solar_p10 = np.clip(solar_forecast * (1.0 - rel_unc), 0.0, cap_kwp)
    solar_p90 = np.clip(solar_forecast * (1.0 + rel_unc), 0.0, cap_kwp)

    res = df.copy()
    res["solar_forecast_kw"] = np.round(solar_forecast, 1)
    res["solar_p10_kw"] = np.round(solar_p10, 1)
    res["solar_p90_kw"] = np.round(solar_p90, 1)
    res["solar_actual_kw"] = np.round(solar_actual, 1)
    res["load_base_kw"] = np.round(load_base, 1)
    res["load_kw"] = res["load_base_kw"]
    res["net_load_raw_kw"] = np.round(-reverse_flow_base, 1)
    res["net_load_mitigated_kw"] = np.round(-reverse_flow_mit, 1)
    res["load_mit_kw"] = np.round(load_mit, 1)
    res["p2p_routed_kw"] = np.round(p2p_routed, 1)
    res["reverse_base_kw"] = np.round(reverse_flow_base, 1)
    res["reverse_mit_kw"] = np.round(reverse_flow_mit, 1)
    res["voltage_base_pu"] = np.round(v_base_arr, 4)
    res["voltage_mit_pu"] = np.round(v_mit_arr, 4)
    res["line_loss_base_kw"] = np.round(loss_base_arr, 2)
    res["line_loss_mit_kw"] = np.round(loss_mit_arr, 2)
    res["volt_var_q_kvar"] = np.round(q_kvar_arr, 2)
    res["bess_kw"] = np.round(bess_power, 1)
    res["bess_soc_pct"] = np.round(soc, 1)
    res["ramp_base"] = np.round(ramp_base_kw_min, 2)
    res["ramp_mit"] = np.round(ramp_mit_kw_min, 2)
    return res
