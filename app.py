"""SuryaGrid Bhubaneswar — Multi-Page Glassmorphic Solar Forecast & Grid Operations Web App."""

import hashlib
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from datetime import datetime, timedelta, timezone

from auth_db import (
    _row_to_telemetry_payload,
    auto_log_current_15min_record,
    fetch_user_snapshots,
    is_supabase_configured,
    query_15min_telemetry_range,
    save_grid_snapshot,
    supabase_sign_in,
    supabase_sign_out,
    supabase_sign_up,
    sync_48hr_15min_records_to_db,
)
from config import CLUSTERS
from data_fetcher import fetch_15min_weather_for_date_range, fetch_daily_odisha_benchmarks, fetch_open_meteo_forecast, fetch_sldc_odisha_live
from analytics_engine import (
    auto_optimize_der_settings,
    compute_bidirectional_protection_metrics,
    compute_btm_visibility,
    compute_hosting_capacity,
    compute_p2p_and_financial_impact,
    evaluate_prosumer_home,
    generate_tpcodl_dispatch_log,
    simulate_1min_cloud_ramp,
)
from grid_engine import detect_physics_residual_anomalies, simulate_feeder_and_mitigation, solve_6bus_lindistflow
from derms_controller import (
    DERMSAuditLog,
    VirtualGridDeviceBus,
    evaluate_preventive_control,
    execute_derms_command,
)
from schemes_and_ai import SCHEMES_CATALOG, ask_suryagrid_ai, fetch_daily_govt_scheme_updates
from solar_model import train_xgboost_on_real_bhubaneswar_data

def _render_html_frame(html_code: str, height: int = 1) -> None:
    """Use st.iframe on modern Streamlit (positive height required) with safe fallback."""
    if hasattr(st, "iframe"):
        st.iframe(html_code, height=max(1, int(height)))
    else:
        components.html(html_code, height=height)


st.set_page_config(
    page_title="SuryaGrid Bhubaneswar — Solar & Feeder Operations",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Defaults (Theme lives inside the top-right '⋮' menu popover)
# ---------------------------------------------------------------------------
if "cloud_drop_preset" not in st.session_state:
    st.session_state.cloud_drop_preset = 0
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "auth_token" not in st.session_state:
    st.session_state.auth_token = ""
if "guest_mode" not in st.session_state:
    st.session_state.guest_mode = True
if "derms_bus" not in st.session_state:
    st.session_state.derms_bus = VirtualGridDeviceBus()
if "derms_audit" not in st.session_state:
    st.session_state.derms_audit = DERMSAuditLog()
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "Sign In"
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview & Map"
if "citizen_subtab" not in st.session_state:
    st.session_state.citizen_subtab = "Home Checker"
if "pitch_mode" not in st.session_state:
    st.session_state.pitch_mode = False
def _set_page(p: str):
    st.session_state.active_page = p

def _set_citizen_subtab(tab: str):
    st.session_state.citizen_subtab = tab

def _open_login():
    st.session_state.guest_mode = False

def _set_auth_mode(mode: str):
    st.session_state.auth_mode = mode

CLUSTER_WIDGET_KEYS = ("sidebar_cluster_select", "homepage_cluster_dropdown")

def _sync_cluster_from(widget_key: str):
    val = st.session_state.get(widget_key)
    if val in CLUSTERS:
        st.session_state.active_cluster = val
        for wk in CLUSTER_WIDGET_KEYS:
            if wk != widget_key:
                st.session_state[wk] = val

if "active_cluster" not in st.session_state:
    st.session_state.active_cluster = list(CLUSTERS.keys())[1]
for _wk in CLUSTER_WIDGET_KEYS:
    st.session_state[_wk] = st.session_state.active_cluster
if "der_bess_en" not in st.session_state:
    st.session_state.der_bess_en = True
if "der_bess_kwh" not in st.session_state:
    st.session_state.der_bess_kwh = 180
if "der_vv_en" not in st.session_state:
    st.session_state.der_vv_en = True
if "der_cap_pct" not in st.session_state:
    st.session_state.der_cap_pct = 75
if "der_dr_en" not in st.session_state:
    st.session_state.der_dr_en = True
if "der_p2p_en" not in st.session_state:
    st.session_state.der_p2p_en = True
if "opt_banner" not in st.session_state:
    st.session_state.opt_banner = ""
if "ai_chat" not in st.session_state:
    st.session_state.ai_chat = [
        {"role": "assistant", "text": "Namaste! Main SuryaGrid AI hoon. Mujhse Bhubaneswar rooftop solar subsidy, voltage regulation, Kalbaisakhi storm resilience, ya India/Odisha govt schemes ke baare mein kuch bhi puchiye!"}
    ]
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Light"
if "custom_base" not in st.session_state:
    st.session_state.custom_base = "Dark Glass"
if "custom_accent" not in st.session_state:
    st.session_state.custom_accent = "#7C3AED"
if "custom_solar" not in st.session_state:
    st.session_state.custom_solar = "#F59E0B"
if "custom_bg" not in st.session_state:
    st.session_state.custom_bg = "#0F172A"

theme_mode = st.session_state.theme_mode

if theme_mode == "Light":
    # Exact UI & Design Palette from uploaded Solar Forecast System (Botanical Sage-Emerald Frosted Glass)
    T = {
        "scheme": "light",
        "is_dark": False,
        "map_style": "open-street-map",
        "map_text": "#263e31",
        "bg_mesh": "linear-gradient(155deg, #c8e5eb 0%, #e4efe2 42%, #f5e6b9 100%)",
        "sidebar_bg": "rgba(255, 255, 252, 0.84)",
        "glass_bg": "rgba(255, 255, 250, 0.86)",
        "glass_strong": "rgba(255, 255, 252, 0.94)",
        "input_bg": "rgba(255, 255, 255, 0.92)",
        "dropdown_bg": "#FFFFFF",
        "dropdown_hover": "#f0f5f1",
        "glass_border": "rgba(229, 234, 228, 0.95)",
        "card_border": "#e5eae4",
        "text_primary": "#1b3328",
        "text_secondary": "#435e51",
        "text_muted": "#667d70",
        "accent": "#2f6f4e",
        "accent_soft": "#e6f2eb",
        "solar": "#c87d28",
        "solar_light": "#dfa14a",
        "load": "#2b8a78",
        "danger": "#c94a3d",
        "chart_grid": "rgba(38, 62, 49, 0.08)",
        "hover_shadow": "rgba(73, 106, 76, 0.14)",
        "table_head": "rgba(248, 250, 246, 0.92)",
        "table_row_hover": "#f5f9f3",
    }
elif theme_mode == "Dark":
    T = {
        "scheme": "dark",
        "is_dark": True,
        "map_style": "carto-darkmatter",
        "map_text": "#F8FAFC",
        "bg_mesh": (
            "radial-gradient(at 12% 10%, rgba(45, 212, 191, 0.18) 0px, transparent 45%),"
            "radial-gradient(at 88% 12%, rgba(251, 191, 36, 0.13) 0px, transparent 42%),"
            "radial-gradient(at 50% 95%, rgba(56, 189, 248, 0.14) 0px, transparent 50%),"
            "#0B1120"
        ),
        "sidebar_bg": "rgba(15, 23, 42, 0.94)",
        "glass_bg": "rgba(15, 23, 42, 0.88)",
        "glass_strong": "rgba(15, 23, 42, 0.95)",
        "input_bg": "#1E293B",
        "dropdown_bg": "#0F172A",
        "dropdown_hover": "#1E293B",
        "glass_border": "rgba(148, 163, 184, 0.28)",
        "card_border": "rgba(148, 163, 184, 0.22)",
        "text_primary": "#F8FAFC",
        "text_secondary": "#E2E8F0",
        "text_muted": "#94A3B8",
        "accent": "#14B8A6",
        "accent_soft": "rgba(20, 184, 166, 0.20)",
        "solar": "#FB923C",
        "solar_light": "#FBBF24",
        "load": "#60A5FA",
        "danger": "#FB7185",
        "chart_grid": "rgba(148, 163, 184, 0.14)",
        "hover_shadow": "rgba(45, 212, 191, 0.28)",
        "table_head": "rgba(15, 23, 42, 0.65)",
        "table_row_hover": "rgba(20, 184, 166, 0.14)",
    }
else:  # Custom Mode (controlled from the '⋮' menu)
    c_base = st.session_state.custom_base
    c_accent = st.session_state.custom_accent
    c_solar = st.session_state.custom_solar
    c_bg = st.session_state.custom_bg
    is_dark = c_base == "Dark Glass"
    T = {
        "scheme": "dark" if is_dark else "light",
        "is_dark": is_dark,
        "map_style": "carto-darkmatter" if is_dark else "open-street-map",
        "map_text": "#F8FAFC" if is_dark else "#0F172A",
        "bg_mesh": (
            f"radial-gradient(at 12% 10%, {c_accent}38 0px, transparent 48%),"
            f"radial-gradient(at 88% 15%, {c_solar}30 0px, transparent 45%),"
            f"{c_bg}"
        ),
        "sidebar_bg": "rgba(15, 23, 42, 0.94)" if is_dark else "rgba(255, 255, 255, 0.88)",
        "glass_bg": "rgba(15, 23, 42, 0.88)" if is_dark else "rgba(255, 255, 255, 0.90)",
        "glass_strong": "rgba(15, 23, 42, 0.95)" if is_dark else "rgba(255, 255, 255, 0.96)",
        "input_bg": "#1E293B" if is_dark else "#FFFFFF",
        "dropdown_bg": "#0F172A" if is_dark else "#FFFFFF",
        "dropdown_hover": "#1E293B" if is_dark else "#F1F5F9",
        "glass_border": f"{c_accent}66",
        "card_border": "rgba(148, 163, 184, 0.24)" if is_dark else "rgba(15, 23, 42, 0.10)",
        "text_primary": "#F8FAFC" if is_dark else "#0F172A",
        "text_secondary": "#E2E8F0" if is_dark else "#334155",
        "text_muted": "#94A3B8" if is_dark else "#64748B",
        "accent": c_accent,
        "accent_soft": f"{c_accent}28",
        "solar": c_solar,
        "solar_light": c_solar,
        "load": "#38BDF8" if is_dark else "#2563EB",
        "danger": "#FB7185" if is_dark else "#E11D48",
        "chart_grid": "rgba(148, 163, 184, 0.14)" if is_dark else "rgba(15, 23, 42, 0.08)",
        "hover_shadow": f"{c_accent}44",
        "table_head": "rgba(15, 23, 42, 0.65)" if is_dark else "rgba(15, 23, 42, 0.05)",
        "table_row_hover": f"{c_accent}22",
    }

# ---------------------------------------------------------------------------
# Inject Dynamic Glassmorphism, Theme-Synced Selectbox, Glass Table & Nav CSS
# ---------------------------------------------------------------------------
st.markdown(
    f"""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
    color-scheme: {T['scheme']};
    --background-color: {T['input_bg']};
    --secondary-background-color: {T['input_bg']};
    --text-color: {T['text_primary']};
    --primary-color: {T['accent']};
}}

.stApp, [data-testid="stAppViewContainer"] {{
    background: transparent !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: {T['text_primary']} !important;
}}
[data-testid="stMain"], .main {{
    position: relative;
    z-index: 2;
}}

/* Animated Fullscreen Background Scene (Sunny City / Full Moon Night City + Breeze) */
.scene-bg-layer {{
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
}}
.scene-bg-layer svg {{
    width: 100%;
    height: 100%;
    display: block;
}}
@keyframes drift-cloud-slow {{
    0% {{ transform: translateX(-180px); }}
    100% {{ transform: translateX(1620px); }}
}}
@keyframes drift-cloud-med {{
    0% {{ transform: translateX(-240px); }}
    100% {{ transform: translateX(1620px); }}
}}
@keyframes breeze-flow {{
    0% {{ stroke-dashoffset: 480; opacity: 0.15; }}
    50% {{ opacity: 0.55; }}
    100% {{ stroke-dashoffset: -480; opacity: 0.15; }}
}}
@keyframes sun-pulse {{
    0%, 100% {{ transform: scale(1); opacity: 0.88; }}
    50% {{ transform: scale(1.07); opacity: 1; }}
}}
@keyframes moon-glow {{
    0%, 100% {{ transform: scale(1); opacity: 0.9; }}
    50% {{ transform: scale(1.05); opacity: 1; }}
}}
@keyframes star-twinkle {{
    0%, 100% {{ opacity: 0.25; }}
    50% {{ opacity: 0.95; }}
}}
.cloud-slow {{ animation: drift-cloud-slow 46s linear infinite; }}
.cloud-med {{ animation: drift-cloud-med 32s linear infinite; }}
.cloud-fast {{ animation: drift-cloud-med 24s linear infinite; }}
.breeze-line {{
    fill: none;
    stroke-linecap: round;
    stroke-dasharray: 160 320;
    animation: breeze-flow 7s linear infinite;
}}
.breeze-line-2 {{
    fill: none;
    stroke-linecap: round;
    stroke-dasharray: 130 350;
    animation: breeze-flow 9.5s linear infinite;
    animation-delay: -3s;
}}
.breeze-line-3 {{
    fill: none;
    stroke-linecap: round;
    stroke-dasharray: 110 370;
    animation: breeze-flow 11.5s linear infinite;
    animation-delay: -6s;
}}
.sun-orb {{ transform-origin: 1220px 150px; animation: sun-pulse 6s ease-in-out infinite; }}
.moon-orb {{ transform-origin: 1220px 150px; animation: moon-glow 7s ease-in-out infinite; }}
.star-a {{ animation: star-twinkle 3.2s ease-in-out infinite; }}
.star-b {{ animation: star-twinkle 4.5s ease-in-out infinite; animation-delay: -1.6s; }}
.star-c {{ animation: star-twinkle 2.6s ease-in-out infinite; animation-delay: -0.9s; }}
@keyframes rain-fall {{
    0% {{ transform: translate(0px, -90px); opacity: 0; }}
    15% {{ opacity: 0.72; }}
    85% {{ opacity: 0.72; }}
    100% {{ transform: translate(-110px, 920px); opacity: 0; }}
}}
@keyframes lightning-flash {{
    0%, 84%, 100% {{ opacity: 0; }}
    86% {{ opacity: 0.95; }}
    88% {{ opacity: 0.15; }}
    90% {{ opacity: 0.85; }}
    93% {{ opacity: 0; }}
}}
@keyframes storm-sky-flash {{
    0%, 84%, 100% {{ opacity: 0; }}
    86% {{ opacity: 0.28; }}
    90% {{ opacity: 0.22; }}
    94% {{ opacity: 0; }}
}}
.rain-layer-1 {{ animation: rain-fall 1.05s linear infinite; }}
.rain-layer-2 {{ animation: rain-fall 0.82s linear infinite; animation-delay: -0.45s; }}
.rain-layer-3 {{ animation: rain-fall 1.25s linear infinite; animation-delay: -0.75s; }}
.lightning-bolt {{ animation: lightning-flash 5.2s ease-in-out infinite; }}
.lightning-bolt-2 {{ animation: lightning-flash 7.1s ease-in-out infinite; animation-delay: -2.8s; }}
.storm-flash-overlay {{ animation: storm-sky-flash 5.2s ease-in-out infinite; }}
@keyframes leaf-fly-1 {{
    0% {{ transform: translate(-80px, 140px) rotate(0deg); opacity: 0; }}
    12% {{ opacity: 0.85; }}
    45% {{ transform: translate(520px, 240px) rotate(165deg); }}
    85% {{ opacity: 0.80; }}
    100% {{ transform: translate(1540px, 310px) rotate(430deg); opacity: 0; }}
}}
@keyframes leaf-fly-2 {{
    0% {{ transform: translate(-110px, 410px) rotate(30deg); opacity: 0; }}
    12% {{ opacity: 0.80; }}
    50% {{ transform: translate(620px, 320px) rotate(-180deg); }}
    88% {{ opacity: 0.78; }}
    100% {{ transform: translate(1560px, 450px) rotate(-420deg); opacity: 0; }}
}}
@keyframes sun-ray-spin {{ 0% {{ transform: rotate(0deg); }} 100% {{ transform: rotate(360deg); }} }}
@keyframes shooting-star {{ 0%, 78%, 100% {{ transform: translate(0, 0); opacity: 0; }} 80% {{ opacity: 0.95; }} 88% {{ transform: translate(-260px, 130px); opacity: 0; }} }}
.leaf-a {{ animation: leaf-fly-1 14s ease-in-out infinite; }}
.leaf-b {{ animation: leaf-fly-2 17.5s ease-in-out infinite; animation-delay: -5.5s; }}
.leaf-c {{ animation: leaf-fly-1 18.5s ease-in-out infinite; animation-delay: -10.5s; }}
.leaf-d {{ animation: leaf-fly-2 15s ease-in-out infinite; animation-delay: -2.5s; }}
.sun-rays {{ transform-origin: 1220px 150px; animation: sun-ray-spin 58s linear infinite; }}
.shoot-star {{ animation: shooting-star 9.5s ease-out infinite; }}

html, body, [class*="css"] {{
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: {T['text_primary']};
}}

.block-container {{
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}}

#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header[data-testid="stHeader"] {{
    background: transparent !important;
}}

/* Sidebar Glass */
html body .stApp section[data-testid="stSidebar"] {{
    background: {T['sidebar_bg']} !important;
    backdrop-filter: blur(18px) saturate(160%);
    -webkit-backdrop-filter: blur(18px) saturate(160%);
    border-right: 1px solid {T['card_border']};
}}
html body .stApp section[data-testid="stSidebar"] h1,
html body .stApp section[data-testid="stSidebar"] h2,
html body .stApp section[data-testid="stSidebar"] h3,
html body .stApp section[data-testid="stSidebar"] h4,
html body .stApp section[data-testid="stSidebar"] p,
html body .stApp section[data-testid="stSidebar"] label,
html body .stApp section[data-testid="stSidebar"] span,
html body .stApp section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {{
    color: {T['text_primary']} !important;
}}

/* Selectbox Theme Sync */
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] > div > div,
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] div[role="combobox"],
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] input {{
    background-color: {T['input_bg']} !important;
    background: {T['input_bg']} !important;
    color: {T['text_primary']} !important;
    -webkit-text-fill-color: {T['text_primary']} !important;
}}
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
    border: 1px solid {T['glass_border']} !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {{
    border-color: {T['accent']} !important;
    box-shadow: 0 0 0 2px {T['accent_soft']} !important;
}}
html body .stApp section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{
    fill: {T['text_primary']} !important;
    color: {T['text_primary']} !important;
}}

/* Three-dots ('⋮') Theme Popover Styling */
html body .stApp div[data-testid="stPopover"] > button {{
    background: {T['glass_bg']} !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid {T['glass_border']} !important;
    color: {T['text_primary']} !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    font-size: 22px !important;
    padding: 0.32rem 0.65rem !important;
    transition: all 0.22s ease !important;
}}
html body .stApp div[data-testid="stPopover"] > button:hover {{
    background: {T['accent_soft']} !important;
    border-color: {T['accent']} !important;
    color: {T['accent']} !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 18px {T['hover_shadow']} !important;
}}
html body div[data-testid="stPopoverBody"] {{
    background: {T['dropdown_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 16px !important;
    box-shadow: 0 14px 40px rgba(0, 0, 0, 0.28) !important;
}}
html body div[data-testid="stPopoverBody"] * {{
    color: {T['text_primary']} !important;
}}

/* Dropdown menu popover */
html body div[data-baseweb="popover"],
html body div[data-baseweb="popover"] > div,
html body ul[role="listbox"],
html body ul[data-testid="stSelectboxVirtualDropdown"] {{
    background-color: {T['dropdown_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 12px !important;
}}
html body li[role="option"],
html body li[role="option"] * {{
    background-color: {T['dropdown_bg']} !important;
    color: {T['text_primary']} !important;
}}
html body li[role="option"]:hover,
html body li[role="option"]:hover *,
html body li[role="option"][aria-selected="true"],
html body li[role="option"][aria-selected="true"] * {{
    background-color: {T['dropdown_hover']} !important;
    color: {T['accent']} !important;
}}

/* Global Glass Navigation & Action Buttons */
html body .stApp button[data-testid="stBaseButton-secondary"],
html body .stApp .stButton > button {{
    background: {T['glass_bg']} !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid {T['glass_border']} !important;
    color: {T['text_primary']} !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.48rem 0.7rem !important;
    transition: all 0.22s ease !important;
}}
html body .stApp button[data-testid="stBaseButton-secondary"] p,
html body .stApp .stButton > button p {{
    color: {T['text_primary']} !important;
    font-weight: 600 !important;
    font-size: 16.2px !important;
}}
html body .stApp button[data-testid="stBaseButton-secondary"]:hover,
html body .stApp .stButton > button:hover {{
    background: {T['accent_soft']} !important;
    border-color: {T['accent']} !important;
    color: {T['accent']} !important;
    transform: translateY(-2px);
    box-shadow: 0 6px 18px {T['hover_shadow']} !important;
}}
html body .stApp button[data-testid="stBaseButton-secondary"]:hover p,
html body .stApp .stButton > button:hover p {{
    color: {T['accent']} !important;
}}

html body .stApp button[data-testid="stBaseButton-primary"] {{
    background: {T['accent']} !important;
    border: 1px solid {T['accent']} !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    padding: 0.48rem 0.7rem !important;
    box-shadow: 0 6px 20px {T['hover_shadow']} !important;
    transition: all 0.22s ease !important;
}}
html body .stApp button[data-testid="stBaseButton-primary"] p {{
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 16.2px !important;
}}
html body .stApp button[data-testid="stBaseButton-primary"]:hover {{
    transform: translateY(-2px);
    filter: brightness(1.06);
}}

/* Markdown Tables & Links */
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th {{
    color: {T['text_primary']} !important;
}}
.stMarkdown a {{
    color: {T['accent']} !important;
}}

/* Standalone Website Brand Masthead (Home Page) */
.site-brand-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    background: {T['glass_bg']};
    backdrop-filter: blur(20px) saturate(180%);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid {T['glass_border']};
    border-radius: 22px;
    padding: 20px 28px;
    margin: 14px 0 16px 0;
    box-shadow: 0 10px 34px rgba(0, 0, 0, 0.08);
    transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
}}
.site-brand-bar:hover {{
    transform: translateY(-2px);
    border-color: {T['accent']};
    box-shadow: 0 14px 38px {T['hover_shadow']};
}}
.brand-left {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
.brand-logo-box {{
    width: 52px;
    height: 52px;
    border-radius: 15px;
    background: linear-gradient(135deg, {T['accent']}, {T['solar']});
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 18px {T['hover_shadow']};
    flex-shrink: 0;
}}
.site-brand-name {{
    font-size: 40.1px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: {T['text_primary']} !important;
    margin: 0;
}}
.site-brand-name span {{
    color: {T['accent']} !important;
}}
.site-brand-tagline {{
    font-size: 16.2px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: {T['text_muted']} !important;
    margin-top: 3px;
}}

/* Glass Hero Banner (Home Page) */
.hero-card {{
    background: {T['glass_bg']};
    backdrop-filter: blur(18px) saturate(170%);
    -webkit-backdrop-filter: blur(18px) saturate(170%);
    border: 1px solid {T['glass_border']};
    border-radius: 22px;
    padding: 28px 32px;
    margin: 14px 0 20px 0;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.08);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}}
.hero-card:hover {{
    transform: translateY(-2px);
    border-color: {T['accent']};
    box-shadow: 0 14px 38px {T['hover_shadow']};
}}
.hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 10px;
}}
.brand-eyebrow {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {T['accent']} !important;
}}
.live-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: {T['accent_soft']};
    color: {T['accent']} !important;
    border: 1px solid {T['accent']}55;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 15px;
    font-weight: 600;
}}
.live-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: {T['accent']};
    animation: pulse-dot 1.8s infinite;
}}
@keyframes pulse-dot {{
    0% {{ box-shadow: 0 0 0 0 {T['accent']}99; }}
    70% {{ box-shadow: 0 0 0 8px transparent; }}
    100% {{ box-shadow: 0 0 0 0 transparent; }}
}}
.hero-title {{
    font-size: 37.8px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: {T['text_primary']} !important;
    margin: 0 0 8px 0;
    line-height: 1.18;
}}
.hero-sub {{
    font-size: 18.3px;
    color: {T['text_secondary']} !important;
    margin: 0;
}}
.meta-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 16px;
}}
.meta-chip {{
    background: {T['glass_strong']};
    border: 1px solid {T['card_border']};
    border-radius: 10px;
    padding: 6px 13px;
    font-size: 15.6px;
    color: {T['text_secondary']} !important;
    font-weight: 500;
    transition: all 0.2s ease;
}}
.meta-chip:hover {{
    border-color: {T['accent']};
    transform: translateY(-2px);
}}
.meta-chip strong {{ color: {T['text_primary']} !important; }}

/* Big Spotlight Banner on Home Page */
.home-big-banner {{
    background: {T['glass_bg']};
    backdrop-filter: blur(18px) saturate(160%);
    -webkit-backdrop-filter: blur(18px) saturate(160%);
    border: 1px solid {T['glass_border']};
    border-left: 5px solid {T['accent']};
    border-radius: 18px;
    padding: 20px 26px;
    margin: 6px 0 18px 0;
    transition: all 0.24s ease;
}}
.home-big-banner:hover {{
    transform: translateY(-3px);
    border-color: {T['accent']};
    box-shadow: 0 12px 30px {T['hover_shadow']};
}}
.home-big-heading {{
    font-size: 35.4px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: {T['text_primary']} !important;
    margin: 0 0 4px 0;
    line-height: 1.2;
}}
.home-big-sub {{
    font-size: 17.5px;
    color: {T['text_secondary']} !important;
    margin: 0;
}}

/* Compact Sub-Page Header Bar */
.subpage-header {{
    background: {T['glass_bg']};
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid {T['glass_border']};
    border-left: 4px solid {T['accent']};
    border-radius: 16px;
    padding: 14px 20px;
    margin: 12px 0 18px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}}
.subpage-title {{
    font-size: 26.8px;
    font-weight: 800;
    color: {T['text_primary']} !important;
    margin: 0;
}}
.subpage-sub {{
    font-size: 16.2px;
    color: {T['text_secondary']} !important;
    margin: 2px 0 0 0;
}}

/* Glass SLDC Telemetry Strip */
.sldc-strip {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}}
.sldc-tile {{
    background: {T['glass_bg']};
    backdrop-filter: blur(14px) saturate(150%);
    -webkit-backdrop-filter: blur(14px) saturate(150%);
    border: 1px solid {T['card_border']};
    border-left: 3px solid {T['accent']};
    border-radius: 14px;
    padding: 13px 15px;
    transition: all 0.22s ease;
}}
.sldc-tile:hover {{
    transform: translateY(-4px);
    background: {T['glass_strong']};
    border-color: {T['accent']};
    box-shadow: 0 10px 24px {T['hover_shadow']};
}}
.sldc-label {{
    font-size: 13.8px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: {T['text_muted']} !important;
    margin-bottom: 4px;
}}
.sldc-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 23.2px;
    font-weight: 600;
    color: {T['text_primary']} !important;
}}

/* Glass KPI Cards */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 22px;
}}
.kpi-card {{
    background: {T['glass_bg']};
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    border: 1px solid {T['glass_border']};
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.06);
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease, background 0.22s ease;
}}
.kpi-card:hover {{
    transform: translateY(-5px) scale(1.01);
    background: {T['glass_strong']};
    border-color: {T['accent']};
    box-shadow: 0 14px 32px {T['hover_shadow']};
}}
.kpi-label {{
    font-size: 15px;
    font-weight: 600;
    color: {T['text_muted']} !important;
    margin-bottom: 6px;
}}
.kpi-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 29.5px;
    font-weight: 600;
    color: {T['text_primary']} !important;
    line-height: 1.15;
}}
.kpi-delta-good {{
    display: inline-block;
    margin-top: 9px;
    background: {T['accent_soft']};
    color: {T['accent']} !important;
    font-size: 15px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
}}
.kpi-delta-warn {{
    display: inline-block;
    margin-top: 9px;
    background: rgba(225, 29, 72, 0.16);
    color: {T['danger']} !important;
    font-size: 15px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
}}
.kpi-delta-neutral {{
    display: inline-block;
    margin-top: 9px;
    background: {T['card_border']};
    color: {T['text_secondary']} !important;
    font-size: 15px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
}}

/* Custom Glassmorphic Data Table (100% Theme Synced in Light, Dark & Custom!) */
.glass-table-wrap {{
    background: {T['glass_bg']};
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    border: 1px solid {T['glass_border']};
    border-radius: 18px;
    overflow: hidden;
    margin-top: 16px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.08);
}}
.glass-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 16.9px;
}}
.glass-table thead tr {{
    background: {T['table_head']};
}}
.glass-table th {{
    text-align: left;
    padding: 13px 16px;
    font-size: 14.4px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: {T['text_muted']} !important;
    border-bottom: 1px solid {T['card_border']};
}}
.glass-table td {{
    padding: 12px 16px;
    color: {T['text_primary']} !important;
    border-bottom: 1px solid {T['card_border']};
}}
.glass-table tbody tr {{
    transition: background 0.18s ease;
}}
.glass-table tbody tr:hover {{
    background: {T['table_row_hover']};
}}
.glass-table tbody tr:last-child td {{
    border-bottom: none;
}}
.gt-num {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}}
.status-pill {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 15px;
    font-weight: 600;
}}
.status-ok {{
    background: {T['accent_soft']};
    color: {T['accent']} !important;
}}
.status-warn {{
    background: rgba(245, 158, 11, 0.18);
    color: {T['solar_light']} !important;
}}
.status-crit {{
    background: rgba(225, 29, 72, 0.18);
    color: {T['danger']} !important;
}}

/* Official-Style Govt Scheme Banner Cards */
.scheme-card {{
    background: {T['glass_bg']};
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    border: 1px solid {T['glass_border']};
    border-radius: 18px;
    overflow: hidden;
    margin-bottom: 16px;
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}}
.scheme-card:hover {{
    transform: translateY(-4px);
    border-color: {T['accent']};
    box-shadow: 0 14px 32px {T['hover_shadow']};
}}
.scheme-banner {{
    padding: 16px 20px;
    color: #FFFFFF !important;
}}
.scheme-banner-tag {{
    font-size: 13.8px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    opacity: 0.9;
    color: #FFFFFF !important;
}}
.scheme-banner-title {{
    font-size: 22px;
    font-weight: 800;
    margin: 4px 0 2px 0;
    color: #FFFFFF !important;
}}
.scheme-banner-outlay {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 15px;
    opacity: 0.95;
    color: #FEF08A !important;
}}
.scheme-body {{
    padding: 14px 20px 16px 20px;
    font-size: 16.2px;
    color: {T['text_secondary']} !important;
}}
.scheme-body strong {{ color: {T['text_primary']} !important; }}
.scheme-link {{
    display: inline-block;
    margin-top: 10px;
    padding: 6px 14px;
    border-radius: 10px;
    background: {T['accent_soft']};
    color: {T['accent']} !important;
    font-weight: 700;
    font-size: 15.6px;
    text-decoration: none;
}}

/* Home Module Overview Cards */
.module-card {{
    background: {T['glass_bg']};
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid {T['glass_border']};
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 10px;
    min-height: 112px;
    transition: all 0.22s ease;
}}
.module-card:hover {{
    transform: translateY(-3px);
    border-color: {T['accent']};
    box-shadow: 0 10px 26px {T['hover_shadow']};
}}
.module-tag {{
    font-size: 13.8px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {T['accent']} !important;
    margin-bottom: 4px;
}}
.module-name {{
    font-size: 19.5px;
    font-weight: 700;
    color: {T['text_primary']} !important;
    margin-bottom: 4px;
}}
.module-desc {{
    font-size: 15.6px;
    color: {T['text_secondary']} !important;
    line-height: 1.4;
}}

/* 2-Day Future Outlook Glass Cards */
.forecast-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 18px;
}}
.forecast-card {{
    background: {T['glass_bg']};
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    border: 1px solid {T['glass_border']};
    border-radius: 18px;
    padding: 18px 22px;
    transition: all 0.22s ease;
}}
.forecast-card:hover {{
    transform: translateY(-4px);
    background: {T['glass_strong']};
    border-color: {T['solar']};
    box-shadow: 0 12px 28px {T['hover_shadow']};
}}
.forecast-day {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {T['solar']} !important;
    margin-bottom: 4px;
}}
.forecast-headline {{
    font-size: 24.4px;
    font-weight: 700;
    color: {T['text_primary']} !important;
    margin-bottom: 10px;
}}
.forecast-metrics {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 10px;
}}
.fm-box {{
    background: {T['glass_strong']};
    border: 1px solid {T['card_border']};
    border-radius: 10px;
    padding: 8px 10px;
}}
.fm-label {{ font-size: 13.8px; color: {T['text_muted']} !important; }}
.fm-val {{ font-family: 'JetBrains Mono', monospace; font-size: 18.3px; font-weight: 600; color: {T['text_primary']} !important; }}
.forecast-advisory {{
    font-size: 15.6px;
    color: {T['text_secondary']} !important;
    background: {T['accent_soft']};
    border-left: 3px solid {T['accent']};
    padding: 8px 12px;
    border-radius: 8px;
}}
.forecast-advisory strong {{ color: {T['text_primary']} !important; }}

/* Plotly Glass Wrapper Hover */
div[data-testid="stPlotlyChart"] {{
    background: {T['glass_bg']};
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid {T['glass_border']};
    border-radius: 18px;
    padding: 10px 12px;
    transition: border-color 0.22s ease, box-shadow 0.22s ease;
}}
div[data-testid="stPlotlyChart"]:hover {{
    border-color: {T['accent']};
    box-shadow: 0 10px 26px {T['hover_shadow']};
}}

.section-title {{
    font-size: 20.7px;
    font-weight: 700;
    color: {T['text_primary']} !important;
    margin: 12px 0 4px 0;
}}
.section-desc {{
    font-size: 16.2px;
    color: {T['text_secondary']} !important;
    margin: 0 0 12px 0;
}}

@media (max-width: 900px) {{
    .sldc-strip, .kpi-grid, .forecast-grid {{ grid-template-columns: repeat(1, minmax(0, 1fr)); }}
}}

/* Global Proportional Typography Scale-Up (Readable on Laptop & Projector) */
html, body, .stApp {{
    font-size: 16.5px !important;
}}
.stMarkdown p, .stMarkdown li, .stAlert p {{
    font-size: 15.5px !important;
    line-height: 1.55 !important;
}}
.stCaption, [data-testid="stCaptionContainer"] p {{
    font-size: 14px !important;
}}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] .stMarkdown {{
    font-size: 15px !important;
}}
section[data-testid="stSidebar"] h3 {{
    font-size: 18px !important;
}}
div[data-testid="stButton"] button p {{
    font-size: 15px !important;
    font-weight: 700 !important;
}}
.stSelectbox label, .stSlider label, .stNumberInput label, .stTextInput label, .stRadio label {{
    font-size: 15px !important;
}}
.stExpander summary p {{
    font-size: 16px !important;
    font-weight: 700 !important;
}}


/* Generous Block-by-Block Card Spacing & Elevated Glass Clarity */
[data-testid="stMain"], .main {{
    overflow-x: hidden !important;
}}
.block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 100% !important;
    width: 100% !important;
    padding-left: 14px !important;
    padding-right: 14px !important;
    padding-top: 0.65rem !important;
    padding-bottom: 3rem !important;
}}
div[data-testid="stVerticalBlock"] {{
    gap: 1.15rem !important;
}}
div[data-testid="stHorizontalBlock"] {{
    gap: 1.35rem !important;
}}
.brand-masthead {{
    margin-left: -14px !important;
    margin-right: -14px !important;
    width: calc(100% + 28px) !important;
    max-width: none !important;
    border-radius: 0px !important;
    border-left: none !important;
    border-right: none !important;
    padding: 20px 28px !important;
    margin-top: -0.65rem !important;
    margin-bottom: 22px !important;
    background: {T['glass_strong']} !important;
}}
.hero-card, .subpage-header, .home-big-banner {{
    margin-top: 16px !important;
    margin-bottom: 24px !important;
    padding: 24px 28px !important;
    background: {T['glass_bg']} !important;
}}
.sldc-strip {{
    gap: 16px !important;
    margin: 18px 0 26px 0 !important;
    padding: 18px 20px !important;
    background: {T['glass_bg']} !important;
}}
.kpi-grid {{
    gap: 20px !important;
    margin: 18px 0 28px 0 !important;
}}
.kpi-card {{
    padding: 20px 22px !important;
    margin-bottom: 16px !important;
    background: {T['glass_bg']} !important;
}}
.module-card {{
    padding: 22px 24px !important;
    margin-bottom: 14px !important;
    background: {T['glass_bg']} !important;
}}
.section-title {{
    margin-top: 32px !important;
    margin-bottom: 10px !important;
}}
.section-desc {{
    margin-bottom: 18px !important;
}}
.glass-table-wrap {{
    margin: 16px 0 28px 0 !important;
    padding: 12px !important;
    background: {T['glass_bg']} !important;
}}
div[data-testid="stPlotlyChart"] {{
    background: {T['glass_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 18px !important;
    padding: 14px 16px !important;
    margin: 12px 0 24px 0 !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
}}


/* =========================================================================
   EXACT UPLOADED SOLAR FORECAST SYSTEM UI, DESIGN & WEATHER BACKGROUND CSS
   ========================================================================= */
.weather-scene {{
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
    background: linear-gradient(155deg, #c8e5eb 0%, #e4efe2 42%, #f5e6b9 100%);
    transition: background 1.2s ease;
}}
.weather-scene.scene-rain {{
    background: linear-gradient(145deg, #162b41, #334859 49%, #627584) !important;
}}
.weather-scene .sky-glow {{
    position: absolute;
    width: 570px;
    height: 570px;
    right: -80px;
    top: -170px;
    border-radius: 50%;
    background: radial-gradient(circle, #fffde6 0 12%, #fff5bc99 19%, #fff2ad33 46%, transparent 70%);
}}
.weather-scene .sky-glow::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: conic-gradient(
        from 0deg,
        transparent 0deg, #fff8cf40 15deg, transparent 30deg,
        #fff8cf40 50deg, transparent 65deg, #fff8cf40 90deg,
        transparent 110deg, #fff8cf40 135deg, transparent 160deg,
        #fff8cf40 190deg, transparent 220deg
    );
    border-radius: 50%;
    animation: sun-turn 100s linear infinite;
}}
.weather-scene.scene-rain .sky-glow {{
    background: radial-gradient(circle, #b1c9de25, transparent 65%);
}}
.weather-scene.scene-rain .sky-glow::after {{
    display: none;
}}
.weather-scene .sky-cloud {{
    position: absolute;
    width: 450px;
    height: 130px;
    border-radius: 50%;
    filter: blur(27px);
    background: #ffffff70;
    animation: cloud-drift 32s ease-in-out infinite alternate;
}}
.weather-scene .cloud-one {{ top: 13%; left: 13%; }}
.weather-scene .cloud-two {{ top: 39%; right: -8%; width: 600px; opacity: 0.6; animation-delay: -15s; }}
.weather-scene .cloud-three {{ top: 3%; right: 22%; width: 300px; opacity: 0.4; animation-delay: -8s; }}
.weather-scene.scene-rain .sky-cloud {{
    background: #121f32;
    opacity: 0.55;
    height: 240px;
    width: 80%;
    filter: blur(40px);
}}
.weather-scene.scene-rain .cloud-one {{ top: -80px; left: -10%; }}
.weather-scene.scene-rain .cloud-two {{ top: 20px; right: -20%; }}
.weather-scene.scene-rain .cloud-three {{ top: 28%; right: 10%; opacity: 0.22; }}
.weather-scene .landscape {{
    position: absolute;
    bottom: 0;
    left: 0;
    width: 100%;
    height: 45%;
    color: #779d7b;
}}
.weather-scene.scene-rain .landscape {{
    color: #101f30;
    height: 48%;
}}
.weather-scene .breeze-lines {{
    position: absolute;
    inset: 0;
    overflow: hidden;
}}
.weather-scene .breeze-lines i {{
    position: absolute;
    left: -30%;
    top: 23%;
    width: 280px;
    height: 60px;
    border-top: 1px solid #ffffff90;
    border-radius: 50%;
    animation: breeze-flow 15s linear infinite;
}}
.weather-scene .breeze-lines i:nth-child(2) {{ top: 49%; width: 170px; animation-delay: -6s; }}
.weather-scene .breeze-lines i:nth-child(3) {{ top: 73%; width: 340px; animation-delay: -11s; }}
.weather-scene .breeze-lines i:nth-child(4) {{ top: 87%; width: 190px; animation-delay: -3s; }}
.weather-scene .leaf-track {{
    position: absolute;
    top: calc(8% + var(--i) * 7%);
    left: -5%;
    animation: leaf-drift calc(23s + var(--i) * 1.7s) linear infinite;
    animation-delay: calc(var(--i) * -4.7s);
    opacity: 0.65;
}}
.weather-scene .leaf-track svg {{
    width: calc(14px + var(--i) * 1.4px);
    height: 32px;
    animation: leaf-flutter 4s ease-in-out infinite alternate;
    animation-delay: calc(var(--i) * -0.7s);
}}
.weather-scene .rainfall {{
    position: absolute;
    inset: -25% -10%;
    transform: rotate(15deg);
}}
.weather-scene .rainfall i {{
    position: absolute;
    width: 1px;
    height: calc(30px + var(--i) * 0.5px);
    left: calc(var(--i) * 1.55%);
    top: -10%;
    background: linear-gradient(transparent, #d0e8ff85);
    animation: rain-fall calc(0.7s + (var(--i) / 100)) linear infinite;
    animation-delay: calc(var(--i) * -0.17s);
}}
.weather-scene .lightning-glow {{
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at 82% 0%, #d7e7ff80, transparent 75%);
    opacity: 0;
    animation: lightning-glow 15s infinite;
}}
.weather-scene .lightning-bolt {{
    position: absolute;
    right: 8%;
    top: 0;
    height: 65%;
    width: 230px;
    filter: drop-shadow(0 0 12px #b7ddff);
    opacity: 0;
    animation: lightning-bolt 15s infinite;
}}
.weather-scene .rain-mist {{
    position: absolute;
    bottom: -15%;
    inset-inline: 0;
    height: 40%;
    background: radial-gradient(ellipse, #b9cbd22e, transparent 70%);
    filter: blur(30px);
}}
@keyframes sun-turn {{ to {{ transform: rotate(360deg); }} }}
@keyframes cloud-drift {{ to {{ transform: translateX(100px); }} }}
@keyframes leaf-drift {{
    0% {{ transform: translate(0, -30px); }}
    50% {{ transform: translate(58vw, 70px); }}
    100% {{ transform: translate(115vw, 170px); }}
}}
@keyframes leaf-flutter {{
    from {{ transform: rotate(-40deg) rotateY(0); }}
    to {{ transform: rotate(80deg) rotateY(130deg); }}
}}
@keyframes breeze-flow {{
    from {{ transform: translateX(0); opacity: 0; }}
    20%, 75% {{ opacity: 0.6; }}
    to {{ transform: translateX(145vw); opacity: 0; }}
}}
@keyframes rain-fall {{ to {{ transform: translateY(180vh); }} }}
@keyframes lightning-glow {{
    0%, 68%, 74%, 100% {{ opacity: 0; }}
    70% {{ opacity: 0.6; }}
}}
@keyframes lightning-bolt {{
    0%, 68%, 73%, 100% {{ opacity: 0; }}
    69% {{ opacity: 0.8; }}
    71% {{ opacity: 0.1; }}
}}

/* Botanical Manrope Headings + Frosted Glass Surface Refinement */
.brand-title, .hero-title, .subpage-title, .home-big-heading, .section-title, .kpi-value, .module-name {{
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -0.025em !important;
}}
.brand-masthead {{
    background: rgba(255, 255, 252, 0.86) !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    border-bottom: 1px solid #e7ebe8 !important;
    box-shadow: 0 4px 20px rgba(73, 106, 76, 0.06) !important;
}}
.kpi-card, .module-card, .hero-card, .subpage-header, .home-big-banner, .sldc-strip, .glass-table-wrap, div[data-testid="stPlotlyChart"] {{
    border-radius: 10px !important;
    border: 1px solid {T['glass_border']} !important;
    box-shadow: 0 5px 24px rgba(73, 106, 76, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.82) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
}}
section[data-testid="stSidebar"] {{
    background: {T['sidebar_bg']} !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    border-right: 1px solid #e6eae7 !important;
}}
html body .stApp button[data-testid="stBaseButton-primary"] {{
    background: {T['accent']} !important;
    border-color: {T['accent']} !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}}
html body .stApp button[data-testid="stBaseButton-secondary"],
html body .stApp .stButton > button {{
    border-radius: 8px !important;
}}


/* Exact Full-Bleed Scrolling Top Masthead (.site-brand-bar) — 0px Top/Left/Right + Scrolls With Page */
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0px !important;
    min-height: 0px !important;
    overflow: visible !important;
    pointer-events: none !important;
    z-index: 1001 !important;
}}
header[data-testid="stHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
    position: fixed !important;
    top: auto !important;
    bottom: 20px !important;
    left: 16px !important;
    z-index: 1005 !important;
    background: rgba(255, 255, 252, 0.92) !important;
    border: 1px solid #d7e2d9 !important;
    border-radius: 8px !important;
}}
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"] {{
    display: none !important;
}}
section[data-testid="stSidebar"] {{
    z-index: 1006 !important;
}}
/* Take invisible style & background wrappers out of flex flow so .site-brand-bar starts at y=0px */
div[data-testid="stElementContainer"]:has(style),
div[data-testid="stElementContainer"]:has(.weather-scene) {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
    pointer-events: none !important;
}}
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) {{
    position: relative !important;
    width: calc(100% + 28px) !important;
    max-width: none !important;
    margin-top: 0px !important;
    margin-left: -14px !important;
    margin-right: -14px !important;
    margin-bottom: 14px !important;
    padding: 16px 28px 16px 28px !important;
    background: {T['glass_strong']} !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    border-bottom: 1px solid #dce4dd !important;
    box-shadow: 0 4px 20px rgba(73, 106, 76, 0.08) !important;
    box-sizing: border-box !important;
    align-items: center !important;
    gap: 14px !important;
}}
.site-brand-inner {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    width: 100%;
}}
.block-container,
[data-testid="stMainBlockContainer"] {{
    position: relative !important;
    max-width: 100% !important;
    width: 100% !important;
    padding-top: 0px !important;
    padding-left: 14px !important;
    padding-right: 14px !important;
    padding-bottom: 3rem !important;
}}
.site-brand-bar {{
    position: relative !important;
    width: calc(100% + 28px) !important;
    max-width: none !important;
    margin-top: 0px !important;
    margin-left: -14px !important;
    margin-right: -14px !important;
    margin-bottom: 14px !important;
    border-radius: 0px !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    border-bottom: 1px solid #dce4dd !important;
    padding: 18px 32px 18px 64px !important;
    background: {T['glass_strong']} !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    box-shadow: 0 4px 20px rgba(73, 106, 76, 0.08) !important;
    box-sizing: border-box !important;
}}
.site-brand-bar:hover {{
    transform: none !important;
}}


/* Distinct Section Heading Box above every data block */
.section-title {{
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-start !important;
    gap: 3px !important;
    background: {T['accent_soft']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-left: 5px solid {T['accent']} !important;
    border-radius: 10px !important;
    padding: 13px 20px !important;
    margin-top: 26px !important;
    margin-bottom: 14px !important;
    color: {T['text_primary']} !important;
    box-shadow: 0 3px 12px rgba(47, 111, 78, 0.06) !important;
    backdrop-filter: blur(14px) !important;
}}
.section-sub {{
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 400 !important;
    letter-spacing: 0 !important;
    color: {T['text_secondary']} !important;
    line-height: 1.45 !important;
}}
/* Unified Cluster Selector Bar (Title + Dropdown inside ONE single box) */
div[data-testid="stHorizontalBlock"]:has(.cluster-bar-title) {{
    background: {T['accent_soft']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-left: 5px solid {T['accent']} !important;
    border-radius: 10px !important;
    padding: 10px 18px !important;
    margin: 4px 0 14px 0 !important;
    box-shadow: 0 3px 12px rgba(47, 111, 78, 0.06) !important;
    backdrop-filter: blur(14px) !important;
    align-items: center !important;
}}
.cluster-bar-title {{
    font-family: 'Manrope', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: {T['text_primary']};
    line-height: 1.25;
}}
.cluster-bar-sub {{
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
    color: {T['text_secondary']};
    margin-top: 2px;
}}
/* Circular User Profile Avatar Button in Top Header (Logged-in users) */
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) div[data-testid="stColumn"]:last-child {{
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
}}
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) .user-circle-wrap + div button,
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) button[kind="primary"] {{
    transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}}
div[data-testid="stElementContainer"]:has(.user-circle-marker) + div[data-testid="stElementContainer"] button {{
    width: 48px !important;
    height: 48px !important;
    min-width: 48px !important;
    min-height: 48px !important;
    border-radius: 50% !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 4px 14px rgba(71, 124, 89, 0.30) !important;
    margin-left: auto !important;
}}
div[data-testid="stElementContainer"]:has(.user-circle-marker) {{
    height: 0px !important;
    margin: 0px !important;
    padding: 0px !important;
    overflow: hidden !important;
}}


/* Redesigned Botanical Citizen & AI Cards + Modern Chat Bubbles */
.cit-scheme-card {{
    background: {T['glass_bg']};
    border: 1px solid {T['glass_border']};
    border-top: 4px solid {T['accent']};
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 18px;
    box-shadow: 0 6px 22px rgba(73, 106, 76, 0.07);
    backdrop-filter: blur(18px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
.cit-scheme-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 10px 28px rgba(73, 106, 76, 0.13);
}}
.cit-scheme-pill {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    background: {T['accent_soft']};
    color: {T['accent']};
    margin-bottom: 8px;
}}
.cit-scheme-title {{
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    color: {T['text_primary']};
    margin-bottom: 6px;
}}
.cit-scheme-substrip {{
    background: rgba(234, 243, 236, 0.72);
    border: 1px solid {T['glass_border']};
    border-radius: 8px;
    padding: 10px 14px;
    margin: 10px 0 12px 0;
    font-size: 14px;
    font-weight: 700;
    color: {T['accent']};
}}
.cit-scheme-meta {{
    font-size: 14px;
    color: {T['text_secondary']};
    line-height: 1.55;
    margin-bottom: 6px;
}}
.cit-scheme-btn {{
    display: inline-block;
    margin-top: 10px;
    padding: 8px 16px;
    border-radius: 8px;
    background: {T['accent']};
    color: #FFFFFF !important;
    font-size: 13.5px;
    font-weight: 700;
    text-decoration: none !important;
}}
.ai-chat-shell {{
    background: {T['glass_bg']};
    border: 1px solid {T['glass_border']};
    border-radius: 14px;
    padding: 20px 22px;
    margin: 12px 0 18px 0;
    box-shadow: 0 6px 24px rgba(73, 106, 76, 0.07);
    backdrop-filter: blur(18px);
}}
.ai-msg-row {{
    display: flex;
    margin-bottom: 14px;
    gap: 12px;
    align-items: flex-start;
}}
.ai-msg-row.user {{
    justify-content: flex-end;
}}
.ai-avatar {{
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, {T['accent']}, {T['solar']});
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 13px;
    flex-shrink: 0;
}}
.ai-bubble-bot {{
    background: {T['glass_strong']};
    border: 1px solid {T['glass_border']};
    border-left: 4px solid {T['accent']};
    border-radius: 4px 14px 14px 14px;
    padding: 13px 16px;
    max-width: 82%;
    font-size: 15px;
    line-height: 1.6;
    color: {T['text_primary']};
}}
.ai-bubble-user {{
    background: {T['accent']};
    color: #FFFFFF;
    border-radius: 14px 4px 14px 14px;
    padding: 12px 16px;
    max-width: 78%;
    font-size: 15px;
    line-height: 1.55;
    font-weight: 500;
    box-shadow: 0 4px 14px rgba(71, 124, 89, 0.22);
}}


/* Instant Clean Page Transitions (No Faded Ghost Elements While Loading) */
[data-stale="true"] {{
    opacity: 1 !important;
    transition: none !important;
}}
[data-testid="stStatusWidget"] {{
    display: none !important;
}}

/* Crisp Full-Visibility Plotly Charts (Zero Blank Space & Zero Scrollbars) */
div[data-testid="stPlotlyChart"] {{
    background: {T['glass_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 12px !important;
    padding: 0px !important;
    margin: 10px 0 22px 0 !important;
    overflow: hidden !important;
    box-shadow: 0 5px 22px rgba(47, 111, 78, 0.07) !important;
    backdrop-filter: blur(18px) !important;
}}
div[data-testid="stPlotlyChart"] > div {{
    overflow: hidden !important;
}}


/* Institutional Utility-Grade Spacing & Typography Rhythm */
div[data-testid="stVerticalBlock"] {{
    gap: 1.35rem !important;
}}
div[data-testid="stHorizontalBlock"] {{
    gap: 1.5rem !important;
}}
.kpi-card {{
    padding: 22px 24px !important;
    line-height: 1.45 !important;
}}
.hero-card, .subpage-header, .home-big-banner {{
    padding: 26px 30px !important;
}}
.data-source-strip {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: {T['glass_bg']};
    border: 1px solid {T['glass_border']};
    border-radius: 10px;
    padding: 12px 18px;
    margin: 8px 0 18px 0;
    font-size: 13.5px;
    color: {T['text_secondary']};
    backdrop-filter: blur(16px);
}}
.data-source-strip strong {{
    color: {T['text_primary']};
}}


/* Remove invisible height=0 script iframes from vertical flex gaps */
div[data-testid="stElementContainer"]:has(iframe[height="0"]) {{
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
}}
/* Pull SuryaGrid Bhubaneswar header card 100% flush to browser top edge (y=0px) */
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) {{
    margin-top: -24px !important;
    padding-top: 26px !important;
    padding-bottom: 16px !important;
    margin-bottom: 6px !important;
}}
/* Tighten gap between 5-page nav bar and the 1st card on EVERY page */
.subpage-header, .hero-card {{
    margin-top: -8px !important;
    margin-bottom: 18px !important;
}}
div[data-testid="stHorizontalBlock"]:has(.cluster-bar-title) {{
    margin-top: -8px !important;
    margin-bottom: 14px !important;
}}


/* Crisp Light Botanical Selectbox Styling on Streamlit 1.67+ */
div[data-baseweb="select"] > div {{
    background-color: #FFFFFF !important;
    color: {T['text_primary']} !important;
    border: 1px solid #cdd9d0 !important;
    border-radius: 8px !important;
}}
div[data-baseweb="select"] span,
div[data-baseweb="select"] svg {{
    color: {T['text_primary']} !important;
    fill: {T['text_primary']} !important;
}}


/* Guaranteed Visible Sidebar Re-Open Button (>>) When Sidebar Is Closed */
header[data-testid="stHeader"] {{
    background: transparent !important;
    pointer-events: none !important;
    z-index: 1005 !important;
    overflow: visible !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] button,
header[data-testid="stHeader"] button[aria-label*="sidebar" i],
header[data-testid="stHeader"] button[aria-label*="Open" i] {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    position: fixed !important;
    top: auto !important;
    bottom: 20px !important;
    left: 16px !important;
    z-index: 99999 !important;
    width: 38px !important;
    height: 38px !important;
    align-items: center !important;
    justify-content: center !important;
    background: {T['input_bg']} !important;
    color: {T['text_primary']} !important;
    border: 1.5px solid {T['accent']} !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 14px rgba(27, 51, 40, 0.16) !important;
}}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg {{
    fill: {T['text_primary']} !important;
    color: {T['text_primary']} !important;
}}

/* Complete Light / Dark Theme Sync for ALL Inputs, Dropdowns, Menus, Buttons & Uploaders */
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div,
div[data-baseweb="base-input"],
div[data-baseweb="input"],
div[data-baseweb="input"] > div {{
    background-color: {T['input_bg']} !important;
    color: {T['text_primary']} !important;
    border-color: #cbd8ce !important;
    border-radius: 8px !important;
}}
div[data-baseweb="select"] input,
div[data-baseweb="input"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stChatInput"] textarea {{
    background-color: {T['input_bg']} !important;
    color: {T['text_primary']} !important;
    -webkit-text-fill-color: {T['text_primary']} !important;
}}
div[data-baseweb="select"] span,
div[data-baseweb="select"] svg {{
    color: {T['text_primary']} !important;
    fill: {T['text_primary']} !important;
}}
/* Dropdown Menu Popup List (ul/li) */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: {T['dropdown_bg']} !important;
    color: {T['text_primary']} !important;
    border: 1px solid #cbd8ce !important;
    border-radius: 10px !important;
}}
li[role="option"] {{
    background-color: {T['dropdown_bg']} !important;
    color: {T['text_primary']} !important;
}}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: {T['accent_soft']} !important;
    color: {T['accent']} !important;
    font-weight: 600 !important;
}}
/* Number Input +/- Stepper Buttons, File Uploader & Download Buttons */
[data-testid="stNumberInput"] button,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button[kind="secondary"] {{
    background-color: {T['input_bg']} !important;
    color: {T['text_primary']} !important;
    border: 1px solid #cbd8ce !important;
}}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span {{
    color: {T['text_secondary']} !important;
}}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div {{
    background-color: {T['input_bg']} !important;
    border-color: #cbd8ce !important;
}}
/* Toggle & Slider Accent Sync */
div[data-testid="stSlider"] div[role="slider"] {{
    background-color: {T['accent']} !important;
}}


/* Keep ALL 6 Navigation Tabs Strictly on ONE Single Horizontal Line (No Wrapping) */
div[data-testid="stElementContainer"]:has(.nav-row-marker) {{
    position: fixed !important;
    height: 0px !important;
    margin: 0px !important;
    padding: 0px !important;
    overflow: hidden !important;
}}
div[data-testid="stElementContainer"]:has(.nav-row-marker) + div[data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    gap: 10px !important;
    margin-bottom: 6px !important;
}}
div[data-testid="stElementContainer"]:has(.nav-row-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    min-width: 0px !important;
    flex: 1 1 0px !important;
}}
div[data-testid="stElementContainer"]:has(.nav-row-marker) + div[data-testid="stHorizontalBlock"] button p {{
    white-space: nowrap !important;
    font-size: 14px !important;
}}

/* Expanded Select Bhubaneswar Feeder Cluster Area Card */
div[data-testid="stHorizontalBlock"]:has(.cluster-bar-title) {{
    padding: 18px 24px !important;
    min-height: 82px !important;
    margin-top: 2px !important;
    margin-bottom: 16px !important;
}}

/* Unified Cohesive AI Advisor Container (Header + Quick Prompts + Chat + Inline Input in ONE Card) */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.ai-unified-marker) {{
    background: {T['glass_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-top: 4px solid {T['accent']} !important;
    border-radius: 14px !important;
    padding: 22px 26px !important;
    box-shadow: 0 8px 28px rgba(47, 111, 78, 0.09) !important;
    backdrop-filter: blur(20px) !important;
}}
div[data-testid="stElementContainer"]:has(.ai-unified-marker) {{
    height: 0px !important;
    margin: 0px !important;
    padding: 0px !important;
    overflow: hidden !important;
}}
.ai-inline-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid {T['glass_border']};
    margin-bottom: 14px;
}}
.ai-chat-feed {{
    background: rgba(247, 250, 248, 0.72);
    border: 1px solid {T['glass_border']};
    border-radius: 12px;
    padding: 18px 20px;
    min-height: 220px;
    max-height: 400px;
    overflow-y: auto;
    margin: 12px 0 14px 0;
}}


/* 1. Premium Single-Row 6-Tab Navigation Dock (Mathematically Impossible to Wrap) */
.st-key-top_nav_bar {{
    background: {T['glass_bg']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 12px !important;
    padding: 8px 10px !important;
    margin: 2px 0 10px 0 !important;
    box-shadow: 0 4px 18px rgba(47, 111, 78, 0.06) !important;
    backdrop-filter: blur(18px) !important;
}}
.st-key-top_nav_bar div[data-testid="stHorizontalBlock"] {{
    display: grid !important;
    grid-template-columns: repeat(6, minmax(0, 1fr)) !important;
    gap: 8px !important;
    width: 100% !important;
}}
.st-key-top_nav_bar div[data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0px !important;
    flex: none !important;
}}
.st-key-top_nav_bar button {{
    min-height: 40px !important;
    padding: 6px 8px !important;
    border-radius: 9px !important;
}}
.st-key-top_nav_bar button p {{
    white-space: nowrap !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
}}

/* Sleek Segmented Citizen & AI Sub-Nav Dock */
.st-key-citizen_subnav {{
    background: {T['accent_soft']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-radius: 11px !important;
    padding: 6px 8px !important;
    margin: 0 0 14px 0 !important;
}}
.st-key-citizen_subnav div[data-testid="stHorizontalBlock"] {{
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 8px !important;
    width: 100% !important;
}}
.st-key-citizen_subnav div[data-testid="stColumn"] {{
    width: 100% !important;
    min-width: 0px !important;
    flex: none !important;
}}

/* 2. Visible Frosted Glass Background Box for SuryaGrid AI Advisor (Title + Desc + Prompts + Chat + Input) */
.st-key-ai_advisor_card {{
    background: {T['glass_strong']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-top: 4px solid {T['accent']} !important;
    border-radius: 14px !important;
    padding: 24px 28px !important;
    box-shadow: 0 8px 28px rgba(47, 111, 78, 0.10) !important;
    backdrop-filter: blur(20px) !important;
}}
.ai-inline-header {{
    background: {T['accent_soft']} !important;
    border: 1px solid {T['glass_border']} !important;
    border-left: 5px solid {T['accent']} !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    margin-bottom: 16px !important;
}}

/* 3. Zero Right-Edge & Left-Edge Gap on SuryaGrid Bhubaneswar Full-Bleed Header */
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) {{
    width: calc(100% + 44px) !important;
    margin-left: -18px !important;
    margin-right: -26px !important;
    padding-left: 28px !important;
    padding-right: 36px !important;
}}


/* Odisha Konark Sun Chakra Medallion Styling */
.brand-logo-box {{
    width: 54px !important;
    height: 54px !important;
    border-radius: 50% !important;
    background: linear-gradient(135deg, #9A3412 0%, #C87D28 52%, #2F6F4E 100%) !important;
    border: 2px solid rgba(253, 230, 138, 0.85) !important;
    box-shadow: 0 6px 18px rgba(154, 52, 18, 0.25) !important;
}}

/* Compact Sleek Pill Redesign for Header Sign In Button */
div[data-testid="stElementContainer"]:has(.signin-pill-marker) {{
    height: 0px !important;
    margin: 0px !important;
    padding: 0px !important;
    overflow: hidden !important;
}}
div[data-testid="stElementContainer"]:has(.signin-pill-marker) + div[data-testid="stElementContainer"] {{
    display: flex !important;
    justify-content: flex-end !important;
}}
div[data-testid="stElementContainer"]:has(.signin-pill-marker) + div[data-testid="stElementContainer"] button {{
    width: auto !important;
    min-width: 102px !important;
    max-width: 122px !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0px 18px !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, #2f6f4e, #1f5339) !important;
    border: 1.5px solid rgba(255, 255, 255, 0.35) !important;
    box-shadow: 0 3px 12px rgba(47, 111, 78, 0.24) !important;
    margin-left: auto !important;
}}
div[data-testid="stElementContainer"]:has(.signin-pill-marker) + div[data-testid="stElementContainer"] button p {{
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px !important;
    color: #FFFFFF !important;
    white-space: nowrap !important;
}}

/* High-Specificity Crisp White Text Inside Govt Scheme Green CTA Button */
html body .stApp .stMarkdown a.cit-scheme-btn,
html body .stApp a.cit-scheme-btn {{
    color: #FFFFFF !important;
    background: #2f6f4e !important;
    padding: 9px 18px !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    text-decoration: none !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    box-shadow: 0 3px 10px rgba(47, 111, 78, 0.22) !important;
}}
html body .stApp .stMarkdown a.cit-scheme-btn:hover {{
    background: #23573c !important;
    color: #FFFFFF !important;
}}


/* Balanced Centered Content Width (1180px) + True 100vw Full-Bleed SuryaGrid Header */
[data-testid="stMain"], .main, .stApp {{
    overflow-x: hidden !important;
}}
.block-container,
[data-testid="stMainBlockContainer"] {{
    max-width: 96% !important;
    width: 96% !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: 16px !important;
    padding-right: 16px !important;
    padding-top: 0px !important;
    overflow: visible !important;
}}
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) {{
    width: 100vw !important;
    max-width: 100vw !important;
    margin-left: calc(50% - 50vw) !important;
    margin-right: calc(50% - 50vw) !important;
    padding-left: 24px !important;
    padding-right: 0px !important;
    box-sizing: border-box !important;
}}


/* Guaranteed 0px Left & Right Edge Bleed on SuryaGrid Header (Immune to Windows Scrollbar Width) */
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner) {{
    position: relative !important;
    overflow: visible !important;
    background: transparent !important;
    border-bottom: none !important;
    box-shadow: none !important;
    width: 100% !important;
    max-width: 100% !important;
    margin-left: 0px !important;
    margin-right: 0px !important;
    padding-left: 0px !important;
    padding-right: 0px !important;
}}
div[data-testid="stHorizontalBlock"]:has(.site-brand-inner)::before {{
    content: "" !important;
    position: absolute !important;
    top: 0px !important;
    bottom: 0px !important;
    left: -50vw !important;
    right: -50vw !important;
    background: {T['glass_strong']} !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    border-bottom: 1px solid #dce4dd !important;
    box-shadow: 0 4px 20px rgba(73, 106, 76, 0.08) !important;
    z-index: -1 !important;
    pointer-events: none !important;
}}


/* Native 100% Full-Width Zero-Gap Masthead (No Negative Margin or 100vw Scrollbar Hacks) */
.block-container,
[data-testid="stMainBlockContainer"] {{
    max-width: 100% !important;
    width: 100% !important;
    margin: 0px !important;
    padding-top: 0px !important;
    padding-left: 0px !important;
    padding-right: 0px !important;
    padding-bottom: 3rem !important;
}}
/* Give all page content clean 22px left/right side margins EXCEPT the full-bleed SuryaGrid masthead */
[data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"] > *:not(.st-key-surya_masthead):not(:has(.st-key-surya_masthead)) {{
    padding-left: 22px !important;
    padding-right: 22px !important;
    box-sizing: border-box !important;
}}
.st-key-surya_masthead {{
    width: 100% !important;
    max-width: 100% !important;
    margin: -22px 0px 8px 0px !important;
    padding: 24px 24px 16px 24px !important;
    background: {T['glass_strong']} !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    border-bottom: 1px solid #dce4dd !important;
    box-shadow: 0 4px 20px rgba(73, 106, 76, 0.08) !important;
    box-sizing: border-box !important;
}}
.st-key-surya_masthead div[data-testid="stHorizontalBlock"]::before {{
    display: none !important;
}}
.st-key-surya_masthead div[data-testid="stHorizontalBlock"] {{
    width: 100% !important;
    margin: 0px !important;
    padding: 0px !important;
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
}}


/* Push Sign In Pill & Logged-in Avatar Flush to the Far Right of SuryaGrid Header */
.st-key-surya_masthead div[data-testid="stColumn"]:last-child > div,
.st-key-surya_masthead div[data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"],
.st-key-surya_masthead div[data-testid="stColumn"]:last-child [data-testid="stElementContainer"],
.st-key-surya_masthead div[data-testid="stColumn"]:last-child .stButton {{
    display: flex !important;
    justify-content: flex-end !important;
    align-items: flex-end !important;
    width: 100% !important;
}}

</style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Dynamic Animated Background Scene (Sunny / Full Moon / Cloudy / Kalbaisakhi Storm)
# ---------------------------------------------------------------------------
def render_animated_background(is_dark_mode: bool, cloud_drop_pct: int):
    """Exact WeatherScene background from uploaded Solar Forecast System (Sunny Breeze+Leaves / Kalbaisakhi Storm)."""
    storm = (cloud_drop_pct >= 60) or is_dark_mode
    scene_cls = "scene-rain" if storm else "scene-sun"

    # Exact 34-building skyline + 3 rolling hill paths from WeatherExperience.tsx
    buildings = "".join(
        f'<rect x="{i * 49}" y="{320 - ((i * 37) % 100)}" width="{24 + (i % 4) * 5}" height="140" rx="2"/>'
        for i in range(34)
    )
    landscape_svg = (
        '<svg class="landscape" viewBox="0 0 1600 450" preserveAspectRatio="none">'
        '<path d="M0 205Q180 90 400 195T800 170T1200 190T1600 130V450H0Z" fill="currentColor" opacity=".15"/>'
        '<path d="M0 290Q240 140 480 285T970 255T1600 230V450H0Z" fill="currentColor" opacity=".18"/>'
        f'<g fill="currentColor" opacity=".24">{buildings}</g>'
        '<path d="M0 382Q370 300 750 380T1600 350V450H0Z" fill="currentColor" opacity=".18"/>'
        '</svg>'
    )

    if not storm:
        leaves = "".join(
            f'<div class="leaf-track" style="--i:{i}">'
            f'<svg viewBox="0 0 32 48">'
            f'<path d="M27 2C4 7-7 30 13 40 32 38 34 19 27 2Z" fill="{"#ba8746" if i % 2 else "#d3a352"}"/>'
            f'<path d="M27 3 11 47m5-17-8-7m12-3 9-5" fill="none" stroke="#856432" stroke-width="1.3"/>'
            f'</svg></div>'
            for i in range(12)
        )
        weather_fx = (
            '<div class="breeze-lines"><i></i><i></i><i></i><i></i></div>'
            f'<div class="drifting-leaves">{leaves}</div>'
        )
    else:
        rain_drops = "".join(f'<i style="--i:{i}"></i>' for i in range(65))
        weather_fx = (
            f'<div class="rainfall">{rain_drops}</div>'
            '<div class="lightning-glow"></div>'
            '<svg class="lightning-bolt" viewBox="0 0 300 600">'
            '<path d="m183 0-64 165 58-22-97 189 58-25-59 190 110-236-57 14 98-178-64 22L213 0" fill="#e1efff"/>'
            '</svg>'
            '<div class="rain-mist"></div>'
        )

    html = (
        f'<div class="weather-scene {scene_cls}" aria-hidden="true">'
        '<div class="sky-glow"></div>'
        '<div class="sky-cloud cloud-one"></div>'
        '<div class="sky-cloud cloud-two"></div>'
        '<div class="sky-cloud cloud-three"></div>'
        f'{landscape_svg}'
        f'{weather_fx}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 340, y_title: str = "") -> go.Figure:
    """Apply transparent glassmorphic chart styling synchronized to the active theme."""
    fig.update_layout(
        autosize=True,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", size=14, color=T["text_secondary"]),
        margin=dict(l=28, r=24, t=46, b=40),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#FFFFFF"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=15, color=T["text_primary"]),
        ),
        xaxis=dict(showgrid=False, linecolor=T["chart_grid"], zeroline=False, tickformat="%d %b<br>%H:%M", tickfont=dict(size=13, color=T["text_muted"])),
        yaxis=dict(
            title=y_title,
            gridcolor=T["chart_grid"],
            gridwidth=1,
            linecolor=T["chart_grid"],
            zeroline=False,
            tickfont=dict(size=13, color=T["text_muted"]),
        ),
    )
    return fig


@st.cache_data(show_spinner=False, ttl=900)
def _run_cached_feeder_bundle(
    cluster_name: str,
    quarter_slot: int,
    tpcodl_live_mw: float,
    cloud_drop_pct: int,
    cloud_hour: int,
    enable_bess: bool,
    bess_kwh: float,
    enable_volt_var: bool,
    export_cap_pct: int,
    enable_dr: bool,
    enable_p2p: bool,
    kalbaisakhi_active: bool,
    meter_csv_bytes: bytes | None,
):
    """Run & cache full 15-min feeder simulation + analytics bundle per 15-minute refresh slot."""
    _ = quarter_slot  # Forces automatic refresh every 15 minutes
    cfg = CLUSTERS[cluster_name]
    weather_df, forecast_source = fetch_open_meteo_forecast(cfg["lat"], cfg["lon"])
    xgb_model, ml_metrics = train_xgboost_on_real_bhubaneswar_data()
    sim_df = simulate_feeder_and_mitigation(
        weather_df,
        cfg,
        xgb_model,
        tpcodl_live_mw,
        cloud_drop_pct,
        cloud_hour,
        enable_bess,
        float(bess_kwh),
        enable_volt_var,
        export_cap_pct,
        enable_dr,
        enable_p2p,
    )
    telemetry_badge = "Modelled Feeder Load · Live 15-Min Irradiance"
    if meter_csv_bytes:
        try:
            import io
            m_df = pd.read_csv(io.BytesIO(meter_csv_bytes))
            if "actual_kw" in m_df.columns and len(m_df) >= 12:
                n_use = min(len(sim_df), len(m_df))
                sim_df.loc[: n_use - 1, "solar_actual_kw"] = (
                    pd.to_numeric(m_df["actual_kw"].iloc[:n_use], errors="coerce").fillna(0.0).values
                )
                telemetry_badge = f"Metered CSV Telemetry ({n_use} intervals)"
        except Exception:
            telemetry_badge = "CSV Parse Error — Modelled Baseline Active"

    hc_stats = compute_hosting_capacity(cfg, sim_df)
    btm_vis = compute_btm_visibility(sim_df)
    ramp_df, ramp_summary = simulate_1min_cloud_ramp(cfg, cloud_drop_pct, enable_bess, bess_kwh)
    prot_metrics = compute_bidirectional_protection_metrics(sim_df, cfg)
    impact_stats = compute_p2p_and_financial_impact(sim_df, enable_p2p)
    dispatch_df = generate_tpcodl_dispatch_log(sim_df, cluster_name, cfg, enable_p2p, kalbaisakhi_active)
    anomaly_df = detect_physics_residual_anomalies(sim_df, cfg)
    return (
        weather_df,
        forecast_source,
        xgb_model,
        ml_metrics,
        sim_df,
        telemetry_badge,
        hc_stats,
        btm_vis,
        ramp_df,
        ramp_summary,
        prot_metrics,
        impact_stats,
        dispatch_df,
        anomaly_df,
    )


# ---------------------------------------------------------------------------
# Supabase Authentication Gate (Botanical Glassmorphic Login / Sign Up)
# ---------------------------------------------------------------------------
if st.session_state.auth_user is None and not st.session_state.guest_mode:
    render_animated_background(T["is_dark"], 0)
    sb_ready = is_supabase_configured()
    st.markdown(
        '<div style="max-width:500px; margin:48px auto 18px auto; text-align:center;">'
        '<div style="display:inline-flex; align-items:center; gap:12px; margin-bottom:10px;">'
        '<div class="brand-logo-box" style="width:48px; height:48px;">'
        '<svg width="32" height="32" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="32" cy="32" r="28" stroke="#FFFBEB" stroke-width="2.4" stroke-dasharray="2.5 3.5"/><circle cx="32" cy="32" r="23.5" stroke="#FFFFFF" stroke-width="2.4"/><circle cx="32" cy="32" r="18.5" stroke="#FDE68A" stroke-width="1.2" stroke-opacity="0.85"/><g stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round"><line x1="32" y1="8.5" x2="32" y2="55.5"/><line x1="8.5" y1="32" x2="55.5" y2="32"/><line x1="15.4" y1="15.4" x2="48.6" y2="48.6"/><line x1="48.6" y1="15.4" x2="15.4" y2="48.6"/></g><g stroke="#FDE68A" stroke-width="1.2" stroke-linecap="round" stroke-opacity="0.9"><line x1="23.0" y1="10.3" x2="41.0" y2="53.7"/><line x1="41.0" y1="10.3" x2="23.0" y2="53.7"/><line x1="10.3" y1="23.0" x2="53.7" y2="41.0"/><line x1="53.7" y1="23.0" x2="10.3" y2="41.0"/></g><circle cx="32" cy="32" r="7.5" fill="#B45309" stroke="#FFFFFF" stroke-width="2.2"/><circle cx="32" cy="32" r="3.0" fill="#FEF3C7"/></svg>'
        '</div>'
        '<h1 class="site-brand-name" style="margin:0; font-size:34px;">SuryaGrid <span>Bhubaneswar</span></h1>'
        '</div>'
        '<div class="site-brand-tagline" style="font-size:13px;">Renewable Energy &middot; Smart Grid Intelligence</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    _, mid_col, _ = st.columns([1, 1.45, 1])
    with mid_col:
        st.markdown(
            f'<div class="hero-card" style="padding:26px 28px; margin-bottom:16px;">'
            f'<div style="font-family:Manrope,sans-serif; font-size:22px; font-weight:700; color:{T["text_primary"]}; margin-bottom:4px;">'
            f'{"Sign in to SuryaGrid" if st.session_state.auth_mode == "Sign In" else "Create your SuryaGrid Account"}</div>'
            f'<div style="font-size:14px; color:{T["text_secondary"]};">'
            f'{"Cloud Account Connected &middot; Live Data Sync" if sb_ready else "Cloud login is not configured yet — continue in Guest Mode below."}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        m_col1, m_col2 = st.columns(2)
        if m_col1.button("Sign In", type="primary" if st.session_state.auth_mode == "Sign In" else "secondary", width="stretch"):
            st.session_state.auth_mode = "Sign In"
            st.rerun()
        if m_col2.button("Create Account", type="primary" if st.session_state.auth_mode == "Sign Up" else "secondary", width="stretch"):
            st.session_state.auth_mode = "Sign Up"
            st.rerun()

        if st.session_state.auth_mode == "Sign In":
            with st.form("supabase_login_form", clear_on_submit=False):
                l_email = st.text_input("Email Address", placeholder="operator@tpcodl.in")
                l_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
                if submitted:
                    if not l_email or not l_pass:
                        st.error("Please enter both email and password.")
                    else:
                        res = supabase_sign_in(l_email, l_pass)
                        if res["ok"]:
                            st.session_state.auth_user = res["user"]
                            st.session_state.auth_token = res["access_token"]
                            st.rerun()
                        else:
                            st.error(res["error"])
        else:
            with st.form("supabase_signup_form", clear_on_submit=False):
                s_name = st.text_input("Full Name", placeholder="e.g., Prasad Mohanty")
                s_role = st.selectbox("Role", ["TPCODL Grid Operator", "Rooftop Solar Prosumer", "Energy Researcher / Student"])
                s_email = st.text_input("Email Address", placeholder="you@example.com")
                s_pass = st.text_input("Password (min 6 characters)", type="password")
                submitted_up = st.form_submit_button("Create Account", type="primary", width="stretch")
                if submitted_up:
                    if not s_email or len(s_pass) < 6:
                        st.error("Enter a valid email and a password of at least 6 characters.")
                    else:
                        res = supabase_sign_up(s_email, s_pass, s_name, s_role)
                        if res["ok"]:
                            if res.get("needs_email_confirm"):
                                st.success("Account created! Please check your email inbox to confirm, then sign in.")
                            else:
                                st.session_state.auth_user = res["user"]
                                st.session_state.auth_token = res["access_token"]
                                st.rerun()
                        else:
                            st.error(res["error"])

        if st.button("Continue as Guest (Demo Mode)", width="stretch"):
            st.session_state.guest_mode = True
            st.rerun()

    st.stop()


# ---------------------------------------------------------------------------
# Sidebar Controls & Quick Scenarios
# ---------------------------------------------------------------------------
HIDE_CLUSTER_PAGES = {"Citizen & AI"}
if st.session_state.active_page not in HIDE_CLUSTER_PAGES:
    st.sidebar.markdown("### Feeder Zone & Simulation")
    st.sidebar.selectbox(
        "Active Bhubaneswar Cluster",
        list(CLUSTERS.keys()),
        key="sidebar_cluster_select",
        on_change=_sync_cluster_from,
        args=("sidebar_cluster_select",),
    )
    selected_cluster = st.session_state.active_cluster
    sc1, sc2 = st.sidebar.columns(2)
    if sc1.button("Live Weather", width="stretch"):
        st.session_state.cloud_drop_preset = 0
    if sc2.button("50% Cloud", width="stretch"):
        st.session_state.cloud_drop_preset = 50
    if st.sidebar.button("Kalbaisakhi Storm (85% Drop)", width="stretch"):
        st.session_state.cloud_drop_preset = 85

    cloud_drop_pct = st.sidebar.slider("Sudden Cloud Drop (%)", 0, 90, st.session_state.cloud_drop_preset, step=5)
    cloud_hour = st.sidebar.slider("Storm / Cloud Hour (Day 1)", 10, 15, 13, disabled=(cloud_drop_pct == 0))

    st.sidebar.markdown("### DER Mitigation Suite")
    run_auto_opt = st.sidebar.button("AI Auto-Optimize DER", type="primary", width="stretch")
    enable_bess = st.sidebar.toggle("Community BESS Dispatch", key="der_bess_en")
    bess_kwh = st.sidebar.slider("BESS Capacity (kWh)", 50, 400, step=10, key="der_bess_kwh", disabled=not enable_bess)
    enable_volt_var = st.sidebar.toggle("Smart Inverter Volt-VAR & Cap", key="der_vv_en")
    export_cap_pct = st.sidebar.slider("Export Cap (% of kWp)", 50, 100, step=5, key="der_cap_pct", disabled=not enable_volt_var)
    enable_dr = st.sidebar.toggle("Midday EV & Pump Shift", key="der_dr_en")
    enable_p2p = st.sidebar.toggle("P2P Local Solar Sharing", key="der_p2p_en")
else:
    selected_cluster = st.session_state.active_cluster
    cloud_drop_pct = st.session_state.cloud_drop_preset
    cloud_hour = 13
    run_auto_opt = False
    enable_bess = st.session_state.der_bess_en
    bess_kwh = st.session_state.der_bess_kwh
    enable_volt_var = st.session_state.der_vv_en
    export_cap_pct = st.session_state.der_cap_pct
    enable_dr = st.session_state.der_dr_en
    enable_p2p = st.session_state.der_p2p_en

cluster_cfg = CLUSTERS[selected_cluster]
kalbaisakhi_active = cloud_drop_pct >= 80
render_animated_background(T['is_dark'], cloud_drop_pct)

# ---------------------------------------------------------------------------
# Run Real Data Pipeline (Live Odisha Weather + SLDC Odisha + ERA5 XGBoost)
# ---------------------------------------------------------------------------
uploaded_meter_csv = st.sidebar.file_uploader(
    "Upload Real Inverter/Meter CSV (Optional)",
    type=["csv"],
    help="Columns: timestamp, actual_kw — replaces digital-twin solar curve with real metered telemetry!",
)
# Sidebar User Account & Supabase Session Controls
if st.session_state.auth_user:
    u = st.session_state.auth_user
    st.sidebar.markdown(
        f'<div class="kpi-card" style="padding:12px 14px !important; margin-bottom:10px !important;">'
        f'<div style="font-weight:700; font-size:15px; color:{T["text_primary"]};">{u["full_name"]}</div>'
        f'<div style="font-size:12.5px; color:{T["text_secondary"]};">{u["email"]}</div>'
        f'<span class="kpi-delta-good" style="margin-top:6px;">{u["role"]} &middot; Verified</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Log Out", width="stretch"):
        supabase_sign_out(st.session_state.auth_token)
        st.session_state.auth_user = None
        st.session_state.auth_token = ""
        st.session_state.guest_mode = False
        st.rerun()
else:
    st.sidebar.markdown(
        f'<div class="kpi-card" style="padding:12px 14px !important; margin-bottom:10px !important;">'
        f'<div style="font-weight:700; font-size:14.5px; color:{T["text_primary"]};">Guest Demo Session</div>'
        f'<div style="font-size:12.5px; color:{T["text_secondary"]};">Sign in to save feeder runs to your account</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Sign In / Create Account", width="stretch"):
        st.session_state.guest_mode = False
        st.rerun()

# Sidebar Appearance & Theme Selector (Light / Dark / Custom)
st.sidebar.markdown("### Appearance & Theme")
st.sidebar.radio(
    "Color Mode",
    ["Light", "Dark", "Custom"],
    horizontal=True,
    key="theme_mode",
)
if st.session_state.theme_mode == "Custom":
    st.sidebar.radio("Custom Base", ["Light Glass", "Dark Glass"], horizontal=True, key="custom_base")
    st.sidebar.color_picker("Primary Accent", key="custom_accent")
    st.sidebar.color_picker("Solar Highlight", key="custom_solar")
    st.sidebar.color_picker("Canvas Base Tint", key="custom_bg")

if st.sidebar.button("Refresh All Live Data (Today)", width="stretch"):
    st.cache_data.clear()
    st.rerun()

quarter_slot = int(time.time() // 900)
sldc_live = fetch_sldc_odisha_live()
odisha_bench = fetch_daily_odisha_benchmarks()
meter_bytes = uploaded_meter_csv.getvalue() if uploaded_meter_csv is not None else None

(
    weather_df,
    forecast_source,
    xgb_model,
    ml_metrics,
    sim_df,
    telemetry_badge,
    hc_stats,
    btm_vis,
    ramp_df,
    ramp_summary,
    prot_metrics,
    impact_stats,
    dispatch_df,
    anomaly_df,
) = _run_cached_feeder_bundle(
    selected_cluster,
    quarter_slot,
    float(sldc_live["tpcodl_demand_mw"]),
    int(cloud_drop_pct),
    int(cloud_hour),
    bool(enable_bess),
    float(bess_kwh),
    bool(enable_volt_var),
    int(export_cap_pct),
    bool(enable_dr),
    bool(enable_p2p),
    bool(kalbaisakhi_active),
    meter_bytes,
)

# Automatic 15-minute database archival (idempotent upsert once per 15-min window)
if len(sim_df) > 0:
    _curr_payload = _row_to_telemetry_payload(sim_df.iloc[0].to_dict(), selected_cluster, sldc_live)
    auto_log_current_15min_record(selected_cluster, quarter_slot, _curr_payload)

if run_auto_opt:
    opt = auto_optimize_der_settings(
        weather_df, cluster_cfg, xgb_model, sldc_live["tpcodl_demand_mw"], cloud_drop_pct, cloud_hour
    )
    st.session_state.der_bess_en = opt["enable_bess"]
    st.session_state.der_bess_kwh = opt["bess_kwh"]
    st.session_state.der_vv_en = opt["enable_volt_var"]
    st.session_state.der_cap_pct = opt["export_cap_pct"]
    st.session_state.der_dr_en = opt["enable_dr"]
    st.session_state.der_p2p_en = opt["enable_p2p"]
    st.session_state.opt_banner = (
        f"DER Dispatch Optimizer ({opt['status']}): BESS {opt['bess_kwh']} kWh, "
        f"Export Cap {opt['export_cap_pct']}%, Volt-VAR & P2P Enabled — Peak Voltage {opt['peak_v_pu']:.3f} p.u."
    )
    st.rerun()



# ---------------------------------------------------------------------------
# Permanent Top Brand Masthead: SuryaGrid Bhubaneswar (Above Navigation Bar!)
# ---------------------------------------------------------------------------
logo_svg = '<svg width="32" height="32" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="32" cy="32" r="28" stroke="#FFFBEB" stroke-width="2.4" stroke-dasharray="2.5 3.5"/><circle cx="32" cy="32" r="23.5" stroke="#FFFFFF" stroke-width="2.4"/><circle cx="32" cy="32" r="18.5" stroke="#FDE68A" stroke-width="1.2" stroke-opacity="0.85"/><g stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round"><line x1="32" y1="8.5" x2="32" y2="55.5"/><line x1="8.5" y1="32" x2="55.5" y2="32"/><line x1="15.4" y1="15.4" x2="48.6" y2="48.6"/><line x1="48.6" y1="15.4" x2="15.4" y2="48.6"/></g><g stroke="#FDE68A" stroke-width="1.2" stroke-linecap="round" stroke-opacity="0.9"><line x1="23.0" y1="10.3" x2="41.0" y2="53.7"/><line x1="41.0" y1="10.3" x2="23.0" y2="53.7"/><line x1="10.3" y1="23.0" x2="53.7" y2="41.0"/><line x1="53.7" y1="23.0" x2="10.3" y2="41.0"/></g><circle cx="32" cy="32" r="7.5" fill="#B45309" stroke="#FFFFFF" stroke-width="2.2"/><circle cx="32" cy="32" r="3.0" fill="#FEF3C7"/></svg>'
with st.container(key="surya_masthead"):
    hdr_left, hdr_user = st.columns([6.7, 0.95], vertical_alignment="center")
    with hdr_left:
        st.markdown(
            f'<div class="site-brand-inner">'
            f'<div class="brand-left">'
            f'<div class="brand-logo-box">{logo_svg}</div>'
            f'<div>'
            f'<h1 class="site-brand-name">SuryaGrid <span>Bhubaneswar</span></h1>'
            f'<div class="site-brand-tagline">Renewable Energy &middot; Smart Grid Intelligence</div>'
            f'</div></div>'
            f'<span class="live-pill"><span class="live-dot"></span>{sldc_live["status"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with hdr_user:
        if st.session_state.auth_user:
            u_hdr = st.session_state.auth_user
            parts = [p[0].upper() for p in u_hdr["full_name"].split() if p]
            initials = "".join(parts[:2]) or "U"
            st.markdown('<div class="user-circle-marker"></div>', unsafe_allow_html=True)
            st.button(
                initials,
                key="hdr_user_circle_btn",
                type="primary",
                help=f"{u_hdr['full_name']} — Open Personal Account",
                on_click=_set_page,
                args=("My Account",),
            )
        else:
            st.markdown('<div class="signin-pill-marker"></div>', unsafe_allow_html=True)
            st.button(
                "Sign In ↗",
                key="hdr_guest_login",
                type="primary",
                on_click=_open_login,
            )


# ---------------------------------------------------------------------------
# Top Multi-Page Navigation Bar (Below SuryaGrid Bhubaneswar Masthead)
# ---------------------------------------------------------------------------
PAGES = [
    "Overview & Map",
    "Solar & ML",
    "Voltage & BESS",
    "Grid Ops",
    "Data Archive",
    "Citizen & AI",
]
if st.session_state.active_page not in PAGES and st.session_state.active_page != "My Account":
    st.session_state.active_page = "Overview & Map"
with st.container(key="top_nav_bar"):
    nav_cols = st.columns(6)
    for col, page_name in zip(nav_cols, PAGES):
        btn_type = "primary" if st.session_state.active_page == page_name else "secondary"
        col.button(
            page_name,
            key=f"page_{page_name}",
            type=btn_type,
            width="stretch",
            on_click=_set_page,
            args=(page_name,),
        )

page = st.session_state.active_page
# Emergency Electricity & Voltage Alert Engine (Option 3: Browser Push + Red Banner + Chime)
em_alerts = []
if kalbaisakhi_active:
    em_alerts.append(f"KALBAISAKHI STORM ({cloud_drop_pct}% drop): Emergency BESS microgrid discharge active in {selected_cluster}.")
if float(sim_df["voltage_mit_pu"].max()) > 1.05:
    em_alerts.append(f"OVER-VOLTAGE TRIP RISK ({float(sim_df['voltage_mit_pu'].max()):.3f} p.u.): Enable Volt-VAR / BESS in {selected_cluster}.")
if float(sim_df["voltage_mit_pu"].min()) < 0.95:
    em_alerts.append(f"VOLTAGE CUT / SAG WARNING ({float(sim_df['voltage_mit_pu'].min()):.3f} p.u.): Prepare inverter/BESS backup in {selected_cluster}.")

test_em = st.sidebar.button("Test Emergency Voltage Alert", width="stretch")
if test_em:
    em_alerts.insert(0, f"TEST EMERGENCY: Possible Voltage Cut / Feeder Dip (0.932 p.u.) in {selected_cluster} — switch critical loads to backup!")

if em_alerts:
    st.error(" | ".join(em_alerts))
    safe_msg = em_alerts[0].replace('"', "'")
    _render_html_frame(
        f"""<script>
        (function(){{
          try {{
            var AC = window.AudioContext || window.webkitAudioContext;
            if (AC) {{
              var c = new AC(), o = c.createOscillator(), g = c.createGain();
              o.frequency.value = 880; g.gain.value = 0.06; o.connect(g); g.connect(c.destination);
              o.start(); o.stop(c.currentTime + 0.18);
            }}
          }} catch(e){{}}
          try {{
            if ("Notification" in window) {{
              if (Notification.permission === "granted") {{
                new Notification("SuryaGrid Bhubaneswar Emergency", {{ body: "{safe_msg}" }});
              }} else if (Notification.permission !== "denied") {{
                Notification.requestPermission().then(function(p){{
                  if (p === "granted") new Notification("SuryaGrid Bhubaneswar Emergency", {{ body: "{safe_msg}" }});
                }});
              }}
            }}
          }} catch(e){{}}
        }})();
        </script>""",
        height=0,
    )

if kalbaisakhi_active:
    st.warning(
        f"KALBAISAKHI STORM RESILIENCE ACTIVE ({cloud_drop_pct}% sudden solar drop at {cloud_hour}:00 IST): "
        "Community BESS switched to emergency microgrid discharge to shield critical Bhubaneswar feeder loads."
    )
if st.session_state.opt_banner:
    st.success(st.session_state.opt_banner)

# ===========================================================================
# PAGE 1: HOME PAGE (Hero + Live SLDC + KPIs + Big Health Map Banner + Modules)
# ===========================================================================
if page == "My Account" and st.session_state.auth_user:
    u_acc = st.session_state.auth_user
    parts = [p[0].upper() for p in u_acc["full_name"].split() if p]
    initials = "".join(parts[:2]) or "U"
    st.markdown(
        f'<div class="subpage-header">'
        f'<div style="display:flex; align-items:center; gap:18px;">'
        f'<div style="width:68px; height:68px; border-radius:50%; background:linear-gradient(135deg, {T["accent"]}, {T["solar"]}); color:#fff; display:flex; align-items:center; justify-content:center; font-family:Manrope,sans-serif; font-size:26px; font-weight:800; flex-shrink:0;">{initials}</div>'
        f'<div><div class="subpage-title">{u_acc["full_name"]}</div>'
        f'<div class="subpage-sub">{u_acc["email"]} &middot; {u_acc["role"]}</div></div>'
        f'</div>'
        f'<span class="live-pill"><span class="live-dot"></span>Active Account</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Personal Account Details</div>', unsafe_allow_html=True)
    ac1, ac2, ac3, ac4 = st.columns(4)
    ac1.markdown(f'<div class="kpi-card"><div class="kpi-label">Full Name</div><div class="kpi-value" style="font-size:20px;">{u_acc["full_name"]}</div><span class="kpi-delta-neutral">Account Holder</span></div>', unsafe_allow_html=True)
    ac2.markdown(f'<div class="kpi-card"><div class="kpi-label">Email Address</div><div class="kpi-value" style="font-size:17px; word-break:break-all;">{u_acc["email"]}</div><span class="kpi-delta-good">Verified Email</span></div>', unsafe_allow_html=True)
    ac3.markdown(f'<div class="kpi-card"><div class="kpi-label">Assigned Role</div><div class="kpi-value" style="font-size:19px;">{u_acc["role"]}</div><span class="kpi-delta-neutral">SuryaGrid Access</span></div>', unsafe_allow_html=True)
    ac4.markdown(f'<div class="kpi-card"><div class="kpi-label">Active Feeder Cluster</div><div class="kpi-value" style="font-size:17px;">{selected_cluster.split(" (")[0]}</div><span class="kpi-delta-good">Live Session</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Update Profile Preferences</div>', unsafe_allow_html=True)
    with st.form("edit_profile_form"):
        new_name = st.text_input("Display Name", value=u_acc["full_name"])
        role_opts = ["TPCODL Grid Operator", "Rooftop Solar Prosumer", "Energy Researcher / Student"]
        cur_idx = role_opts.index(u_acc["role"]) if u_acc["role"] in role_opts else 0
        new_role = st.selectbox("Role", role_opts, index=cur_idx)
        save_prof = st.form_submit_button("Save Profile Changes", type="primary")
        if save_prof:
            st.session_state.auth_user["full_name"] = new_name.strip() or u_acc["full_name"]
            st.session_state.auth_user["role"] = new_role
            st.success("Profile details updated for this session.")
            st.rerun()

    st.markdown('<div class="section-title">Saved Cloud Simulation History<span class="section-sub">Store and compare Bhubaneswar feeder simulation runs across sessions.</span></div>', unsafe_allow_html=True)
    u_snaps = fetch_user_snapshots(st.session_state.auth_token, u_acc["id"], limit=15)
    if u_snaps:
        s_rows = "".join(
            f'<tr><td>{str(r.get("created_at", ""))[:19].replace("T", " ")}</td>'
            f'<td><strong>{r.get("cluster_name", "")}</strong></td>'
            f'<td class="gt-num">{r.get("peak_voltage_pu", "")} p.u.</td>'
            f'<td class="gt-num">{r.get("peak_reverse_kw", "")} kW</td>'
            f'<td class="gt-num">{r.get("bess_kwh", "")} kWh</td>'
            f'<td class="gt-num">{r.get("cloud_drop_pct", 0)}%</td></tr>'
            for r in u_snaps
        )
        st.markdown(
            '<div class="glass-table-wrap"><table class="glass-table">'
            '<thead><tr><th>Saved At (UTC)</th><th>Cluster</th><th>Peak Voltage</th><th>Peak Reverse</th><th>BESS</th><th>Cloud Drop</th></tr></thead>'
            f'<tbody>{s_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("No saved feeder simulations yet. Go to Grid Ops and click 'Save Current Cluster Run' to store your first run.")

    b_col1, b_col2 = st.columns(2)
    if b_col1.button("Back to Overview & Map", width="stretch"):
        st.session_state.active_page = "Overview & Map"
        st.rerun()
    if b_col2.button("Log Out", key="acc_page_logout", type="primary", width="stretch"):
        supabase_sign_out(st.session_state.auth_token)
        st.session_state.auth_user = None
        st.session_state.auth_token = ""
        st.session_state.guest_mode = False
        st.session_state.active_page = "Overview & Map"
        st.rerun()

elif page == "Overview & Map":
    # Direct Homepage Cluster Area Dropdown (1-click switch among all 5 Bhubaneswar feeders)
    hp_c1, hp_c2 = st.columns([2.1, 1.9], vertical_alignment="center")
    with hp_c1:
        st.markdown(
            '<div class="cluster-bar-title">Select Bhubaneswar Feeder Cluster Area</div>'
            '<div class="cluster-bar-sub">Switch active TPCODL urban feeder zone across all 5 monitored clusters.</div>',
            unsafe_allow_html=True,
        )
    with hp_c2:
        st.selectbox(
            "Active Bhubaneswar Feeder Area",
            list(CLUSTERS.keys()),
            key="homepage_cluster_dropdown",
            label_visibility="collapsed",
            on_change=_sync_cluster_from,
            args=("homepage_cluster_dropdown",),
        )

    st.markdown(
        f'<div class="hero-card">'
        f'<h2 class="hero-title">Bhubaneswar Distribution Feeder Operations &amp; Solar Telemetry</h2>'
        f'<p class="hero-sub">15-minute rooftop PV forecasting, bidirectional voltage regulation, and live state grid telemetry for TPCODL urban clusters.</p>'
        f'<div class="meta-chips">'
        f'<span class="meta-chip">Cluster: <strong>{selected_cluster}</strong></span>'
        f'<span class="meta-chip">Rooftop PV: <strong>{cluster_cfg["solar_kwp"]:.0f} kWp</strong> ({cluster_cfg["homes_solar"]} prosumers)</span>'
        f'<span class="meta-chip">Transformer: <strong>{cluster_cfg["dt_kva"]:.0f} kVA</strong></span>'
        f'<span class="meta-chip">Weather: <strong>{forecast_source}</strong></span>'
        f'<span class="meta-chip">Telemetry Mode: <strong>{telemetry_badge}</strong></span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="data-source-strip">'
        f'<span><strong>Odisha Govt Sources:</strong> SLDC Odisha ({sldc_live["state_demand_mw"]:,.0f} MW) &middot; OERC (&le;10 kW Instant) &middot; GEDCOL/OREDA ({odisha_bench["gedcol_bbsr_ctc_kw"]:,.0f} kW public PV)</span>'
        f'<span><strong>Central Govt (Odisha):</strong> MNRE PM Surya Ghar ({odisha_bench["pm_surya_ghar_odisha_homes"]:,} homes) &middot; MoP RDSS &middot; PM-KUSUM</span>'
        f'<span><strong>Auto-Sync:</strong> Open-Meteo 15-Min Cycle (Refreshes every 15 min)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="home-big-banner">'
        '<div class="home-big-heading">Bhubaneswar Urban Feeder-Zone Health Map</div>'
        '<div class="home-big-sub">Real-time rooftop solar visibility, reverse power flow monitoring, and voltage stability across Patia, Chandrasekharpur, Saheed Nagar, Khandagiri, and Jaydev Vihar.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # 100% Reliable Interactive Leaflet.js Bhubaneswar 5-Cluster Feeder Health Map
    map_rows = []
    for cname, cinfo in CLUSTERS.items():
        if cname == selected_cluster:
            c_v = float(sim_df["voltage_mit_pu"].max())
            c_rev = max(0.0, float(sim_df["reverse_mit_kw"].max()))
        else:
            ratio = cinfo["solar_kwp"] / max(cinfo["dt_kva"], 1.0)
            c_v = round(1.005 + 0.048 * ratio * (0.65 if enable_bess or enable_volt_var else 1.0), 3)
            c_rev = round(max(0.0, cinfo["solar_kwp"] * 0.72 - cinfo["base_load_kw"] * 0.62) * (0.55 if enable_bess else 1.0), 1)
        if c_v > 1.05:
            status_lbl, dot_col = "Over-Voltage Alert", "#c76b4a"
        elif c_v > 1.035:
            status_lbl, dot_col = "Moderate Caution", "#ba8746"
        else:
            status_lbl, dot_col = "Safe & Stable", "#377454"
        map_rows.append({
            "name": cname,
            "short": cname.split(" (")[0].split(" &")[0],
            "lat": cinfo["lat"],
            "lon": cinfo["lon"],
            "kwp": int(cinfo["solar_kwp"]),
            "dt_kva": int(cinfo["dt_kva"]),
            "homes": int(cinfo["homes_solar"]),
            "v_pu": round(c_v, 3),
            "rev_kw": round(c_rev, 1),
            "status": status_lbl,
            "color": dot_col,
            "active": cname == selected_cluster,
        })

    import json as _json
    map_json = _json.dumps(map_rows)
    tile_url = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    leaflet_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        html, body, #bbsr-map {{ margin: 0; padding: 0; width: 100%; height: 430px; border-radius: 12px; overflow: hidden; font-family: 'DM Sans', sans-serif; background: #e8f0ea; }}
        .leaflet-popup-content-wrapper {{ border-radius: 10px; box-shadow: 0 8px 24px rgba(38,62,49,0.18); }}
        .map-legend {{ position: absolute; bottom: 12px; left: 12px; z-index: 999; background: rgba(255,255,252,0.94); padding: 8px 12px; border-radius: 8px; border: 1px solid #d5e0d7; font-size: 12px; font-weight: 600; color: #263e31; display: flex; gap: 12px; }}
        .leg-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
      </style>
    </head>
    <body>
      <div id="bbsr-map"></div>
      <div class="map-legend">
        <span><i class="leg-dot" style="background:#377454;"></i>Safe (&le;1.035 p.u.)</span>
        <span><i class="leg-dot" style="background:#ba8746;"></i>Caution</span>
        <span><i class="leg-dot" style="background:#c76b4a;"></i>Over-Voltage (&gt;1.05 p.u.)</span>
      </div>
      <script>
        var map = L.map('bbsr-map', {{ zoomControl: true, scrollWheelZoom: false }}).setView([20.305, 85.818], 12);
        var primary = L.tileLayer('{tile_url}', {{ maxZoom: 18, attribution: '&copy; OpenStreetMap &copy; CARTO' }}).addTo(map);
        primary.on('tileerror', function() {{
          L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 18 }}).addTo(map);
        }});
        var clusters = {map_json};
        clusters.forEach(function(c) {{
          var marker = L.circleMarker([c.lat, c.lon], {{
            radius: c.active ? 14 : 10,
            fillColor: c.color,
            color: '#ffffff',
            weight: c.active ? 3.5 : 2,
            opacity: 1,
            fillOpacity: 0.92
          }}).addTo(map);
          marker.bindTooltip(c.short, {{ permanent: true, direction: 'top', offset: [0, -10] }});
          marker.bindPopup(
            '<div style="min-width:190px; line-height:1.5;">' +
            '<div style="font-weight:800; font-size:13px; color:#263e31; margin-bottom:4px;">' + c.name + '</div>' +
            '<div>Status: <b style="color:' + c.color + ';">' + c.status + '</b></div>' +
            '<div>Rooftop PV: <b>' + c.kwp + ' kWp</b> (' + c.homes + ' homes)</div>' +
            '<div>Transformer: <b>' + c.dt_kva + ' kVA</b></div>' +
            '<div>Peak Voltage: <b>' + c.v_pu + ' p.u.</b></div>' +
            '<div>Peak Reverse Flow: <b>' + c.rev_kw + ' kW</b></div>' +
            '</div>'
          );
          if (c.active) {{ marker.openPopup(); }}
        }});
      </script>
    </body>
    </html>
    """
    _render_html_frame(leaflet_html, height=442)

    st.markdown(
        f'<div class="sldc-strip">'
        f'<div class="sldc-tile"><div class="sldc-label">Odisha Grid Frequency</div><div class="sldc-val">{sldc_live["frequency_hz"]:.2f} Hz</div></div>'
        f'<div class="sldc-tile"><div class="sldc-label">State Demand (SLDC)</div><div class="sldc-val">{sldc_live["state_demand_mw"]:,.1f} MW</div></div>'
        f'<div class="sldc-tile"><div class="sldc-label">State Generation</div><div class="sldc-val">{sldc_live["state_gen_mw"]:,.1f} MW</div></div>'
        f'<div class="sldc-tile"><div class="sldc-label">TPCODL Live Demand</div><div class="sldc-val">{sldc_live["tpcodl_demand_mw"]:,.1f} MW</div></div>'
        f'<div class="sldc-tile"><div class="sldc-label">PM Surya Ghar Odisha</div><div class="sldc-val">{odisha_bench["pm_surya_ghar_odisha_homes"]:,}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    peak_rev_base = max(0.0, float(sim_df["reverse_base_kw"].max()))
    peak_rev_mit = max(0.0, float(sim_df["reverse_mit_kw"].max()))
    peak_v_base = float(sim_df["voltage_base_pu"].max())
    peak_v_mit = float(sim_df["voltage_mit_pu"].max())
    viol_base = int((sim_df["voltage_base_pu"] > 1.05).sum())
    viol_mit = int((sim_df["voltage_mit_pu"] > 1.05).sum())
    max_ramp_base = float(sim_df["ramp_base"].max())
    max_ramp_mit = float(sim_df["ramp_mit"].max())

    rev_diff = peak_rev_mit - peak_rev_base
    v_diff = peak_v_mit - peak_v_base
    viol_diff = viol_mit - viol_base
    ramp_diff = max_ramp_mit - max_ramp_base

    v_badge_cls = "kpi-delta-warn" if peak_v_mit > 1.05 else "kpi-delta-good"
    viol_badge_cls = "kpi-delta-warn" if viol_mit > 0 else "kpi-delta-good"
    rev_badge_cls = "kpi-delta-good" if rev_diff <= 0 else "kpi-delta-warn"
    ramp_badge_cls = "kpi-delta-good" if ramp_diff <= 0 else "kpi-delta-neutral"

    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Peak Reverse Power Flow</div><div class="kpi-value">{peak_rev_mit:.1f} kW</div><span class="{rev_badge_cls}">{rev_diff:+.1f} kW vs Unmitigated</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Peak Feeder Voltage (1.05 Limit)</div><div class="kpi-value">{peak_v_mit:.3f} p.u.</div><span class="{v_badge_cls}">{v_diff:+.3f} p.u. &middot; {"Over Limit" if peak_v_mit > 1.05 else "Within Safe Band"}</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Over-Voltage Hours (&gt;1.05 p.u.)</div><div class="kpi-value">{viol_mit} hrs</div><span class="{viol_badge_cls}">{viol_diff:+d} hrs vs Baseline ({viol_base} hrs)</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Peak Solar Ramp Rate</div><div class="kpi-value">{max_ramp_mit:.1f} kW/min</div><span class="{ramp_badge_cls}">{ramp_diff:+.1f} kW/min smoothed</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Behind-the-Meter (BTM) Rooftop Visibility Disaggregation<span class="section-sub">Separates aggregate feeder meter readings into net metered load, estimated behind-the-meter rooftop generation, and gross cluster demand.</span></div>', unsafe_allow_html=True)
    bv1, bv2, bv3 = st.columns(3)
    bv1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Peak Hidden BTM Solar</div>'
        f'<div class="kpi-value">{btm_vis["peak_hidden_btm_kw"]:.1f} kW</div>'
        f'<span class="kpi-delta-warn">Invisible on blind net meter</span></div>',
        unsafe_allow_html=True,
    )
    bv2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Midday Visibility Blind-Spot</div>'
        f'<div class="kpi-value">{btm_vis["max_visibility_gap_pct"]:.1f}%</div>'
        f'<span class="kpi-delta-neutral">Of true gross demand ({btm_vis["true_gross_at_peak_kw"]:.0f} kW) masked</span></div>',
        unsafe_allow_html=True,
    )
    bv3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">48-Hr Reconstructed BTM PV</div>'
        f'<div class="kpi-value">{btm_vis["total_hidden_solar_kwh"]:,.0f} kWh</div>'
        f'<span class="kpi-delta-good">Estimated via irradiance &amp; feeder baseline</span></div>',
        unsafe_allow_html=True,
    )
    fig_btm = go.Figure()
    fig_btm.add_trace(go.Scatter(x=sim_df["timestamp"], y=sim_df["load_base_kw"], name="True Gross Feeder Demand (Reconstructed)", line=dict(color=T["load"], width=2.4)))
    fig_btm.add_trace(go.Scatter(x=sim_df["timestamp"], y=sim_df["net_load_raw_kw"], name="What TPCODL Sees Today (Blind Net Meter)", line=dict(color=T["danger"], width=2.2, dash="dash")))
    fig_btm.add_trace(go.Scatter(x=sim_df["timestamp"], y=sim_df["solar_actual_kw"], name="Hidden BTM Rooftop Solar (SuryaGrid Estimate)", fill="tozeroy", fillcolor="rgba(245,158,11,0.16)", line=dict(color=T["solar"], width=2.2)))
    fig_btm.add_hline(y=0, line_dash="dot", line_color=T["text_muted"])
    st.plotly_chart(style_plotly(fig_btm, height=340, y_title="Power (kW)"), width="stretch")

elif page == "Solar & ML":
    st.markdown(
        f'<div class="subpage-header">'
        f'<div><div class="subpage-title">2-Day Predictive Solar &amp; Grid Outlook</div>'
        f'<div class="subpage-sub">Active Cluster: {selected_cluster} &middot; {forecast_source}</div></div>'
        f'<span class="live-pill"><span class="live-dot"></span>TPCODL Live: {sldc_live["tpcodl_demand_mw"]:,.1f} MW</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    half = len(sim_df) // 2
    slices = [sim_df.iloc[:half], sim_df.iloc[half:]]
    card_parts = []
    for idx, ddf in enumerate(slices):
        if len(ddf) == 0:
            continue
        d_lbl = f'{ddf["timestamp"].iloc[0].strftime("%d %b %H:%M")} → {ddf["timestamp"].iloc[-1].strftime("%d %b %H:%M IST")}' 
        total_kwh = float(ddf["solar_actual_kw"].sum())
        peak_kw = float(ddf["solar_actual_kw"].max())
        daytime = ddf[ddf["timestamp"].dt.hour.between(8, 17)]
        avg_cloud = float(daytime["cloud_cover"].mean()) if len(daytime) else 0.0
        max_v = float(ddf["voltage_mit_pu"].max())
        max_rev = max(0.0, float(ddf["reverse_mit_kw"].max()))

        if avg_cloud >= 55:
            sky = "Partly Cloudy / High Variability"
            advisory = "Keep BESS reserve &ge; 35% SoC to absorb sudden cloud-edge ramp drops."
        elif max_v > 1.045 or max_rev > 0.25 * cluster_cfg["dt_kva"]:
            sky = "High Solar Peak / Reverse Flow Window"
            advisory = "Pre-schedule midday BESS charging (11:00–15:00 IST) &amp; Volt-VAR reactive absorption."
        else:
            sky = "Clear &amp; Balanced Grid Window"
            advisory = "Standard TPCODL net-metering dispatch; feeder stays comfortably inside 0.95–1.05 p.u."

        day_tag = "Next 24 Hours (0–24h)" if idx == 0 else "Following 24 Hours (24–48h)"
        card_parts.append(
            f'<div class="forecast-card">'
            f'<div class="forecast-day">{day_tag} &middot; {d_lbl}</div>'
            f'<div class="forecast-headline">{sky}</div>'
            f'<div class="forecast-metrics">'
            f'<div class="fm-box"><div class="fm-label">Expected Solar</div><div class="fm-val">{total_kwh:,.0f} kWh</div></div>'
            f'<div class="fm-box"><div class="fm-label">Peak Output</div><div class="fm-val">{peak_kw:.0f} kW</div></div>'
            f'<div class="fm-box"><div class="fm-label">Daytime Cloud</div><div class="fm-val">{avg_cloud:.0f}%</div></div>'
            f'</div>'
            f'<div class="forecast-advisory"><strong>TPCODL Ops Action:</strong> {advisory}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="forecast-grid">{"".join(card_parts)}</div>', unsafe_allow_html=True)

    fig1 = go.Figure()
    fig1.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["solar_p90_kw"],
            name="P90 Upper Confidence",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["solar_p10_kw"],
            name="P10–P90 Forecast Confidence Band",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.20)",
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["solar_forecast_kw"],
            name="2-Day AI Solar Forecast (P50)",
            line=dict(color=T["solar_light"], width=2, dash="dot"),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["solar_actual_kw"],
            name=f"Active Rooftop Solar ({cloud_drop_pct}% Cloud Test)",
            line=dict(color=T["solar"], width=3),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.14)",
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["load_mit_kw"],
            name="Feeder Load (Scaled to Live TPCODL)",
            line=dict(color=T["load"], width=2.5),
        )
    )
    y_max_power = max(50.0, float(max(sim_df["solar_p90_kw"].max(), sim_df["load_mit_kw"].max())) * 1.15)
    fig1 = style_plotly(fig1, height=360, y_title="Power (kW)")
    fig1.update_yaxes(range=[0, round(y_max_power, 0)])
    st.plotly_chart(fig1, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.markdown('<div class="section-title">Live 48-Hour Bhubaneswar Weather Drivers (GHI &amp; Cloud Cover)<span class="section-sub">15-minute Global Horizontal Irradiance (W/m²) and cloud-cover fraction from Open-Meteo satellite telemetry.</span></div>', unsafe_allow_html=True)
    fig_w = go.Figure()
    fig_w.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["ghi"],
            name="Global Horizontal Irradiance (W/m²)",
            line=dict(color=T["solar"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.10)",
        )
    )
    fig_w.add_trace(
        go.Bar(
            x=sim_df["timestamp"],
            y=sim_df["cloud_cover"],
            name="Cloud Cover (%)",
            yaxis="y2",
            marker_color="rgba(148, 163, 184, 0.35)",
        )
    )
    fig_w = style_plotly(fig_w, height=270, y_title="GHI (W/m²)")
    fig_w.update_layout(yaxis2=dict(title="Cloud Cover (%)", overlaying="y", side="right", range=[0, 100], showgrid=False))
    st.plotly_chart(fig_w, width="stretch", config={"displayModeBar": False, "responsive": True})

    # 24-Hour Green Grid Clock (EV & Appliance Scheduler)
    st.markdown('<div class="section-title">24-Hour Green Grid Clock (Optimal EV Charging &amp; Flexible Load Windows)<span class="section-sub">Hourly solar surplus windows showing when midday load shifting reduces reverse feeder export.</span></div>', unsafe_allow_html=True)
    clock_cells = []
    hourly_24 = sim_df.iloc[:len(sim_df)//2].iloc[::max(1, (len(sim_df)//2)//24)]
    for _, r in hourly_24.head(24).iterrows():
        rev = float(r["reverse_base_kw"])
        if rev > 15:
            bg, fg, lbl = "rgba(16,185,129,0.18)", "#10B981", "EV / Solar+"
        elif rev < -0.55 * cluster_cfg["base_load_kw"]:
            bg, fg, lbl = "rgba(225,29,72,0.18)", "#E11D48", "Peak Save"
        else:
            bg, fg, lbl = "rgba(245,158,11,0.15)", "#D97706", "Balanced"
        clock_cells.append(
            f'<div style="background:{bg}; border:1px solid {fg}55; border-radius:12px; padding:8px; text-align:center;">'
            f'<div class="gt-num" style="font-size:16.2px;">{r["timestamp"].strftime("%H:%M")}</div>'
            f'<div style="font-size:13.8px; font-weight:700; color:{fg};">{lbl}</div>'
            f'<div class="gt-num" style="font-size:13.8px; opacity:0.8;">{r["solar_actual_kw"]:.0f} kW</div></div>'
        )
    st.markdown(
        '<div style="display:grid; grid-template-columns:repeat(6, minmax(0,1fr)); gap:8px; margin-top:8px;">'
        + "".join(clock_cells) + "</div>",
        unsafe_allow_html=True,
    )

# ===========================================================================
# PAGE 3: FEEDER ZONE MAP (Auto Dark/Light Map + Theme-Synced Glass Table)
# ===========================================================================

    st.markdown(f'<div class="section-title">60-Minute High-Res (1-Min) Cloud-Edge Ramp-Rate Smoother<span class="section-sub">Models partly-cloudy {ramp_summary["peak_drop_pct"]:.0f}% swings in 2–4 minutes against the IEEE/CEA 10%/min ({ramp_summary["ramp_limit_kw_min"]:.1f} kW/min) ramp limit.</span></div>', unsafe_allow_html=True)
    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Unmitigated Peak Ramp</div>'
        f'<div class="kpi-value">{ramp_summary["max_raw_ramp_kw_min"]:.1f} kW/m</div>'
        f'<span class="kpi-delta-warn">{ramp_summary["max_raw_ramp_pct_min"]:.1f}%/min (Limit: 10%/m)</span></div>',
        unsafe_allow_html=True,
    )
    rm2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">BESS-Smoothed Peak Ramp</div>'
        f'<div class="kpi-value">{ramp_summary["max_smooth_ramp_kw_min"]:.1f} kW/m</div>'
        f'<span class="kpi-delta-good">{ramp_summary["max_smooth_ramp_pct_min"]:.1f}%/min after fast smoothing</span></div>',
        unsafe_allow_html=True,
    )
    rm3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Ramp Violations Eliminated</div>'
        f'<div class="kpi-value">{ramp_summary["violations_raw"]} → {ramp_summary["violations_smooth"]}</div>'
        f'<span class="kpi-delta-good">1-min ceiling breaches</span></div>',
        unsafe_allow_html=True,
    )
    rm4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">OLTC Tap Ops Saved</div>'
        f'<div class="kpi-value">{ramp_summary["oltc_taps_saved"]}</div>'
        f'<span class="kpi-delta-good">Less transformer hunting/hr</span></div>',
        unsafe_allow_html=True,
    )
    fig_rmp = go.Figure()
    fig_rmp.add_trace(go.Scatter(x=ramp_df["minute"], y=ramp_df["raw_solar_kw"], name="Raw 1-Min Solar (Cloud-Edge Swings)", line=dict(color=T["danger"], width=2, dash="dot")))
    fig_rmp.add_trace(go.Scatter(x=ramp_df["minute"], y=ramp_df["smoothed_solar_kw"], name="BESS Ramp-Smoothed Output (<=10%/min)", line=dict(color=T["accent"], width=3)))
    fig_rmp.add_trace(go.Bar(x=ramp_df["minute"], y=ramp_df["bess_ramp_kw"], name="Fast BESS Ramp Support (kW)", marker_color="rgba(56,189,248,0.45)"))
    st.plotly_chart(style_plotly(fig_rmp, height=340, y_title="Power (kW)"), width="stretch")

    st.markdown('<div class="section-title">Hybrid pvlib + XGBoost Validation &amp; Feature Importance<span class="section-sub">Walk-forward validation metrics trained on 90-day ERA5 Bhubaneswar historical irradiance and weather records.</span></div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="kpi-card"><div class="kpi-label">Normalized MAE</div><div class="kpi-value">{ml_metrics["mae"]:.4f}</div><span class="kpi-delta-neutral">kW per kWp</span></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="kpi-card"><div class="kpi-label">Normalized RMSE</div><div class="kpi-value">{ml_metrics["rmse"]:.4f}</div><span class="kpi-delta-neutral">kW per kWp</span></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="kpi-card"><div class="kpi-label">Model R² Fit</div><div class="kpi-value">{ml_metrics["r2"]:.4f}</div><span class="kpi-delta-good">{ml_metrics["train_rows"]} ERA5 hrs</span></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="kpi-card"><div class="kpi-label">Forecast Skill Score</div><div class="kpi-value">{ml_metrics["skill_score_pct"]:+.1f}%</div><span class="kpi-delta-good">vs 24h Persistence</span></div>', unsafe_allow_html=True)
    bm_col, fi_col = st.columns([1.35, 1])
    with bm_col:
        st.markdown('<div class="section-title">3-Model Walk-Forward Validation Benchmark</div>', unsafe_allow_html=True)
        b_rows = "".join(
            f'<tr><td><strong>{r["Model"]}</strong></td><td class="gt-num">{r["MAE"]:.4f}</td><td class="gt-num">{r["RMSE"]:.4f}</td><td class="gt-num">{r["R2"]:.4f}</td><td><span class="status-pill status-ok">{r["Skill vs Persist"]}</span></td></tr>'
            for r in ml_metrics["benchmark"]
        )
        st.markdown(
            '<div class="glass-table-wrap"><table class="glass-table">'
            '<thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Skill Score</th></tr></thead>'
            f'<tbody>{b_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )
    with fi_col:
        st.markdown('<div class="section-title">XGBoost Feature Importance (%)</div>', unsafe_allow_html=True)
        fi_items = list(ml_metrics["feature_importance"].items())[::-1]
        fig_fi = go.Figure(go.Bar(x=[v for _, v in fi_items], y=[k for k, _ in fi_items], orientation="h", marker_color=T["accent"]))
        st.plotly_chart(style_plotly(fig_fi, height=270, y_title=""), width="stretch")

elif page == "Voltage & BESS":
    st.markdown(
        f'<div class="subpage-header">'
        f'<div><div class="subpage-title">Feeder Voltage Regulation Profile (0.95 – 1.05 p.u.)</div>'
        f'<div class="subpage-sub">Bidirectional reverse power flow impact &amp; Volt-VAR stabilization &middot; {selected_cluster}</div></div>'
        f'<span class="live-pill"><span class="live-dot"></span>DT Rating: {cluster_cfg["dt_kva"]:.0f} kVA</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig_v = go.Figure()
    fig_v.add_hrect(y0=0.95, y1=1.05, fillcolor="rgba(13, 148, 136, 0.09)", line_width=0)
    fig_v.add_hline(y=1.05, line_dash="dash", line_color=T["danger"], annotation_text="Upper Limit (1.05 p.u.)")
    fig_v.add_hline(y=0.95, line_dash="dash", line_color=T["load"], annotation_text="Lower Limit (0.95 p.u.)")
    fig_v.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["voltage_base_pu"],
            name="Unmitigated Tail-End Voltage",
            line=dict(color=T["danger"], width=2.4, dash="dot"),
        )
    )
    fig_v.add_trace(
        go.Scatter(
            x=sim_df["timestamp"],
            y=sim_df["voltage_mit_pu"],
            name="Mitigated Voltage (DER Active)",
            line=dict(color=T["accent"], width=3),
        )
    )
    fig_v = style_plotly(fig_v, height=350, y_title="Voltage (p.u.)")
    v_lo = round(min(0.94, float(min(sim_df["voltage_base_pu"].min(), sim_df["voltage_mit_pu"].min())) - 0.012), 3)
    v_hi = round(max(1.06, float(max(sim_df["voltage_base_pu"].max(), sim_df["voltage_mit_pu"].max())) + 0.012), 3)
    fig_v.update_yaxes(range=[v_lo, v_hi])
    st.plotly_chart(fig_v, width="stretch", config={"displayModeBar": False, "responsive": True})

    peak_idx = int(sim_df["reverse_base_kw"].idxmax())
    pf_base_snap = solve_6bus_lindistflow(
        float(sim_df.loc[peak_idx, "reverse_base_kw"]), cluster_cfg["r_ohm"], cluster_cfg["x_ohm"], cluster_cfg["solar_kwp"], enable_volt_var=False
    )
    pf_mit_snap = solve_6bus_lindistflow(
        float(sim_df.loc[peak_idx, "reverse_mit_kw"]), cluster_cfg["r_ohm"], cluster_cfg["x_ohm"], cluster_cfg["solar_kwp"], enable_volt_var=enable_volt_var
    )
    vuf_cls = "kpi-delta-warn" if pf_mit_snap["vuf_pct"] > 2.0 else "kpi-delta-good"
    st.markdown(
        f'<div class="kpi-grid" style="margin:12px 0;">'
        f'<div class="kpi-card"><div class="kpi-label">6-Bus LinDistFlow Line Losses</div><div class="kpi-value">{pf_mit_snap["line_losses_kw"]:.2f} kW</div><span class="kpi-delta-good">Baseline I²R: {pf_base_snap["line_losses_kw"]:.2f} kW</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">IEEE 1547 Volt-VAR Q(V)</div><div class="kpi-value">{pf_mit_snap["total_q_kvar"]:+.1f} kVAR</div><span class="kpi-delta-neutral">Category-B Droop</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">3-Phase Unbalance (VUF %)</div><div class="kpi-value">{pf_mit_snap["vuf_pct"]:.2f}%</div><span class="{vuf_cls}">IEEE Limit &le; 2.0% (R/Y/B 48/30/22%)</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Worst Phase (Phase R Tail)</div><div class="kpi-value">{pf_mit_snap["bus_phase_r"][-1]:.4f} p.u.</div><span class="kpi-delta-neutral">Balanced: {pf_mit_snap["tail_voltage_pu"]:.4f} p.u.</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    buses = ["Substation (Bus 0)", "Bus 1", "Bus 2", "Bus 3", "Bus 4", "Tail-End (Bus 5)"]
    fig_bus = go.Figure()
    fig_bus.add_hline(y=1.05, line_dash="dash", line_color=T["danger"])
    fig_bus.add_trace(
        go.Scatter(
            x=buses,
            y=pf_base_snap["bus_voltages_pu"],
            mode="lines+markers",
            name="Unmitigated (LinDistFlow)",
            line=dict(color=T["danger"], width=2.5),
            marker=dict(size=8),
        )
    )
    fig_bus.add_trace(
        go.Scatter(
            x=buses,
            y=pf_mit_snap["bus_voltages_pu"],
            mode="lines+markers",
            name="With IEEE 1547 Volt-VAR + BESS",
            line=dict(color=T["accent"], width=3),
            marker=dict(size=8),
        )
    )
    fig_bus.add_trace(
        go.Scatter(
            x=buses,
            y=pf_mit_snap["bus_phase_r"],
            mode="lines+markers",
            name="Phase R (48% 1-Ph PV)",
            line=dict(color=T["solar"], width=2, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig_bus.add_trace(
        go.Scatter(
            x=buses,
            y=pf_mit_snap["bus_phase_b"],
            mode="lines+markers",
            name="Phase B (22% 1-Ph PV)",
            line=dict(color=T["load"], width=2, dash="dot"),
            marker=dict(size=6),
        )
    )
    fig_bus = style_plotly(fig_bus, height=290, y_title="Voltage (p.u.)")
    fig_bus.update_layout(
        title=dict(
            text=f"Radial Feeder Bus Snapshot at Peak Solar Hour ({sim_df.loc[peak_idx, 'timestamp'].strftime('%d %b, %H:%M IST')})",
            font=dict(size=14, color=T["text_primary"]),
        )
    )
    b_hi = round(max(1.06, float(max(sim_df.loc[peak_idx, "voltage_base_pu"], sim_df.loc[peak_idx, "voltage_mit_pu"])) + 0.012), 3)
    fig_bus.update_yaxes(range=[0.98, b_hi])
    st.plotly_chart(fig_bus, width="stretch", config={"displayModeBar": False, "responsive": True})

# ===========================================================================
# PAGE 4B: GRID OPS & IMPACT (Hosting Capacity, P2P, Rupee/CO2, Dispatch Log + CSV)
# ===========================================================================

    st.markdown('<div class="section-title">Bidirectional Power Flow &amp; Unidirectional Feeder Protection Health<span class="section-sub">Evaluates reverse power flow backfeeding into 11 kV / 415 V feeders designed for unidirectional protection relays.</span></div>', unsafe_allow_html=True)
    pr1, pr2, pr3, pr4 = st.columns(4)
    pr1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Reverse-Flow Hours (48h)</div>'
        f'<div class="kpi-value">{prot_metrics["reverse_hours_raw"]:.1f}h → {prot_metrics["reverse_hours_mit"]:.1f}h</div>'
        f'<span class="kpi-delta-good">Before vs After DER</span></div>',
        unsafe_allow_html=True,
    )
    pr2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Peak Reverse Export (% DT)</div>'
        f'<div class="kpi-value">{prot_metrics["peak_reverse_raw_pct_dt"]:.1f}% → {prot_metrics["peak_reverse_mit_pct_dt"]:.1f}%</div>'
        f'<span class="kpi-delta-neutral">{prot_metrics["peak_reverse_raw_kw"]:.0f} kW → {prot_metrics["peak_reverse_mit_kw"]:.0f} kW</span></div>',
        unsafe_allow_html=True,
    )
    pr3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Reverse Energy Absorbed</div>'
        f'<div class="kpi-value">{prot_metrics["reverse_energy_saved_kwh"]:.0f} kWh</div>'
        f'<span class="kpi-delta-good">Kept local via BESS + P2P</span></div>',
        unsafe_allow_html=True,
    )
    mit_cls = "kpi-delta-good" if "SAFE" in prot_metrics["protection_status_mit"] else "kpi-delta-warn"
    pr4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Relay Coordination Status</div>'
        f'<div class="kpi-value" style="font-size:1.25rem;">{prot_metrics["protection_status_mit"]}</div>'
        f'<span class="{mit_cls}">Was: {prot_metrics["protection_status_raw"]}</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Community BESS Dispatch &amp; State of Charge (SoC)<span class="section-sub">48-hour battery charging during midday solar surplus and discharging during evening peak or cloud-drop events.</span></div>', unsafe_allow_html=True)
    fig_b = go.Figure()
    fig_b.add_trace(go.Bar(x=sim_df["timestamp"], y=sim_df["bess_kw"], name="BESS Power (+Charge / -Discharge kW)", marker_color=T["load"]))
    fig_b.add_trace(go.Scatter(x=sim_df["timestamp"], y=sim_df["bess_soc_pct"], name="Battery SoC (%)", yaxis="y2", line=dict(color=T["accent"], width=3)))
    fig_b = style_plotly(fig_b, height=340, y_title="Power (kW)")
    fig_b.update_layout(yaxis2=dict(title="SoC (%)", overlaying="y", side="right", range=[0, 100], showgrid=False))
    st.plotly_chart(fig_b, width="stretch", config={"displayModeBar": False, "responsive": True})

elif page == "Grid Ops":
    st.markdown(
        f'<div class="subpage-header">'
        f'<div><div class="subpage-title">Feeder Hosting Capacity, Dispatch &amp; Operational Impact</div>'
        f'<div class="subpage-sub">Solar hosting headroom, P2P local sharing, ₹/CO₂ savings, and automated shift dispatch &middot; {selected_cluster}</div></div>'
        f'<span class="live-pill"><span class="live-dot"></span>Safe Headroom: +{hc_stats["safe_new_3kw_homes"]} Homes (3 kW)</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Financial, P2P & Carbon Impact Cards
    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">48-Hr Prosumer Bill Savings</div><div class="kpi-value">₹{impact_stats["prosumer_savings_48h_inr"]:,.0f}</div><span class="kpi-delta-good">~₹{impact_stats["monthly_projected_inr"]:,.0f} / month cluster est.</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Curtailment Revenue Saved</div><div class="kpi-value">₹{impact_stats["curtailment_saved_inr"]:,.0f}</div><span class="kpi-delta-good">Via BESS + P2P Local Routing</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">P2P Neighborhood Solar Shared</div><div class="kpi-value">{impact_stats["p2p_absorbed_kwh"]:,.0f} kWh</div><span class="kpi-delta-neutral">{"Active: Residential → Commercial/EV" if enable_p2p else "P2P Sharing Paused"}</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">CO₂ Emissions Avoided (48h)</div><div class="kpi-value">{impact_stats["co2_avoided_kg"]:,.0f} kg</div><span class="kpi-delta-good">≈ {impact_stats["trees_equiv"]} mature trees / yr</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Hosting Capacity Gauge + All-Cluster Safe Homes Table
    hc_col1, hc_col2 = st.columns([1.3, 1.7])
    with hc_col1:
        st.markdown('<div class="section-title">Cluster Solar Hosting Capacity Meter<span class="section-sub">Feeder thermal &amp; voltage utilization against the 1.05 p.u. ceiling.</span></div>', unsafe_allow_html=True)
        hc_axis_max = max(140, int((hc_stats["utilization_pct"] // 20 + 1) * 20))
        fig_hc = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=hc_stats["utilization_pct"],
                domain={"x": [0.03, 0.97], "y": [0.12, 0.86]},
                number={"suffix": "%", "font": {"color": T["text_primary"], "size": 48}},
                delta={"reference": 85, "font": {"size": 18}, "increasing": {"color": T["danger"]}, "decreasing": {"color": T["accent"]}},
                title={"text": f"Limit: {hc_stats['limiting_factor']}", "font": {"size": 17, "color": T["text_secondary"]}},
                gauge={
                    "axis": {"range": [0, hc_axis_max], "tickwidth": 1, "tickcolor": T["text_muted"], "tickfont": {"size": 13, "color": T["text_muted"]}},
                    "bar": {"color": T["accent"] if hc_stats["utilization_pct"] < 85 else T["danger"]},
                    "bgcolor": "rgba(255,255,255,0.35)",
                    "borderwidth": 1,
                    "bordercolor": T["glass_border"],
                    "steps": [
                        {"range": [0, 75], "color": "rgba(71, 124, 89, 0.22)"},
                        {"range": [75, 95], "color": "rgba(186, 135, 70, 0.26)"},
                        {"range": [95, hc_axis_max], "color": "rgba(199, 107, 74, 0.30)"},
                    ],
                    "threshold": {"line": {"color": T["danger"], "width": 3}, "thickness": 0.78, "value": 100},
                },
            )
        )
        fig_hc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=540,
            margin=dict(l=30, r=30, t=70, b=36),
        )
        st.plotly_chart(fig_hc, width="stretch", config={"displayModeBar": False, "responsive": True})

    with hc_col2:
        st.markdown('<div class="section-title">Bhubaneswar Cluster Hosting Headroom (OERC ≤10 kW Rule)<span class="section-sub">Safe spare kWp capacity and additional 3 kW residential connections per cluster.</span></div>', unsafe_allow_html=True)
        hc_rows_html = []
        for cname, cfg in CLUSTERS.items():
            c_sim = simulate_feeder_and_mitigation(
                weather_df, cfg, xgb_model, sldc_live["tpcodl_demand_mw"],
                cloud_drop_pct, cloud_hour, enable_bess, float(bess_kwh),
                enable_volt_var, export_cap_pct, enable_dr, enable_p2p,
            )
            chc = compute_hosting_capacity(cfg, c_sim)
            p_cls = "status-crit" if chc["utilization_pct"] >= 95 else ("status-warn" if chc["utilization_pct"] >= 75 else "status-ok")
            hc_rows_html.append(
                f'<tr>'
                f'<td><strong>{cname.split(" (")[0]}</strong></td>'
                f'<td class="gt-num">{chc["installed_kwp"]:.0f} / {chc["max_safe_kwp"]:.0f} kWp</td>'
                f'<td><span class="status-pill {p_cls}">{chc["utilization_pct"]:.0f}% Used</span></td>'
                f'<td class="gt-num">+{chc["remaining_kwp"]:.0f} kWp</td>'
                f'<td class="gt-num">+{chc["safe_new_3kw_homes"]} homes</td>'
                f'</tr>'
            )
        st.markdown(
            '<div class="glass-table-wrap"><table class="glass-table">'
            '<thead><tr><th>Cluster</th><th>Installed / Safe Max</th><th>Utilization</th><th>Headroom</th><th>Safe New 3kW Homes</th></tr></thead>'
            f'<tbody>{"".join(hc_rows_html)}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    # Automated TPCODL Dispatch Log + 1-Click CSV Download
    hdr_l, hdr_r = st.columns([3, 1])
    with hdr_l:
        st.markdown('<div class="section-title">Automated TPCODL Grid-Ops Dispatch Log<span class="section-sub">Control commands generated from 48-hour forecast, 1.05 p.u. voltage thresholds, and storm detection.</span></div>', unsafe_allow_html=True)
    with hdr_r:
        st.download_button(
            label="Download Shift Report (CSV)",
            data=dispatch_df.to_csv(index=False).encode("utf-8"),
            file_name=f"tpcodl_dispatch_{selected_cluster.split(' ')[0].lower()}.csv",
            mime="text/csv",
            width="stretch",
        )
        brief_html = (
            f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>TPCODL Executive Grid Brief</title>"
            f"<style>body{{font-family:Arial,sans-serif;max-width:800px;margin:28px auto;color:#0F172A;}}"
            f"h1{{color:#0D9488;}}table{{width:100%;border-collapse:collapse;margin:14px 0;}}"
            f"th,td{{border:1px solid #CBD5E1;padding:8px;text-align:left;}}th{{background:#F1F5F9;}}</style></head>"
            f"<body><h1>SuryaGrid Bhubaneswar — TPCODL Executive Grid Brief</h1>"
            f"<p><b>Cluster:</b> {selected_cluster} ({cluster_cfg['solar_kwp']:.0f} kWp / {cluster_cfg['dt_kva']:.0f} kVA DT)</p>"
            f"<table><tr><th>Metric</th><th>48-Hour Value</th></tr>"
            f"<tr><td>Peak Mitigated Voltage</td><td>{float(sim_df['voltage_mit_pu'].max()):.3f} p.u.</td></tr>"
            f"<tr><td>Safe New 3 kW Homes Headroom</td><td>+{hc_stats['safe_new_3kw_homes']} homes</td></tr>"
            f"<tr><td>Prosumer Savings (48h)</td><td>₹{impact_stats['prosumer_savings_48h_inr']:,.0f}</td></tr>"
            f"<tr><td>CO2 Avoided (48h)</td><td>{impact_stats['co2_avoided_kg']:,.0f} kg</td></tr>"
            f"</table></body></html>"
        )
        st.download_button(
            label="Executive Grid Brief (Print/HTML)",
            data=brief_html.encode("utf-8"),
            file_name=f"tpcodl_executive_brief_{selected_cluster.split(' ')[0].lower()}.html",
            mime="text/html",
            width="stretch",
        )

    d_rows = []
    for _, r in dispatch_df.iterrows():
        sev = r["Severity"]
        s_cls = "status-crit" if sev == "CRITICAL" else ("status-warn" if sev == "WARNING" else "status-ok")
        d_rows.append(
            f'<tr>'
            f'<td class="gt-num">{r["Timestamp"]}</td>'
            f'<td><span class="status-pill {s_cls}">{sev}</span></td>'
            f'<td>{r["Grid Trigger"]}</td>'
            f'<td><strong>{r["Automated TPCODL Action"]}</strong></td>'
            f'<td class="gt-num">{r["Post-Action Voltage"]}</td>'
            f'</tr>'
        )
    st.markdown(
        '<div class="glass-table-wrap"><table class="glass-table">'
        '<thead><tr><th>Time</th><th>Severity</th><th>Detected Grid Trigger</th><th>Automated TPCODL Command</th><th>Result Voltage</th></tr></thead>'
        f'<tbody>{"".join(d_rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # PREVENTIVE GRID CONTROL CONSOLE (DERMS / ADMS SUPERVISORY LAYER)
    # -----------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Preventive Grid Control Console (DERMS / ADMS Layer)'
        '<span class="section-sub">4-Tier preventive dispatch (Volt-VAR, BESS, OLTC, Inverter Curtailment) with 60s Watchdog failsafe &amp; Human-in-the-Loop approval. Primary breaker tripping stays strictly on hardware ANSI 59/27 relays.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    _default_v = round(float(sim_df["voltage_mit_pu"].max()), 3)
    _default_ramp = round(float(sim_df["solar_kw"].diff().abs().max() / 60.0), 1) if "solar_kw" in sim_df.columns else 4.0

    # Quick scenario presets for live demo
    _preset_cols = st.columns(5)
    if _preset_cols[0].button("Cluster Live Forecast", width="stretch", key="derms_p_live"):
        st.session_state.derms_test_v = _default_v
        st.session_state.derms_test_ramp = _default_ramp
        st.session_state.derms_test_hb = 2
    if _preset_cols[1].button("Tier 1 Soft (1.042 p.u.)", width="stretch", key="derms_p_t1"):
        st.session_state.derms_test_v = 1.042
        st.session_state.derms_test_ramp = 5.5
        st.session_state.derms_test_hb = 2
    if _preset_cols[2].button("Tier 2 OLTC (1.062 p.u.)", width="stretch", key="derms_p_t2"):
        st.session_state.derms_test_v = 1.062
        st.session_state.derms_test_ramp = 9.0
        st.session_state.derms_test_hb = 2
    if _preset_cols[3].button("Tier 3 HITL (1.085 p.u.)", width="stretch", key="derms_p_t3"):
        st.session_state.derms_test_v = 1.085
        st.session_state.derms_test_ramp = 14.0
        st.session_state.derms_test_hb = 2
    if _preset_cols[4].button("Watchdog Timeout (75s)", width="stretch", key="derms_p_wd"):
        st.session_state.derms_test_v = 1.060
        st.session_state.derms_test_ramp = 6.0
        st.session_state.derms_test_hb = 75

    _ctrl1, _ctrl2, _ctrl3, _ctrl4 = st.columns(4)
    with _ctrl1:
        derms_v = st.slider(
            "Tail-End Voltage (p.u.)",
            min_value=0.88,
            max_value=1.12,
            value=float(st.session_state.get("derms_test_v", _default_v)),
            step=0.002,
            key="derms_slider_v",
        )
    with _ctrl2:
        derms_ramp = st.slider(
            "Solar Ramp Rate (kW/min)",
            min_value=-20.0,
            max_value=20.0,
            value=float(st.session_state.get("derms_test_ramp", _default_ramp)),
            step=0.5,
            key="derms_slider_ramp",
        )
    with _ctrl3:
        derms_soc = st.slider("Feeder BESS SoC (%)", min_value=10, max_value=95, value=55, step=5, key="derms_slider_soc")
    with _ctrl4:
        derms_hb = st.slider(
            "Watchdog Heartbeat Age (sec)",
            min_value=0,
            max_value=90,
            value=int(st.session_state.get("derms_test_hb", 2)),
            step=1,
            key="derms_slider_hb",
        )

    _bus = st.session_state.derms_bus
    _audit = st.session_state.derms_audit
    _eval = evaluate_preventive_control(
        cluster_name=selected_cluster,
        voltage_pu=derms_v,
        ramp_kw_per_min=derms_ramp,
        solar_kwp=float(cluster_cfg["solar_kwp"]),
        bess_soc_pct=float(derms_soc),
        oltc_tap=int(_bus.oltc_tap),
        heartbeat_age_sec=float(derms_hb),
    )
    _cmds = _eval["commands"]

    _tier_pill = (
        "status-crit" if _eval["tier"] == 3 else (
            "status-warn" if _eval["tier"] in (2, -1) else "status-ok"
        )
    )
    _wd_txt = f"OK ({derms_hb}s / 60s)" if _eval["watchdog_ok"] else f"TIMEOUT ({derms_hb}s > 60s) — LOCAL FAILSAFE"
    _hw_txt = _eval["hardware_relay_status"].replace("_", " ")

    st.markdown(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Active Control Tier</div>'
        f'<div class="kpi-value" style="font-size:1.15rem;"><span class="status-pill {_tier_pill}">{_eval["tier_label"]}</span></div>'
        f'<span class="kpi-delta-neutral">Mode: {_eval["execution_mode"]}</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Projected Post-Action Voltage</div>'
        f'<div class="kpi-value">{_eval["projected_voltage_pu"]:.3f} p.u.</div>'
        f'<span class="kpi-delta-good">From {derms_v:.3f} p.u. | OLTC Tap: {_cmds["oltc_target_tap"]:+d}</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Watchdog Heartbeat</div>'
        f'<div class="kpi-value" style="font-size:1.15rem;">{"HEALTHY" if _eval["watchdog_ok"] else "FAILSAFE"}</div>'
        f'<span class="kpi-delta-neutral">{_wd_txt}</span></div>'
        f'<div class="kpi-card"><div class="kpi-label">Hardware Relay Boundary</div>'
        f'<div class="kpi-value" style="font-size:1.05rem;">ANSI 59/27</div>'
        f'<span class="kpi-delta-neutral">{_hw_txt} (No SW Trip)</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if _eval["tier"] == 3 and "TRIP_ZONE" in _eval["hardware_relay_status"]:
        st.error(_eval["summary"])
    elif _eval["tier"] in (2, 3, -1):
        st.warning(_eval["summary"])
    else:
        st.info(_eval["summary"])

    # Operator Action Bar (HITL Approve / Reject / Auto-Dispatch)
    _op_c1, _op_c2, _op_c3, _op_c4 = st.columns([1.4, 1.1, 1.2, 1.0])
    with _op_c1:
        _op_id = st.text_input("Substation Operator ID", value="TPCODL-OPS-01", key="derms_op_id")
    with _op_c2:
        _proto = st.selectbox("Control Transport", ["VIRTUAL_SIM", "MODBUS_TCP", "MQTT"], key="derms_proto")
    with _op_c3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        _btn_lbl = (
            "Trigger Watchdog Failsafe Revert"
            if not _eval["watchdog_ok"]
            else ("Approve & Dispatch (HITL)" if _eval["requires_operator_approval"] else "Dispatch Soft Auto-Control")
        )
        if st.button(_btn_lbl, type="primary", width="stretch", key="derms_exec_approve"):
            _res = execute_derms_command(_eval, _bus, _audit, operator_id=_op_id, decision="APPROVE", protocol=_proto)
            st.success(
                f'[{_res["status"]}] Dispatched via {_proto} | Device ACK: {_res["ack"]["ack_status"]} '
                f'({_res["ack"]["ack_latency_ms"]} ms) | Audit ID: {_res["audit_entry"]["command_id"]}'
            )
    with _op_c4:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Reject / Hold", width="stretch", key="derms_exec_reject"):
            _res = execute_derms_command(_eval, _bus, _audit, operator_id=_op_id, decision="REJECT", protocol=_proto)
            st.warning(f'Command rejected by {_op_id} and logged (Audit ID: {_res["audit_entry"]["command_id"]}).')

    # Virtual Device State Table + Protocol Payloads
    _snap = _bus.snapshot()
    st.markdown(
        '<div class="glass-table-wrap"><table class="glass-table">'
        '<thead><tr><th>Field Asset (Virtual HIL Bus)</th><th>Industrial Protocol</th><th>Live Setpoint / State</th><th>Safety / Failsafe Mode</th></tr></thead>'
        '<tbody>'
        f'<tr><td><strong>INV-CLUSTER-01</strong> (Smart Inverters)</td><td>{_snap["INV-CLUSTER-01"]["protocol"]}</td>'
        f'<td class="gt-num">WMax: {_snap["INV-CLUSTER-01"]["wmax_limit_pct"]:.1f}% | Q: {_snap["INV-CLUSTER-01"]["volt_var_q_kvar"]:+.1f} kVAR</td>'
        f'<td><span class="status-pill {"status-warn" if _snap["watchdog_failsafe_active"] else "status-ok"}">{_snap["INV-CLUSTER-01"]["mode"]}</span></td></tr>'
        f'<tr><td><strong>BESS-FEEDER-01</strong> (Feeder Storage)</td><td>{_snap["BESS-FEEDER-01"]["protocol"]}</td>'
        f'<td class="gt-num">{_snap["BESS-FEEDER-01"]["active_power_cmd_kw"]:+.1f} kW</td>'
        f'<td>{_snap["BESS-FEEDER-01"]["mode"]}</td></tr>'
        f'<tr><td><strong>OLTC-DT-01</strong> (11/0.415 kV Transformer)</td><td>{_snap["OLTC-DT-01"]["protocol"]}</td>'
        f'<td class="gt-num">Tap {_snap["OLTC-DT-01"]["tap_position"]:+d} ({_snap["OLTC-DT-01"]["tap_voltage_offset_pct"]:+.2f}%)</td>'
        f'<td><span class="status-pill status-ok">Breaker Locked to HW Relay</span></td></tr>'
        '</tbody></table></div>',
        unsafe_allow_html=True,
    )

    with st.expander("Modbus TCP Register Map, MQTT JSON Payload & On-Premise Deployment Architecture", expanded=False):
        _pcol1, _pcol2 = st.columns(2)
        with _pcol1:
            st.caption("SunSpec Modbus TCP Holding Registers")
            st.code(json.dumps(_eval["protocols"]["modbus_tcp"], indent=2), language="json")
        with _pcol2:
            st.caption("MQTT Edge Broker Payload (ESP32 HIL Compatible)")
            st.code(json.dumps(_eval["protocols"]["mqtt"], indent=2), language="json")
        st.caption(
            "Deployment Reality: Streamlit Community Cloud runs in a public cloud sandbox and never connects directly to live substation "
            "Modbus TCP ports. In production, derms_controller.py + api.py run on an on-premise substation edge IPC behind the utility OT firewall. "
            "For hackathon hardware demos, flash hardware/esp32_derms_node.ino to an ESP32 subscribed to the MQTT topic above."
        )

    # Immutable Hash-Chained Command Audit Log
    _audit_entries = _audit.get_entries(limit=15)
    _chain_ok = _audit.verify_chain_integrity()
    if _audit_entries:
        _aud_rows = "".join(
            f'<tr>'
            f'<td class="gt-num">{e["command_id"]}</td>'
            f'<td class="gt-num">{e["timestamp_ist"][11:19]}</td>'
            f'<td>T{e["tier"]}</td>'
            f'<td><strong>{e["operator_id"]}</strong></td>'
            f'<td><span class="status-pill {"status-ok" if e["approval_status"] in ("AUTO_EXECUTED", "APPROVED") else "status-warn"}">{e["approval_status"]}</span></td>'
            f'<td>{e["protocol"]}</td>'
            f'<td class="gt-num">{e["pre_voltage_pu"]:.3f} → {e["post_voltage_pu"]:.3f} p.u.</td>'
            f'<td class="gt-num">{"ACK " + str(e["ack_latency_ms"]) + "ms" if e["device_ack"] else "NO_ACK"}</td>'
            f'<td class="gt-num"><code>{e["entry_hash"][:10]}…</code></td>'
            f'</tr>'
            for e in _audit_entries
        )
        st.markdown(
            f'<div class="section-title">Immutable DERMS Command Audit Log '
            f'<span class="section-sub">SHA-256 hash-chained log &middot; Chain Integrity: {"VERIFIED" if _chain_ok else "TAMPERED"}</span></div>'
            f'<div class="glass-table-wrap"><table class="glass-table">'
            f'<thead><tr><th>Cmd ID</th><th>Time (IST)</th><th>Tier</th><th>Operator</th><th>Status</th><th>Protocol</th><th>Voltage Effect</th><th>Device ACK</th><th>SHA-256</th></tr></thead>'
            f'<tbody>{_aud_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )

    # Physics-Residual Anomaly & Soiling Detector Panel
    st.markdown('<div class="section-title">Physics-Residual Anomaly &amp; Inverter Fault Detector<span class="section-sub">Z-score residual check (Actual vs. pvlib Physics) flagging inverter trips, clipping, and panel soiling.</span></div>', unsafe_allow_html=True)
    a_rows = []
    for _, ar in anomaly_df.iterrows():
        is_ok = "Healthy" in str(ar["Anomaly Type"])
        acls = "status-ok" if is_ok else ("status-crit" if "Trip" in str(ar["Anomaly Type"]) else "status-warn")
        a_rows.append(
            f'<tr>'
            f'<td class="gt-num">{ar["Timestamp"]}</td>'
            f'<td><span class="status-pill {acls}">{ar["Anomaly Type"]}</span></td>'
            f'<td class="gt-num">{ar["Residual (kW)"]:+.1f} kW</td>'
            f'<td class="gt-num">{ar["Z-Score"]:+.2f}σ</td>'
            f'<td>{ar["Recommended Action"]}</td>'
            f'</tr>'
        )
    st.markdown(
        '<div class="glass-table-wrap"><table class="glass-table">'
        '<thead><tr><th>Time</th><th>Detected Pattern</th><th>Physics Residual</th><th>Z-Score</th><th>Maintenance Ticket</th></tr></thead>'
        f'<tbody>{"".join(a_rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )

# ===========================================================================
# PAGE 4B2: CHECK YOUR BHUBANESWAR HOME (DEDICATED PROSUMER PAGE)
# ===========================================================================

    # Supabase Cloud Persistence: Save & Review Feeder Simulation Runs
    st.markdown('<div class="section-title">Saved Cloud Simulation History</div>', unsafe_allow_html=True)
    if st.session_state.auth_user and st.session_state.auth_token:
        if st.button("Save Current Cluster Run", type="primary"):
            ok_s, msg_s = save_grid_snapshot(
                st.session_state.auth_token,
                st.session_state.auth_user["id"],
                selected_cluster,
                float(sim_df["voltage_mit_pu"].max()),
                max(0.0, float(sim_df["reverse_mit_kw"].max())),
                bess_kwh if enable_bess else 0.0,
                cloud_drop_pct,
            )
            if ok_s:
                st.success(msg_s)
            else:
                st.warning(msg_s)
        snaps = fetch_user_snapshots(st.session_state.auth_token, st.session_state.auth_user["id"])
        if snaps:
            snap_rows = "".join(
                f'<tr><td>{str(r.get("created_at", ""))[:19].replace("T", " ")}</td>'
                f'<td><strong>{r.get("cluster_name", "")}</strong></td>'
                f'<td class="gt-num">{r.get("peak_voltage_pu", "")} p.u.</td>'
                f'<td class="gt-num">{r.get("peak_reverse_kw", "")} kW</td>'
                f'<td class="gt-num">{r.get("bess_kwh", "")} kWh</td>'
                f'<td class="gt-num">{r.get("cloud_drop_pct", 0)}%</td></tr>'
                for r in snaps
            )
            st.markdown(
                '<div class="glass-table-wrap"><table class="glass-table">'
                '<thead><tr><th>Saved At (UTC)</th><th>Cluster</th><th>Peak Voltage</th><th>Peak Reverse</th><th>BESS</th><th>Cloud Drop</th></tr></thead>'
                f'<tbody>{snap_rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("No saved simulation snapshots yet. Click 'Save Current Cluster Run' above to store your first run.")
    else:
        st.info("You are in Guest Demo Mode. Sign in from the top-right account icon to save and view your Bhubaneswar feeder simulation history.")

    with st.expander("Verified Public Odisha Government & Live Weather Sources", expanded=False):
        st.markdown(
            f'<div class="subpage-header">'
            f'<div><div class="subpage-title">Verified Public Odisha Government &amp; Live Weather Sources</div>'
            f'<div class="subpage-sub">All live telemetry, weather forecasts, and regulatory benchmarks integrated into SuryaGrid</div></div>'
            f'<span class="live-pill"><span class="live-dot"></span>{sldc_live["status"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
    <div class="glass-table-wrap"><table class="glass-table">
    <thead><tr><th>Data Layer</th><th>Official Public Source</th><th>Live / Verified Value Used</th></tr></thead>
    <tbody>
    <tr><td><strong>Live Odisha Grid Telemetry</strong></td><td><a href="https://sldcorissa.org.in/" target="_blank">SLDC Odisha (Govt. of Odisha)</a></td><td>Frequency: <strong>{sldc_live['frequency_hz']:.2f} Hz</strong>, State Demand: <strong>{sldc_live['state_demand_mw']:.1f} MW</strong>, TPCODL Demand: <strong>{sldc_live['tpcodl_demand_mw']:.1f} MW</strong></td></tr>
    <tr><td><strong>Live 2-Day Weather Forecast</strong></td><td><a href="https://open-meteo.com/en/docs/satellite-radiation-api" target="_blank">Open-Meteo Satellite &amp; Forecast API</a></td><td>Real-time 48-hr GHI, DNI, DHI, Cloud Cover &amp; Temperature for Bhubaneswar clusters</td></tr>
    <tr><td><strong>Historical ML Training Data</strong></td><td><a href="https://open-meteo.com/en/docs/historical-weather-api" target="_blank">Open-Meteo ERA5 Historical Archive</a></td><td>Past 90 days of real hourly Bhubaneswar irradiance &amp; weather ({ml_metrics['train_rows'] + ml_metrics['test_rows']} hours)</td></tr>
    <tr><td><strong>Bhubaneswar–Cuttack Govt Rooftop PV</strong></td><td>GEDCOL (Odisha Assembly Data, Mar 2025)</td><td><strong>{odisha_bench['gedcol_bbsr_ctc_kw']:.2f} kW</strong> across <strong>{odisha_bench['gedcol_bbsr_ctc_buildings']}</strong> public buildings</td></tr>
    <tr><td><strong>Odisha Residential Rooftop Boom</strong></td><td>Energy Dept., Govt. of Odisha (PM Surya Ghar, Nov 2026)</td><td><strong>{odisha_bench['pm_surya_ghar_odisha_homes']:,}</strong> residential rooftop solar installations</td></tr>
    <tr><td><strong>State Rooftop &amp; Net Metering Rules</strong></td><td><a href="https://www.orierc.org/" target="_blank">OERC</a> &amp; <a href="https://oredaodisha.com/" target="_blank">OREDA</a></td><td>Net metering up to <strong>{odisha_bench['oerc_net_metering_cap_kw']} kW</strong>; no feasibility study up to <strong>{odisha_bench['oerc_no_feasibility_limit_kw']} kW</strong>; hybrid inverters permitted</td></tr>
    </tbody></table></div>
    """,
            unsafe_allow_html=True,
        )
        st.info(
            "Transparency Note: Because TPCODL does not publish individual street-level 11 kV feeder smart-meter telemetry publicly, "
            "this dashboard combines live SLDC Odisha demand, live 2-day Open-Meteo irradiance, and 90-day real ERA5 weather with cluster "
            "capacities calibrated to GEDCOL, OREDA, and PM Surya Ghar Odisha public records."
        )

elif page == "Data Archive":
    st.markdown(
        f'<div class="subpage-header">'
        f'<div><div class="subpage-title">15-Minute Feeder Telemetry Archive</div>'
        f'<div class="subpage-sub">Enter any date, start time, and duration to inspect exact 15-minute solar, load, reverse-flow &amp; voltage records</div></div>'
        f'<span class="live-pill"><span class="live-dot"></span>Auto-Archived Every 15 Min</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">Select Date, Start Time &amp; Time Period'
        '<span class="section-sub">Pick any Bhubaneswar feeder area, past or current date, start time (IST), and duration window — matching 15-minute records load automatically.</span></div>',
        unsafe_allow_html=True,
    )

    ist_tz = timezone(timedelta(hours=5, minutes=30))
    ist_now = datetime.now(ist_tz)
    q_c1, q_c2, q_c3, q_c4 = st.columns([1.45, 0.95, 0.9, 1.0])
    with q_c1:
        arch_cluster = st.selectbox(
            "Feeder Cluster",
            list(CLUSTERS.keys()),
            index=list(CLUSTERS.keys()).index(selected_cluster),
            key="arch_cluster_sel",
        )
    with q_c2:
        arch_date = st.date_input(
            "Start Date",
            value=ist_now.date(),
            min_value=(ist_now - timedelta(days=90)).date(),
            max_value=(ist_now + timedelta(days=2)).date(),
            key="arch_date_inp",
        )
    with q_c3:
        default_t = datetime(2026, 1, 1, 6, 0).time()
        arch_time = st.time_input("Start Time (IST)", value=default_t, step=timedelta(minutes=15), key="arch_time_inp")
    with q_c4:
        dur_map = {
            "1 Hour (4 records)": 1,
            "3 Hours (12 records)": 3,
            "6 Hours (24 records)": 6,
            "12 Hours (48 records)": 12,
            "24 Hours (96 records)": 24,
            "48 Hours (192 records)": 48,
        }
        dur_label = st.selectbox("Time Period", list(dur_map.keys()), index=3, key="arch_dur_sel")
        dur_hrs = dur_map[dur_label]

    start_dt = datetime.combine(arch_date, arch_time, tzinfo=ist_tz)
    end_dt = start_dt + timedelta(hours=dur_hrs)
    expected_rows = max(4, dur_hrs * 4)

    # 1. Try Cloud Database first
    rows_db, _ = query_15min_telemetry_range(arch_cluster, start_dt.isoformat(), end_dt.isoformat())
    data_origin = "Cloud Telemetry Database"

    # 2. If database doesn't yet have full coverage for this date/time window,
    #    automatically reconstruct from real Open-Meteo ERA5/15-min archive + feeder physics & save to DB!
    if len(rows_db) < max(2, expected_rows // 2):
        arch_cfg = CLUSTERS[arch_cluster]
        w_hist, w_src = fetch_15min_weather_for_date_range(
            arch_cfg["lat"],
            arch_cfg["lon"],
            start_dt.strftime("%Y-%m-%d"),
            end_dt.strftime("%Y-%m-%d"),
        )
        sim_hist = simulate_feeder_and_mitigation(
            w_hist,
            arch_cfg,
            xgb_model,
            float(sldc_live["tpcodl_demand_mw"]),
            0,
            13,
            bool(enable_bess),
            float(bess_kwh),
            bool(enable_volt_var),
            int(export_cap_pct),
            bool(enable_dr),
            bool(enable_p2p),
        )
        # Filter strictly to exact requested [start_dt, end_dt] in IST
        s_naive = pd.Timestamp(start_dt.replace(tzinfo=None))
        e_naive = pd.Timestamp(end_dt.replace(tzinfo=None))
        win_df = sim_hist[(sim_hist["timestamp"] >= s_naive) & (sim_hist["timestamp"] <= e_naive)].copy()
        if len(win_df) > 0:
            # Automatically archive these 15-min rows into the cloud database so future queries hit DB directly
            sync_48hr_15min_records_to_db(arch_cluster, win_df, sldc_live)
            rows_db = [_row_to_telemetry_payload(r, arch_cluster, sldc_live) for _, r in win_df.iterrows()]
            data_origin = f"Archived to Cloud DB ({w_src})"

    if rows_db:
        hist_df = pd.DataFrame(rows_db)
        hist_df["ts_ist"] = pd.to_datetime(hist_df["recorded_at"], utc=True).dt.tz_convert("Asia/Kolkata")
        hist_df["time_label"] = hist_df["ts_ist"].dt.strftime("%d %b %H:%M")

        st.markdown(
            f'<div class="section-title">Retrieved 15-Minute Telemetry ({len(hist_df)} Records)'
            f'<span class="section-sub">{arch_cluster} &middot; {start_dt.strftime("%d %b %Y %H:%M")} to {end_dt.strftime("%d %b %Y %H:%M IST")} &middot; Source: {data_origin}</span></div>',
            unsafe_allow_html=True,
        )
        ak1, ak2, ak3, ak4 = st.columns(4)
        ak1.markdown(f'<div class="kpi-card"><div class="kpi-label">15-Min Records</div><div class="kpi-value">{len(hist_df)}</div><span class="kpi-delta-good">{dur_hrs}-Hr Exact Window</span></div>', unsafe_allow_html=True)
        ak2.markdown(f'<div class="kpi-card"><div class="kpi-label">Peak Solar Generation</div><div class="kpi-value">{hist_df["solar_kw"].max():.1f} kW</div><span class="kpi-delta-neutral">Avg: {hist_df["solar_kw"].mean():.1f} kW</span></div>', unsafe_allow_html=True)
        ak3.markdown(f'<div class="kpi-card"><div class="kpi-label">Peak Feeder Voltage</div><div class="kpi-value">{hist_df["voltage_pu"].max():.3f} p.u.</div><span class="{"kpi-delta-warn" if hist_df["voltage_pu"].max() > 1.05 else "kpi-delta-good"}">Min: {hist_df["voltage_pu"].min():.3f} p.u.</span></div>', unsafe_allow_html=True)
        ak4.markdown(f'<div class="kpi-card"><div class="kpi-label">Peak Reverse Flow</div><div class="kpi-value">{max(0.0, float(hist_df["reverse_flow_kw"].max())):.1f} kW</div><span class="kpi-delta-neutral">Avg Cloud: {hist_df["cloud_cover_pct"].mean():.0f}%</span></div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">Historical Power &amp; Voltage Timeline'
            '<span class="section-sub">15-minute solar generation, feeder demand, reverse flow, and voltage profile for the exact selected time period.</span></div>',
            unsafe_allow_html=True,
        )
        fig_arch = go.Figure()
        fig_arch.add_trace(go.Scatter(x=hist_df["ts_ist"], y=hist_df["solar_kw"], name="Solar PV (kW)", line=dict(color=T["solar"], width=2.5), fill="tozeroy", fillcolor="rgba(200,125,40,0.12)"))
        fig_arch.add_trace(go.Scatter(x=hist_df["ts_ist"], y=hist_df["load_kw"], name="Gross Load (kW)", line=dict(color=T["load"], width=2.2)))
        fig_arch.add_trace(go.Scatter(x=hist_df["ts_ist"], y=hist_df["reverse_flow_kw"], name="Reverse Flow (kW)", line=dict(color=T["danger"], width=2, dash="dash")))
        st.plotly_chart(style_plotly(fig_arch, height=350, y_title="Power (kW)"), width="stretch", config={"displayModeBar": False, "responsive": True})

        fig_arch_v = go.Figure()
        fig_arch_v.add_trace(go.Scatter(x=hist_df["ts_ist"], y=hist_df["voltage_pu"], name="Feeder Voltage (p.u.)", line=dict(color=T["accent"], width=2.6)))
        fig_arch_v.add_hline(y=1.05, line_dash="dot", line_color=T["danger"], annotation_text="1.05 p.u. Limit")
        fig_arch_v.add_hline(y=0.95, line_dash="dot", line_color=T["danger"], annotation_text="0.95 p.u. Limit")
        st.plotly_chart(style_plotly(fig_arch_v, height=280, y_title="Voltage (p.u.)"), width="stretch", config={"displayModeBar": False, "responsive": True})

        st.markdown(
            '<div class="section-title">15-Minute Recorded Telemetry Log'
            '<span class="section-sub">Complete timestamped 15-minute records for the selected window with CSV export.</span></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download Selected Period CSV",
            data=hist_df[["time_label", "cluster_name", "solar_kw", "load_kw", "reverse_flow_kw", "voltage_pu", "bess_kw", "ghi_wm2", "cloud_cover_pct", "temp_c"]].to_csv(index=False).encode("utf-8"),
            file_name=f"suryagrid_archive_{arch_date.strftime('%Y%m%d')}_{dur_hrs}h.csv",
            mime="text/csv",
        )
        t_rows = "".join(
            f'<tr><td class="gt-num">{r["time_label"]}</td>'
            f'<td class="gt-num">{r["solar_kw"]:.1f}</td>'
            f'<td class="gt-num">{r["load_kw"]:.1f}</td>'
            f'<td class="gt-num">{r["reverse_flow_kw"]:.1f}</td>'
            f'<td class="gt-num"><strong>{r["voltage_pu"]:.3f}</strong></td>'
            f'<td class="gt-num">{r["bess_kw"]:.1f}</td>'
            f'<td class="gt-num">{r["ghi_wm2"]:.0f}</td>'
            f'<td class="gt-num">{r["cloud_cover_pct"]:.0f}%</td>'
            f'<td class="gt-num">{r["temp_c"]:.1f}°C</td></tr>'
            for _, r in hist_df.iterrows()
        )
        st.markdown(
            '<div class="glass-table-wrap"><table class="glass-table">'
            '<thead><tr><th>Time (IST)</th><th>Solar (kW)</th><th>Load (kW)</th><th>Reverse (kW)</th><th>Voltage (p.u.)</th><th>BESS (kW)</th><th>GHI</th><th>Cloud</th><th>Temp</th></tr></thead>'
            f'<tbody>{t_rows}</tbody></table></div>',
            unsafe_allow_html=True,
        )

else:
    # PAGE 5: CITIZEN & AI HUB (Redesigned Botanical Suite)
    with st.container(key="citizen_subnav"):
        sub_cols = st.columns(3)
        for sc, sname in zip(sub_cols, ["Home Checker", "Govt Schemes", "AI Advisor"]):
            stype = "primary" if st.session_state.citizen_subtab == sname else "secondary"
            sc.button(
                sname,
                key=f"csub_{sname}",
                type=stype,
                width="stretch",
                on_click=_set_citizen_subtab,
                args=(sname,),
            )

    if st.session_state.citizen_subtab == "Home Checker":
        st.markdown(
            f'<div class="subpage-header">'
            f'<div><div class="subpage-title">Bhubaneswar Home Rooftop Solar &amp; Subsidy Calculator</div>'
            f'<div class="subpage-sub">PM Surya Ghar central + Odisha top-up savings, payback period &amp; OERC feeder safety check</div></div>'
            f'<span class="live-pill"><span class="live-dot"></span>OERC &le;10 kW Instant Approval</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-title">Enter Your Home Details</div>', unsafe_allow_html=True)
        c_in1, c_in2, c_in3 = st.columns([1.4, 1, 1])
        with c_in1:
            home_area = st.selectbox("Bhubaneswar Feeder Area", list(CLUSTERS.keys()), index=list(CLUSTERS.keys()).index(selected_cluster), key="hc_area_sel")
        with c_in2:
            home_kw = st.number_input("Planned Rooftop Solar Size (kW)", min_value=1.0, max_value=20.0, value=3.0, step=1.0, key="hc_kw_inp")
        with c_in3:
            curr_bill = st.number_input("Current Monthly Electricity Bill (₹)", min_value=500, max_value=25000, value=3200, step=200, key="hc_bill_inp")

        h_cfg = CLUSTERS[home_area]
        h_sim = simulate_feeder_and_mitigation(
            weather_df, h_cfg, xgb_model, sldc_live["tpcodl_demand_mw"],
            cloud_drop_pct, cloud_hour, enable_bess, float(bess_kwh),
            enable_volt_var, export_cap_pct, enable_dr, enable_p2p,
        )
        h_hc = compute_hosting_capacity(h_cfg, h_sim)
        home_res = evaluate_prosumer_home(home_area, h_cfg, h_hc, float(home_kw))

        state_topup = 60000 if home_kw >= 3 else int(20000 * home_kw)
        est_sys_cost = int(home_kw * 58000)
        net_cost = max(0, est_sys_cost - home_res["central_subsidy_inr"] - state_topup)
        payback_yrs = round(net_cost / max(1.0, home_res["monthly_savings_inr"] * 12.0), 1)
        new_bill = max(0, int(curr_bill - home_res["monthly_savings_inr"]))
        v_cls = "kpi-delta-good" if home_res["safe_flag"] else "kpi-delta-warn"

        st.markdown('<div class="section-title">Subsidy, Savings &amp; Grid Safety Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="kpi-grid">'
            f'<div class="kpi-card"><div class="kpi-label">Combined Subsidy Benefit</div><div class="kpi-value">₹{home_res["central_subsidy_inr"] + state_topup:,}</div><span class="kpi-delta-good">₹{home_res["central_subsidy_inr"]:,} Central + ₹{state_topup:,} Odisha</span></div>'
            f'<div class="kpi-card"><div class="kpi-label">Est. Monthly Bill Savings</div><div class="kpi-value">₹{home_res["monthly_savings_inr"]:,.0f}</div><span class="kpi-delta-neutral">New Bill ≈ ₹{new_bill:,}/mo (~{home_res["monthly_kwh"]:.0f} units)</span></div>'
            f'<div class="kpi-card"><div class="kpi-label">Net Out-of-Pocket &amp; Payback</div><div class="kpi-value">{payback_yrs} yrs</div><span class="kpi-delta-good">Net ≈ ₹{net_cost:,} after subsidy</span></div>'
            f'<div class="kpi-card"><div class="kpi-label">OERC Approval &amp; Feeder Verdict</div><div class="kpi-value" style="font-size:18px; line-height:1.3;">{home_res["oerc_approval"]}</div><span class="{v_cls}">{home_res["grid_verdict"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.info(
            f"**Feeder Hosting Summary ({home_area}):** Distribution Transformer rating is **{h_cfg['dt_kva']:.0f} kVA** with "
            f"**+{h_hc['remaining_kwp']:.0f} kWp** spare hosting headroom (**+{h_hc['safe_new_3kw_homes']}** additional 3 kW homes). "
            "Apply at pmsuryaghar.gov.in with your TPCODL consumer number."
        )

    elif st.session_state.citizen_subtab == "Govt Schemes":
        sync_info = fetch_daily_govt_scheme_updates()
        st.markdown(
            f'<div class="subpage-header">'
            f'<div><div class="subpage-title">India &amp; Odisha Solar &amp; Smart Grid Schemes</div>'
            f'<div class="subpage-sub">Official policy catalog &middot; Last Synced: {sync_info["last_synced"]}</div></div>'
            f'<span class="live-pill"><span class="live-dot"></span>Daily Portal Sync</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        f1, f2 = st.columns([2.6, 1], vertical_alignment="center")
        with f1:
            scope_filter = st.radio("Filter by Government Level", ["All Schemes", "India (Central)", "Odisha (State)"], horizontal=True)
        with f2:
            if st.button("Refresh Portal Data", width="stretch"):
                fetch_daily_govt_scheme_updates.clear()
                st.rerun()

        b_html = "".join(
            f'<span class="meta-chip"><strong>{b["source"]}</strong>: {b["status"]}</span>'
            for b in sync_info["bulletins"]
        )
        st.markdown(f'<div class="meta-chips" style="margin-bottom:18px;">{b_html}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Active Subsidies, Tariffs &amp; Grid Modernization Programs</div>', unsafe_allow_html=True)
        filtered = [s for s in SCHEMES_CATALOG if scope_filter == "All Schemes" or s["scope"] == scope_filter]
        cols = st.columns(2)
        for idx, sc in enumerate(filtered):
            accent_bar = T["accent"] if "Odisha" in sc["scope"] else T["solar"]
            with cols[idx % 2]:
                st.markdown(
                    f'<div class="cit-scheme-card" style="border-top-color:{accent_bar};">'
                    f'<span class="cit-scheme-pill">{sc["scope"]} &middot; {sc["tag"]}</span>'
                    f'<div class="cit-scheme-title">{sc["name"]}</div>'
                    f'<div class="cit-scheme-meta"><strong>Outlay / Target:</strong> {sc["outlay"]}</div>'
                    f'<div class="cit-scheme-substrip">{sc["subsidy"]}</div>'
                    f'<div class="cit-scheme-meta"><strong>Eligibility:</strong> {sc["eligibility"]}</div>'
                    f'<div class="cit-scheme-meta"><strong>Highlights:</strong> {sc["highlights"]}</div>'
                    f'<div class="cit-scheme-meta"><strong>Odisha / Bhubaneswar Status:</strong> {sc["odisha_status"]}</div>'
                    f'<a class="cit-scheme-btn" href="{sc["url"]}" target="_blank" rel="noopener noreferrer" style="color:#FFFFFF !important;">Go to Official Page &rarr;</a>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    else:
        live_ctx = {
            "cluster": selected_cluster,
            "solar_kwp": cluster_cfg["solar_kwp"],
            "dt_kva": cluster_cfg["dt_kva"],
            "peak_rev": max(0.0, float(sim_df["reverse_mit_kw"].max())),
            "peak_v": float(sim_df["voltage_mit_pu"].max()),
            "peak_ramp": float(sim_df["ramp_mit"].max()),
            "hc_homes": hc_stats["safe_new_3kw_homes"],
            "hc_limit": hc_stats["limiting_factor"],
            "savings_48h": impact_stats["prosumer_savings_48h_inr"],
            "curtailment_saved": impact_stats["curtailment_saved_inr"],
            "co2_kg": impact_stats["co2_avoided_kg"],
            "sldc_demand": sldc_live["state_demand_mw"],
            "tpcodl_demand": sldc_live["tpcodl_demand_mw"],
        }

        with st.container(key="ai_advisor_card", border=True):
            st.markdown(
                f'<div class="ai-inline-header">'
                f'<div><div class="subpage-title" style="font-size:22px;">SuryaGrid AI Advisor</div>'
                f'<div class="subpage-sub">Live telemetry assistant for {selected_cluster}, SLDC Odisha &amp; solar policy</div></div>'
                f'<span class="live-pill"><span class="live-dot"></span>Live Telemetry Connected</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Clean 2x2 Quick Question Grid inside the same unified AI card
            qr1_a, qr1_b = st.columns(2)
            qr2_a, qr2_b = st.columns(2)
            quick_q = None
            if qr1_a.button("5 kW Subsidy & Payback in Bhubaneswar?", key="ai_qq_1", width="stretch"):
                quick_q = "Patia Bhubaneswar mein 5 kW rooftop solar lagane par kitni subsidy aur monthly savings milegi?"
            if qr1_b.button("How to Control Midday Voltage > 1.05 p.u.?", key="ai_qq_2", width="stretch"):
                quick_q = "Mere active cluster mein midday voltage rise aur reverse power flow kaise control hoga?"
            if qr2_a.button("Kalbaisakhi Storm BESS Dispatch Plan?", key="ai_qq_3", width="stretch"):
                quick_q = "Kalbaisakhi storm mein 85% solar drop aane par BESS grid ko kaise bachata hai?"
            if qr2_b.button("Top India & Odisha Solar Govt Schemes?", key="ai_qq_4", width="stretch"):
                quick_q = "India aur Odisha ki top solar aur smart grid government schemes kaunsi hain?"

            # Unified Conversation Feed inside the same card
            import html as _html
            bubbles = []
            for msg in st.session_state.ai_chat:
                safe_txt = _html.escape(msg["text"]).replace("\n", "<br>")
                if msg["role"] == "user":
                    bubbles.append(f'<div class="ai-msg-row user"><div class="ai-bubble-user">{safe_txt}</div></div>')
                else:
                    bubbles.append(
                        f'<div class="ai-msg-row"><div class="ai-avatar">SG</div>'
                        f'<div class="ai-bubble-bot">{safe_txt}</div></div>'
                    )
            st.markdown(f'<div class="ai-chat-feed">{"".join(bubbles)}</div>', unsafe_allow_html=True)

            # Inline Chat Writing Pad INSIDE the exact same AI card (never sticks to bottom of screen!)
            with st.form("ai_inline_chat_form", clear_on_submit=True):
                in_col, btn_col = st.columns([5.2, 1.1], vertical_alignment="bottom")
                with in_col:
                    user_q = st.text_input(
                        "Message SuryaGrid AI",
                        placeholder="Ask about Bhubaneswar voltage, BESS dispatch, subsidies, or OERC rules...",
                        label_visibility="collapsed",
                    )
                with btn_col:
                    send_clicked = st.form_submit_button("Send", type="primary", width="stretch")

            final_q = quick_q or (user_q.strip() if send_clicked and user_q.strip() else None)
            if final_q:
                st.session_state.ai_chat.append({"role": "user", "text": final_q})
                ans = ask_suryagrid_ai(final_q, live_ctx, free_gemini_key="")
                st.session_state.ai_chat.append({"role": "assistant", "text": ans})
                st.rerun()


# Silent 15-minute auto-refresh timer so all charts update automatically every 15 minutes
_render_html_frame(
    "<script>setTimeout(function(){ window.parent.location.reload(); }, 900000);</script>",
    height=0,
)
