"""Supabase Authentication & PostgreSQL Persistence Layer (REST API — zero extra C-wheel deps)."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


def get_supabase_config() -> tuple[str, str]:
    """Read SUPABASE_URL & SUPABASE_ANON_KEY from st.secrets, local/parent secrets.toml, or env vars."""
    url = ""
    key = ""
    try:
        url = str(st.secrets.get("SUPABASE_URL", "")).strip()
        key = str(st.secrets.get("SUPABASE_ANON_KEY", "")).strip()
    except Exception:
        pass

    # Fallback: read directly via tomllib from .streamlit/secrets.toml or parent folder secrets.toml
    if not (url.startswith("https://") and len(key) > 20):
        try:
            import tomllib
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidates = [
                os.path.join(base_dir, ".streamlit", "secrets.toml"),
                os.path.join(base_dir, "secrets.toml"),
                os.path.join(os.path.dirname(base_dir), "secrets.toml"),
                os.path.join(os.path.expanduser("~"), ".suryagrid_secrets.toml"),
            ]
            for cpath in candidates:
                if os.path.isfile(cpath):
                    with open(cpath, "r", encoding="utf-8-sig") as f:
                        d = tomllib.loads(f.read())
                    c_url = str(d.get("SUPABASE_URL", "")).strip()
                    c_key = str(d.get("SUPABASE_ANON_KEY", "")).strip()
                    if c_url.startswith("https://") and len(c_key) > 20:
                        url, key = c_url, c_key
                        break
        except Exception:
            pass

    if not url:
        url = os.getenv("SUPABASE_URL", "").strip()
    if not key:
        key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    return url.rstrip("/"), key


def is_supabase_configured() -> bool:
    url, key = get_supabase_config()
    return bool(url.startswith("https://") and len(key) > 20)


def _headers(anon_key: str, access_token: str | None = None) -> dict[str, str]:
    h = {
        "apikey": anon_key,
        "Content-Type": "application/json",
    }
    # Send Authorization Bearer only for real user JWTs or legacy eyJ... anon JWTs
    # (New sb_publishable_... keys must only be sent in the 'apikey' header to avoid 401 Invalid JWT)
    if access_token:
        h["Authorization"] = f"Bearer {access_token}"
    elif anon_key.startswith("eyJ"):
        h["Authorization"] = f"Bearer {anon_key}"
    return h


def supabase_sign_up(email: str, password: str, full_name: str, role: str = "TPCODL Operator") -> dict[str, Any]:
    """Register a new user in Supabase Auth and store profile metadata."""
    url, key = get_supabase_config()
    if not is_supabase_configured():
        return {"ok": False, "error": "Cloud authentication is not configured yet. Contact the administrator or continue in Guest Mode."}

    try:
        resp = requests.post(
            f"{url}/auth/v1/signup",
            headers=_headers(key),
            json={
                "email": email.strip(),
                "password": password,
                "data": {"full_name": full_name.strip(), "role": role},
            },
            timeout=12,
        )
        data = resp.json() if resp.content else {}
        if resp.status_code not in (200, 201):
            msg = data.get("msg") or data.get("error_description") or data.get("message") or f"Signup failed ({resp.status_code})"
            return {"ok": False, "error": msg}

        access_token = data.get("access_token")
        user_obj = data.get("user") or data
        user_id = user_obj.get("id", "")

        # Best-effort insert into user_profiles table if session token is immediately issued
        if access_token and user_id:
            try:
                requests.post(
                    f"{url}/rest/v1/user_profiles",
                    headers={**_headers(key, access_token), "Prefer": "resolution=merge-duplicates"},
                    json={"id": user_id, "email": email.strip(), "full_name": full_name.strip(), "role": role},
                    timeout=8,
                )
            except Exception:
                pass

        return {
            "ok": True,
            "needs_email_confirm": not bool(access_token),
            "access_token": access_token,
            "user": {
                "id": user_id,
                "email": email.strip(),
                "full_name": full_name.strip() or email.split("@")[0],
                "role": role,
            },
        }
    except Exception as exc:
        return {"ok": False, "error": f"Network error connecting to cloud server: {exc}"}


def supabase_sign_in(email: str, password: str) -> dict[str, Any]:
    """Authenticate an existing user with email + password via Supabase Auth."""
    url, key = get_supabase_config()
    if not is_supabase_configured():
        return {"ok": False, "error": "Cloud authentication is not configured yet. Contact the administrator or continue in Guest Mode."}

    try:
        resp = requests.post(
            f"{url}/auth/v1/token?grant_type=password",
            headers=_headers(key),
            json={"email": email.strip(), "password": password},
            timeout=12,
        )
        data = resp.json() if resp.content else {}
        if resp.status_code != 200:
            msg = data.get("error_description") or data.get("msg") or data.get("message") or "Invalid email or password."
            return {"ok": False, "error": msg}

        user_obj = data.get("user", {})
        meta = user_obj.get("user_metadata") or {}
        return {
            "ok": True,
            "access_token": data.get("access_token", ""),
            "user": {
                "id": user_obj.get("id", ""),
                "email": user_obj.get("email", email.strip()),
                "full_name": meta.get("full_name") or email.split("@")[0],
                "role": meta.get("role") or "TPCODL Operator",
            },
        }
    except Exception as exc:
        return {"ok": False, "error": f"Network error connecting to cloud server: {exc}"}


def supabase_sign_out(access_token: str | None) -> None:
    """Revoke Supabase session token on logout."""
    if not access_token or not is_supabase_configured():
        return
    url, key = get_supabase_config()
    try:
        requests.post(f"{url}/auth/v1/logout", headers=_headers(key, access_token), timeout=6)
    except Exception:
        pass


def save_grid_snapshot(
    access_token: str,
    user_id: str,
    cluster_name: str,
    peak_v_pu: float,
    peak_rev_kw: float,
    bess_kwh: float,
    cloud_drop_pct: int,
) -> tuple[bool, str]:
    """Save the user's current Bhubaneswar feeder simulation snapshot to Supabase Postgres."""
    if not is_supabase_configured() or not access_token or not user_id:
        return False, "Sign in to your account to save simulation snapshots."
    url, key = get_supabase_config()
    try:
        resp = requests.post(
            f"{url}/rest/v1/grid_snapshots",
            headers=_headers(key, access_token),
            json={
                "user_id": user_id,
                "cluster_name": cluster_name,
                "peak_voltage_pu": round(float(peak_v_pu), 4),
                "peak_reverse_kw": round(float(peak_rev_kw), 1),
                "bess_kwh": round(float(bess_kwh), 1),
                "cloud_drop_pct": int(cloud_drop_pct),
            },
            timeout=10,
        )
        if resp.status_code in (200, 201):
            return True, "Snapshot saved to your Cloud Account."
        return False, f"Could not save snapshot right now (HTTP {resp.status_code})."
    except Exception as exc:
        return False, f"Database error: {exc}"


def fetch_user_snapshots(access_token: str, user_id: str, limit: int = 8) -> list[dict[str, Any]]:
    """Fetch recent saved simulation snapshots for the logged-in user."""
    if not is_supabase_configured() or not access_token or not user_id:
        return []
    url, key = get_supabase_config()
    try:
        resp = requests.get(
            f"{url}/rest/v1/grid_snapshots",
            headers=_headers(key, access_token),
            params={
                "user_id": f"eq.{user_id}",
                "order": "created_at.desc",
                "limit": str(limit),
            },
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return []


def _row_to_telemetry_payload(row: dict[str, Any], cluster_name: str, sldc_live: dict[str, Any]) -> dict[str, Any]:
    ts = row["timestamp"]
    if hasattr(ts, "tzinfo") and ts.tzinfo is None:
        iso_ts = ts.strftime("%Y-%m-%dT%H:%M:%S+05:30")
    elif hasattr(ts, "isoformat"):
        iso_ts = ts.isoformat()
    else:
        iso_ts = str(ts)
    return {
        "recorded_at": iso_ts,
        "cluster_name": cluster_name,
        "solar_kw": round(float(row.get("solar_actual_kw", 0.0)), 2),
        "load_kw": round(float(row.get("load_base_kw", 0.0)), 2),
        "net_load_kw": round(float(row.get("net_load_mitigated_kw", 0.0)), 2),
        "reverse_flow_kw": round(float(row.get("reverse_mit_kw", 0.0)), 2),
        "voltage_pu": round(float(row.get("voltage_mit_pu", 1.0)), 4),
        "bess_kw": round(float(row.get("bess_kw", 0.0)), 2),
        "bess_soc_pct": round(float(row.get("bess_soc_pct", 50.0)), 1),
        "ghi_wm2": round(float(row.get("ghi", 0.0)), 1),
        "cloud_cover_pct": round(float(row.get("cloud_cover", 0.0)), 1),
        "temp_c": round(float(row.get("temp_c", 30.0)), 1),
        "sldc_freq_hz": round(float(sldc_live.get("frequency_hz", 50.0)), 2),
        "tpcodl_demand_mw": round(float(sldc_live.get("tpcodl_demand_mw", 1480.0)), 1),
    }


@st.cache_data(show_spinner=False, ttl=900)
def auto_log_current_15min_record(
    cluster_name: str,
    quarter_slot: int,
    record_payload: dict[str, Any],
) -> bool:
    """Silently upsert the active 15-minute feeder record once per 15-minute slot."""
    _ = quarter_slot
    if not is_supabase_configured():
        return False
    url, key = get_supabase_config()
    try:
        resp = requests.post(
            f"{url}/rest/v1/feeder_telemetry_15min",
            headers={**_headers(key), "Prefer": "resolution=merge-duplicates"},
            params={"on_conflict": "cluster_name,recorded_at"},
            json=[record_payload],
            timeout=4,
        )
        return resp.status_code in (200, 201, 204)
    except Exception:
        return False


def sync_48hr_15min_records_to_db(cluster_name: str, sim_df, sldc_live: dict[str, Any]) -> tuple[bool, str]:
    """Batch-upsert all 15-minute intervals from the active 48-hr window into the cloud database."""
    if not is_supabase_configured():
        return False, "Cloud database credentials are not configured yet."
    url, key = get_supabase_config()
    rows = [_row_to_telemetry_payload(r, cluster_name, sldc_live) for _, r in sim_df.iterrows()]
    try:
        resp = requests.post(
            f"{url}/rest/v1/feeder_telemetry_15min",
            headers={**_headers(key), "Prefer": "resolution=merge-duplicates"},
            params={"on_conflict": "cluster_name,recorded_at"},
            json=rows,
            timeout=10,
        )
        if resp.status_code in (200, 201, 204):
            return True, f"Synced {len(rows)} 15-minute records for {cluster_name} to Cloud Database."
        return False, f"Sync failed (HTTP {resp.status_code}). Run the updated supabase_schema.sql in your SQL Editor."
    except Exception as exc:
        return False, f"Database connection error: {exc}"


def query_15min_telemetry_range(cluster_name: str, start_iso: str, end_iso: str) -> tuple[list[dict[str, Any]], str]:
    """Query saved 15-minute feeder telemetry records between start_iso and end_iso."""
    if not is_supabase_configured():
        return [], "Cloud database not configured."
    url, key = get_supabase_config()
    try:
        resp = requests.get(
            f"{url}/rest/v1/feeder_telemetry_15min",
            headers=_headers(key),
            params=[
                ("cluster_name", f"eq.{cluster_name}"),
                ("recorded_at", f"gte.{start_iso}"),
                ("recorded_at", f"lte.{end_iso}"),
                ("order", "recorded_at.asc"),
                ("limit", "500"),
            ],
            timeout=6,
        )
        if resp.status_code == 200:
            return resp.json(), "ok"
        return [], f"HTTP {resp.status_code} — run the updated supabase_schema.sql to create feeder_telemetry_15min."
    except Exception as exc:
        return [], f"Query error: {exc}"
