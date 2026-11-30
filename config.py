"""Configuration for Bhubaneswar urban feeder clusters and verified Odisha Govt benchmarks."""

ODISHA_GOVT_BENCHMARKS = {
    "pm_surya_ghar_odisha_homes": 301720,  # Energy Dept, Govt of Odisha (Nov 2026)
    "gedcol_bbsr_ctc_kw": 4000.55,         # GEDCOL: 65 govt/edu/hospital buildings in Cuttack & Bhubaneswar
    "gedcol_bbsr_ctc_buildings": 65,
    "oreda_govt_offices_kw": 8317.69,      # OREDA: 825 govt offices across Odisha
    "oreda_edu_institutes_kw": 5387.0,     # OREDA: 342 educational institutes across Odisha
    "oerc_net_metering_cap_kw": 500,       # OERC Net Metering Regulations
    "oerc_no_feasibility_limit_kw": 10,    # No technical feasibility study required <= 10 kW
}

CLUSTERS = {
    "Patia (IT + High-Rise Residential)": {
        "lat": 20.3533,
        "lon": 85.8266,
        "solar_kwp": 420.0,
        "dt_kva": 500.0,
        "base_load_kw": 260.0,
        "profile": "mixed",
        "r_ohm": 0.24,
        "x_ohm": 0.16,
        "homes_solar": 115,
    },
    "Chandrasekharpur & Sailashree Vihar": {
        "lat": 20.3256,
        "lon": 85.8189,
        "solar_kwp": 380.0,
        "dt_kva": 400.0,
        "base_load_kw": 185.0,
        "profile": "residential",
        "r_ohm": 0.28,
        "x_ohm": 0.18,
        "homes_solar": 130,
    },
    "Saheed Nagar & Secretariat Zone (GEDCOL Govt + Commercial)": {
        "lat": 20.2913,
        "lon": 85.8434,
        "solar_kwp": 460.0,
        "dt_kva": 500.0,
        "base_load_kw": 295.0,
        "profile": "commercial",
        "r_ohm": 0.20,
        "x_ohm": 0.14,
        "homes_solar": 88,
    },
    "Khandagiri & Kalinga Vihar": {
        "lat": 20.2569,
        "lon": 85.7792,
        "solar_kwp": 290.0,
        "dt_kva": 315.0,
        "base_load_kw": 150.0,
        "profile": "residential",
        "r_ohm": 0.30,
        "x_ohm": 0.19,
        "homes_solar": 96,
    },
    "Jaydev Vihar & Nayapalli": {
        "lat": 20.2996,
        "lon": 85.8170,
        "solar_kwp": 350.0,
        "dt_kva": 400.0,
        "base_load_kw": 230.0,
        "profile": "mixed",
        "r_ohm": 0.23,
        "x_ohm": 0.15,
        "homes_solar": 102,
    },
}

# Backward-compatible alias for static baseline benchmarks
odisha_bench = ODISHA_GOVT_BENCHMARKS
