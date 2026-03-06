"""
data_generator.py
Generates a synthetic railway dataset as a pandas DataFrame.
10 routes, 90 days (Jan–Mar 2026), 6 time slots/day → ~5,400 records.
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta

# ── Route definitions ────────────────────────────────────────────────────────
ROUTES = [
    {"id": "R01", "name": "Mumbai → Delhi",       "base_load": 320, "platforms": [1, 2, 3]},
    {"id": "R02", "name": "Delhi → Kolkata",       "base_load": 280, "platforms": [4, 5]},
    {"id": "R03", "name": "Chennai → Bengaluru",   "base_load": 260, "platforms": [6, 7]},
    {"id": "R04", "name": "Hyderabad → Mumbai",    "base_load": 240, "platforms": [8]},
    {"id": "R05", "name": "Kolkata → Chennai",     "base_load": 200, "platforms": [9, 10]},
    {"id": "R06", "name": "Jaipur → Mumbai",       "base_load": 180, "platforms": [2, 11]},
    {"id": "R07", "name": "Bengaluru → Delhi",     "base_load": 300, "platforms": [3, 12]},
    {"id": "R08", "name": "Ahmedabad → Delhi",     "base_load": 220, "platforms": [13]},
    {"id": "R09", "name": "Pune → Hyderabad",      "base_load": 160, "platforms": [14, 15]},
    {"id": "R10", "name": "Lucknow → Mumbai",      "base_load": 190, "platforms": [1, 16]},
]

# ── Time slots ───────────────────────────────────────────────────────────────
TIME_SLOTS = [
    {"id": "T1", "label": "00:00–04:00", "peak_mult": 0.25},
    {"id": "T2", "label": "04:00–08:00", "peak_mult": 0.80},
    {"id": "T3", "label": "08:00–12:00", "peak_mult": 1.45},
    {"id": "T4", "label": "12:00–16:00", "peak_mult": 1.10},
    {"id": "T5", "label": "16:00–20:00", "peak_mult": 1.55},
    {"id": "T6", "label": "20:00–24:00", "peak_mult": 0.95},
]

# ── Indian public holidays (Jan–Mar 2026) ────────────────────────────────────
HOLIDAYS = {
    date(2026, 1, 1), date(2026, 1, 14), date(2026, 1, 26),
    date(2026, 2, 14), date(2026, 2, 28),
    date(2026, 3, 8),  date(2026, 3, 25), date(2026, 3, 31),
}

# ── Train ID pool per route ──────────────────────────────────────────────────
TRAIN_POOL = {
    "R01": ["12951", "12952", "22691"],
    "R02": ["12301", "12302", "12381"],
    "R03": ["12007", "12008", "12601"],
    "R04": ["12701", "12702", "17031"],
    "R05": ["12841", "12842", "12659"],
    "R06": ["12955", "12956", "14311"],
    "R07": ["12627", "12628", "22687"],
    "R08": ["12957", "12958", "12915"],
    "R09": ["11013", "11014", "17031"],
    "R10": ["14235", "14236", "12533"],
}


def generate_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2026, 1, 1)
    records = []

    for day_offset in range(90):
        d = start + timedelta(days=day_offset)
        is_weekend = d.weekday() >= 5          # Sat=5, Sun=6
        is_holiday = d in HOLIDAYS
        weekend_mult = 1.30 if is_weekend else 1.0
        holiday_mult = 1.55 if is_holiday else 1.0

        for route in ROUTES:
            trains = TRAIN_POOL[route["id"]]
            for slot in TIME_SLOTS:
                train_id = rng.choice(trains)
                platform  = int(rng.choice(route["platforms"]))
                coaches   = int(rng.integers(8, 17))          # 8–16
                capacity  = coaches * 72
                raw_load  = (
                    route["base_load"]
                    * slot["peak_mult"]
                    * weekend_mult
                    * holiday_mult
                    * float(rng.uniform(0.80, 1.20))          # ±20% noise
                )
                passengers    = int(min(round(raw_load), capacity))
                occupancy_pct = round(passengers / capacity * 100, 1)
                has_delay     = rng.random() < 0.18
                delay_min     = int(rng.integers(5, 46)) if has_delay else 0

                records.append({
                    "train_id":      train_id,
                    "route_id":      route["id"],
                    "route_name":    route["name"],
                    "date":          d,
                    "time_slot_id":  slot["id"],
                    "time_slot":     slot["label"],
                    "passengers":    passengers,
                    "capacity":      capacity,
                    "coaches":       coaches,
                    "platform":      platform,
                    "delay_min":     delay_min,
                    "is_weekend":    bool(is_weekend),
                    "is_holiday":    bool(is_holiday),
                    "occupancy_pct": occupancy_pct,
                    "day_of_week":   d.weekday(),             # 0=Mon
                    "day_name":      d.strftime("%A"),
                })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df


# Expose as a cached singleton
_DATA: pd.DataFrame | None = None


def get_data() -> pd.DataFrame:
    global _DATA
    if _DATA is None:
        _DATA = generate_dataset()
    return _DATA


def get_route_options() -> dict:
    """Returns {route_id: route_name} mapping."""
    return {r["id"]: r["name"] for r in ROUTES}


def get_time_slot_options() -> dict:
    """Returns {slot_id: label} mapping."""
    return {s["id"]: s["label"] for s in TIME_SLOTS}
