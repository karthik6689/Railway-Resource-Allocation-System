"""
models.py
Prediction and recommendation logic for the Railway Resource Planning System.
"""

import pandas as pd
import numpy as np
from typing import List, Dict


# ── Prediction: Linear Regression + Day-of-Week Seasonality ─────────────────

def compute_daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate passengers by date."""
    daily = (
        df.groupby("date", as_index=False)["passengers"]
        .sum()
        .sort_values("date")
    )
    daily["day_of_week"] = pd.to_datetime(daily["date"]).dt.dayofweek
    return daily


def linear_regression(y: np.ndarray):
    """Simple OLS: returns (slope, intercept)."""
    n = len(y)
    x = np.arange(n)
    slope = (n * (x * y).sum() - x.sum() * y.sum()) / (n * (x**2).sum() - x.sum()**2)
    intercept = (y.sum() - slope * x.sum()) / n
    return float(slope), float(intercept)


HOLIDAYS = {
    pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-14"), pd.Timestamp("2026-01-26"),
    pd.Timestamp("2026-02-14"), pd.Timestamp("2026-02-28"),
    pd.Timestamp("2026-03-08"), pd.Timestamp("2026-03-25"), pd.Timestamp("2026-03-31"),
}


def predict_next_days(df: pd.DataFrame, n_days: int = 14) -> pd.DataFrame:
    """
    Predict passenger demand for the next n_days after the last date in df.
    Uses: OLS trend + day-of-week seasonal factors + holiday bump.
    """
    daily = compute_daily_totals(df)
    if len(daily) < 7:
        return pd.DataFrame(columns=["date", "predicted", "is_holiday"])

    y = daily["passengers"].values.astype(float)
    slope, intercept = linear_regression(y)

    # Day-of-week seasonal factors
    avg_all = y.mean()
    dow_factors = {}
    for dow in range(7):
        mask = daily["day_of_week"] == dow
        avg_dow = daily.loc[mask, "passengers"].mean() if mask.any() else avg_all
        dow_factors[dow] = avg_dow / avg_all if avg_all > 0 else 1.0

    last_date = daily["date"].max()
    rows = []
    for i in range(1, n_days + 1):
        future = last_date + pd.Timedelta(days=i)
        dow = future.dayofweek
        trend = intercept + slope * (len(y) + i - 1)
        holiday_bump = 1.40 if future in HOLIDAYS else 1.0
        predicted = max(0, int(round(trend * dow_factors[dow] * holiday_bump)))
        rows.append({
            "date": future,
            "predicted": predicted,
            "is_holiday": future in HOLIDAYS,
        })
    return pd.DataFrame(rows)


# ── KPI Summary ──────────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> Dict:
    total_passengers = int(df["passengers"].sum())
    total_capacity   = int(df["capacity"].sum())
    avg_occupancy    = round(df["occupancy_pct"].mean(), 1)
    overloaded_pct   = round((df["occupancy_pct"] >= 85).mean() * 100, 1)
    delay_rate       = round((df["delay_min"] > 0).mean() * 100, 1)
    avg_delay        = round(df.loc[df["delay_min"] > 0, "delay_min"].mean(), 1) if (df["delay_min"] > 0).any() else 0.0
    total_runs       = len(df)

    return {
        "total_passengers": total_passengers,
        "avg_occupancy":    avg_occupancy,
        "overloaded_pct":   overloaded_pct,
        "delay_rate":       delay_rate,
        "avg_delay":        avg_delay,
        "total_runs":       total_runs,
    }


# ── Route-level Aggregation ──────────────────────────────────────────────────

def aggregate_by_route(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["route_id", "route_name"], as_index=False)
        .agg(
            total_passengers=("passengers", "sum"),
            total_capacity=("capacity", "sum"),
            avg_occupancy=("occupancy_pct", "mean"),
            total_runs=("train_id", "count"),
            delayed_runs=("delay_min", lambda x: (x > 0).sum()),
        )
        .sort_values("total_passengers", ascending=False)
    )
    agg["avg_occupancy"] = agg["avg_occupancy"].round(1)
    agg["delay_rate"] = (agg["delayed_runs"] / agg["total_runs"] * 100).round(1)
    return agg


# ── Recommendation Engine ─────────────────────────────────────────────────────

def generate_recommendations(full_df: pd.DataFrame) -> List[Dict]:
    by_route = aggregate_by_route(full_df)
    recs = []

    for _, r in by_route.iterrows():
        occ = r["avg_occupancy"]
        delay = r["delay_rate"]
        rname = r["route_name"]

        if occ >= 90:
            recs.append({
                "priority": "🔴 Critical",
                "color":    "#ef4444",
                "route":    rname,
                "title":    "Critical Overcrowding",
                "desc":     f"{rname} is running at **{occ:.0f}%** average occupancy. "
                            f"Immediately add 2–3 extra coaches or deploy an additional train during peak slots (08:00–12:00 & 16:00–20:00).",
                "impact":   f"~{int(r['total_passengers'] * 0.12):,} additional passengers can be served per quarter.",
                "action":   "Add Coaches / Deploy Extra Train",
            })
        elif occ >= 80:
            recs.append({
                "priority": "🟠 High",
                "color":    "#f59e0b",
                "route":    rname,
                "title":    "High Demand Alert",
                "desc":     f"{rname} runs at **{occ:.0f}%** capacity. Schedule 1–2 additional coaches "
                            f"during peak hours to prevent overcrowding.",
                "impact":   "Reduces overcrowding risk by approx 15% on peak days.",
                "action":   "Add 1–2 Coaches at Peak Hours",
            })
        elif occ <= 40:
            recs.append({
                "priority": "🟡 Medium",
                "color":    "#06b6d4",
                "route":    rname,
                "title":    "Under-utilised Route",
                "desc":     f"{rname} runs at only **{occ:.0f}%** capacity. Consider reducing coaches "
                            f"on low-demand runs or consolidating off-peak trips.",
                "impact":   f"Estimated cost saving by reducing ~{int((100 - occ) / 100 * r['total_capacity'] * 0.02):,} seat-slots.",
                "action":   "Reduce Coaches / Consolidate Runs",
            })

        if delay >= 25:
            recs.append({
                "priority": "🟠 High",
                "color":    "#f59e0b",
                "route":    rname,
                "title":    "High Delay Rate",
                "desc":     f"{rname} records delays in **{delay:.0f}%** of runs. "
                            f"Investigate platform conflicts, track issues, or schedule padding opportunities.",
                "impact":   "Improved punctuality directly boosts passenger satisfaction surveys.",
                "action":   "Schedule & Platform Audit",
            })

    # Platform conflict detection
    conflicts = (
        full_df.groupby(["date", "time_slot_id", "platform"])
        .size()
        .reset_index(name="count")
    )
    n_conflicts = int((conflicts["count"] > 2).sum())
    if n_conflicts > 0:
        recs.append({
            "priority": "🟡 Medium",
            "color":    "#3b82f6",
            "route":    "Multiple Routes",
            "title":    "Platform Congestion Detected",
            "desc":     f"**{n_conflicts}** time windows detected where 3+ trains share the same platform. "
                        "Stagger departure times or re-assign platforms to reduce congestion.",
            "impact":   "Reduces passenger confusion and lowers missed-connection risk.",
            "action":   "Platform Re-routing / Stagger Departures",
        })

    # Holiday peak warning
    holiday_df = full_df[full_df["is_holiday"]]
    if not holiday_df.empty:
        h_occ = holiday_df["occupancy_pct"].mean()
        if h_occ > 80:
            recs.append({
                "priority": "🟠 High",
                "color":    "#f59e0b",
                "route":    "All Routes",
                "title":    "Holiday Peak Preparedness",
                "desc":     f"Holiday periods show **{h_occ:.0f}%** average occupancy across all routes. "
                            f"Pre-position extra coaches 48 hours before upcoming holidays.",
                "impact":   "Prevents day-of capacity crises and last-minute scrambles.",
                "action":   "Pre-position Extra Coaches Before Holidays",
            })

    return recs[:12]
