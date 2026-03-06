"""
app.py  –  Smart Railway Resource Planning System
Streamlit Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_generator import get_data, get_route_options, get_time_slot_options, ROUTES
from models import compute_kpis, aggregate_by_route, predict_next_days, generate_recommendations

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RailSmart · Railway Resource Planning",
    page_icon="🚄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Outfit:wght@700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Force dark background */
.stApp { background-color: #0a0e1a; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1526 0%, #0a0f1e 100%);
    border-right: 1px solid rgba(59,130,246,0.15);
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 12px;
    padding: 18px 20px !important;
    transition: all 0.2s;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(59,130,246,0.45);
    box-shadow: 0 6px 20px rgba(0,0,0,0.3);
}
[data-testid="stMetricLabel"]  { font-size: 0.72rem !important; color: #64748b !important; font-weight: 600 !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"]  { font-family: 'Outfit', sans-serif !important; font-size: 1.9rem !important; color: #f0f4ff !important; }
[data-testid="stMetricDelta"]  { font-size: 0.75rem !important; }

/* Tab styling */
button[data-baseweb="tab"] {
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.85rem;
    color: #64748b !important;
    padding: 10px 20px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #60a5fa !important;
    border-bottom: 2px solid #3b82f6 !important;
}

/* Section headers */
.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}

/* Recommendation cards */
.rec-card {
    background: #111827;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    border-left: 4px solid #3b82f6;
    border-top: 1px solid rgba(59,130,246,0.15);
    border-right: 1px solid rgba(59,130,246,0.15);
    border-bottom: 1px solid rgba(59,130,246,0.15);
}
.rec-critical { border-left-color: #ef4444; }
.rec-high     { border-left-color: #f59e0b; }
.rec-medium   { border-left-color: #06b6d4; }

.rec-title { font-size: 1.0rem; font-weight: 700; color: #f0f4ff; margin-bottom: 4px; }
.rec-route { font-size: 0.70rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.07em; }
.rec-desc  { font-size: 0.83rem; color: #94a3b8; margin: 10px 0 8px; line-height: 1.65; }
.rec-impact { font-size: 0.75rem; color: #34d399; background: rgba(16,185,129,0.08); padding: 5px 10px; border-radius: 6px; margin-bottom: 8px; }
.rec-action { font-size: 0.73rem; font-weight: 700; color: #60a5fa; }

/* Status pills */
.pill { display:inline-block; padding:3px 10px; border-radius:99px; font-size:0.70rem; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; }
.pill-critical { background:rgba(239,68,68,0.15);  color:#f87171; border:1px solid rgba(239,68,68,0.3); }
.pill-high     { background:rgba(245,158,11,0.15); color:#fbbf24; border:1px solid rgba(245,158,11,0.3); }
.pill-normal   { background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.3); }
.pill-low      { background:rgba(6,182,212,0.12);  color:#67e8f9; border:1px solid rgba(6,182,212,0.25); }

/* Pred cards */
.pred-card {
    background: #111827;
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.pred-date  { font-size:0.65rem; color:#64748b; text-transform:uppercase; letter-spacing:0.07em; }
.pred-value { font-family:'Outfit',sans-serif; font-size:1.6rem; font-weight:800; color:#60a5fa; }
.pred-sub   { font-size:0.65rem; color:#64748b; margin-top:3px; }
.pred-hol   { font-size:0.65rem; color:#f59e0b; font-weight:700; }

/* Divider */
hr { border-color: rgba(59,130,246,0.12); }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return get_data()

df_all = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:6px 0 16px'>
      <div style='font-size:2.2rem;filter:drop-shadow(0 0 10px #3b82f6)'>🚄</div>
      <div style='font-family:Outfit;font-size:1.4rem;font-weight:800;
        background:linear-gradient(90deg,#60a5fa,#06b6d4);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>RailSmart</div>
      <div style='font-size:0.65rem;color:#475569;text-transform:uppercase;letter-spacing:0.09em;'>Railway Resource Planning</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🔧 Filters")

    # Route
    route_opts = {"ALL": "All Routes", **get_route_options()}
    sel_route = st.selectbox("Route", options=list(route_opts.keys()),
                             format_func=lambda x: route_opts[x])

    # Time Slot
    slot_opts = {"ALL": "All Time Slots", **get_time_slot_options()}
    sel_slot = st.selectbox("Time Slot", options=list(slot_opts.keys()),
                            format_func=lambda x: slot_opts[x])

    # Date Range
    min_date = df_all["date"].min().date()
    max_date = df_all["date"].max().date()
    date_range = st.date_input("Date Range", value=(min_date, max_date),
                               min_value=min_date, max_value=max_date)
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        d_from, d_to = date_range
    else:
        d_from, d_to = min_date, max_date

    st.markdown("---")
    st.markdown(
        """<div style='font-size:0.72rem;color:#64748b;'>
        <span style='color:#10b981;font-size:0.8rem;'>●</span> Live Dataset<br>
        Jan – Mar 2026 · 10 Routes<br>
        ~5,400 records generated
        </div>""", unsafe_allow_html=True
    )

# ── Filter DataFrame ──────────────────────────────────────────────────────────
df = df_all.copy()
if sel_route != "ALL":
    df = df[df["route_id"] == sel_route]
if sel_slot != "ALL":
    df = df[df["time_slot_id"] == sel_slot]
df = df[(df["date"] >= pd.Timestamp(d_from)) & (df["date"] <= pd.Timestamp(d_to))]

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='padding:12px 0 4px'>
  <div class='section-title'>🚄 Smart Railway Resource Planning System</div>
  <div style='font-size:0.82rem;color:#64748b;margin-top:2px;'>
    Data-driven insights for passenger demand, resource allocation & proactive planning
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Demand Analysis",
    "🔮 Predictions",
    "💡 Recommendations",
    "ℹ️ About",
])

# ============================================================ TAB 1: OVERVIEW
with tab1:
    if df.empty:
        st.warning("No data matches the selected filters. Please adjust.")
    else:
        kpis = compute_kpis(df)

        # KPI Row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🧑‍🤝‍🧑 Total Passengers",  f"{kpis['total_passengers']:,}")
        c2.metric("📡 Avg Occupancy",          f"{kpis['avg_occupancy']}%",
                  delta="↑ High" if kpis["avg_occupancy"] > 75 else "✓ Healthy")
        c3.metric("⚡ Overcrowded Runs",       f"{kpis['overloaded_pct']}%",
                  delta="⚠️ Alert" if kpis["overloaded_pct"] > 20 else "✓ OK",
                  delta_color="inverse")
        c4.metric("⏱️ Delay Rate",              f"{kpis['delay_rate']}%")
        c5.metric("🚆 Avg Delay",               f"{kpis['avg_delay']} min")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Chart Row 1: Demand by Route + Coach Utilization
        col_a, col_b = st.columns([2, 1])

        with col_a:
            st.markdown("**Passenger Demand by Route**")
            route_agg = aggregate_by_route(df).head(10)
            fig_bar = px.bar(
                route_agg,
                x="total_passengers", y="route_name",
                orientation="h",
                color="avg_occupancy",
                color_continuous_scale=[[0, "#10b981"], [0.6, "#f59e0b"], [1, "#ef4444"]],
                labels={"total_passengers": "Passengers", "route_name": "Route", "avg_occupancy": "Avg Occ %"},
                text="total_passengers",
            )
            fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_bar.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=12),
                coloraxis_colorbar=dict(title="Occ %", tickfont=dict(color="#94a3b8")),
                xaxis=dict(gridcolor="#1e2a3a", color="#64748b"),
                yaxis=dict(gridcolor="#1e2a3a", color="#94a3b8", autorange="reversed"),
                margin=dict(l=0, r=60, t=10, b=10),
                height=360,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            st.markdown("**Coach Utilization Breakdown**")
            occ_labels = ["< 40% (Low)", "40–70% (Normal)", "70–85% (High)", "≥85% (Critical)"]
            occ_vals = [
                (df["occupancy_pct"] < 40).sum(),
                ((df["occupancy_pct"] >= 40) & (df["occupancy_pct"] < 70)).sum(),
                ((df["occupancy_pct"] >= 70) & (df["occupancy_pct"] < 85)).sum(),
                (df["occupancy_pct"] >= 85).sum(),
            ]
            fig_pie = go.Figure(go.Pie(
                labels=occ_labels, values=occ_vals,
                hole=0.55,
                marker=dict(colors=["#06b6d4","#10b981","#f59e0b","#ef4444"]),
                textinfo="percent", hoverinfo="label+value+percent",
            ))
            fig_pie.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=11),
                legend=dict(font=dict(color="#94a3b8", size=10), orientation="h", y=-0.15),
                margin=dict(l=0, r=0, t=10, b=40),
                height=360,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        # ── Chart Row 2: Daily Trend
        st.markdown("**Daily Passenger Trend**")
        daily = (
            df.groupby("date", as_index=False)["passengers"]
            .sum()
            .sort_values("date")
        )
        daily["ma7"] = daily["passengers"].rolling(7, min_periods=1).mean().round(0)
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=daily["date"], y=daily["passengers"],
            name="Daily Total", mode="lines",
            line=dict(color="#3b82f6", width=1.5),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
        ))
        fig_trend.add_trace(go.Scatter(
            x=daily["date"], y=daily["ma7"],
            name="7-Day Moving Avg", mode="lines",
            line=dict(color="#f59e0b", width=2.5, dash="dot"),
        ))
        fig_trend.update_layout(
            plot_bgcolor="#111827", paper_bgcolor="#111827",
            font=dict(color="#94a3b8", size=12),
            xaxis=dict(gridcolor="#1e2a3a", color="#64748b"),
            yaxis=dict(gridcolor="#1e2a3a", color="#64748b", title="Passengers"),
            legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=280,
            hovermode="x unified",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        # ── Route Table
        st.markdown("**Route Performance Summary**")
        route_table = aggregate_by_route(df)[
            ["route_name", "total_passengers", "avg_occupancy", "delay_rate"]
        ].copy()
        route_table.columns = ["Route", "Total Passengers", "Avg Occupancy (%)", "Delay Rate (%)"]
        route_table["Total Passengers"] = route_table["Total Passengers"].apply(lambda x: f"{x:,}")

        def status_html(occ):
            if occ >= 85:   return '<span class="pill pill-critical">Critical</span>'
            elif occ >= 70: return '<span class="pill pill-high">High</span>'
            elif occ >= 40: return '<span class="pill pill-normal">Normal</span>'
            else:           return '<span class="pill pill-low">Low</span>'

        route_table["Status"] = route_table["Avg Occupancy (%)"].apply(status_html)
        st.markdown(route_table.to_html(index=False, escape=False,
            classes="", border=0), unsafe_allow_html=True)
        st.markdown("""
        <style>
        table { width:100%; border-collapse:collapse; font-size:0.82rem; }
        th { text-align:left; padding:9px 14px; font-size:0.68rem; font-weight:700; text-transform:uppercase;
             letter-spacing:0.08em; color:#475569; border-bottom:1px solid rgba(59,130,246,0.15); }
        td { padding:11px 14px; color:#94a3b8; border-bottom:1px solid rgba(59,130,246,0.06); }
        tr:hover td { background:rgba(59,130,246,0.05); }
        </style>""", unsafe_allow_html=True)

# ============================================================ TAB 2: DEMAND ANALYSIS
with tab2:
    if df.empty:
        st.warning("No data matches the selected filters. Please adjust.")
    else:
        st.markdown("### Hourly Demand: Weekday vs Weekend")

        slot_agg = (
            df.groupby(["time_slot", "is_weekend"])["passengers"]
            .mean().reset_index()
        )
        slot_agg["type"] = slot_agg["is_weekend"].map({True: "Weekend", False: "Weekday"})
        slot_order = ["00:00–04:00","04:00–08:00","08:00–12:00","12:00–16:00","16:00–20:00","20:00–24:00"]

        fig_hour = px.bar(
            slot_agg, x="time_slot", y="passengers", color="type",
            barmode="group",
            color_discrete_map={"Weekday": "#3b82f6", "Weekend": "#f59e0b"},
            category_orders={"time_slot": slot_order},
            labels={"time_slot": "Time Slot", "passengers": "Avg Passengers", "type": ""},
        )
        fig_hour.update_layout(
            plot_bgcolor="#111827", paper_bgcolor="#111827",
            font=dict(color="#94a3b8", size=12),
            xaxis=dict(gridcolor="#1e2a3a", color="#94a3b8"),
            yaxis=dict(gridcolor="#1e2a3a", color="#64748b"),
            legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=320,
        )
        st.plotly_chart(fig_hour, use_container_width=True)

        col_p, col_d = st.columns([3, 2])

        with col_p:
            st.markdown("### Platform Occupancy (Train Runs)")
            plat_agg = (
                df.groupby("platform", as_index=False)
                .agg(train_runs=("train_id","count"), avg_passengers=("passengers","mean"))
                .sort_values("train_runs", ascending=False)
                .head(14)
            )
            plat_agg["platform"] = "Platform " + plat_agg["platform"].astype(str)
            fig_plat = px.bar(
                plat_agg, x="platform", y="train_runs",
                color="avg_passengers",
                color_continuous_scale=[[0,"#10b981"],[0.5,"#f59e0b"],[1,"#ef4444"]],
                labels={"platform":"Platform","train_runs":"Train Runs","avg_passengers":"Avg Pax"},
                text="train_runs",
            )
            fig_plat.update_traces(texttemplate="%{text}", textposition="outside")
            fig_plat.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=11),
                xaxis=dict(gridcolor="#1e2a3a", color="#94a3b8", tickangle=-35),
                yaxis=dict(gridcolor="#1e2a3a", color="#64748b"),
                coloraxis_colorbar=dict(title="Avg Pax", tickfont=dict(color="#94a3b8")),
                margin=dict(l=10, r=10, t=10, b=60),
                height=340,
            )
            st.plotly_chart(fig_plat, use_container_width=True)

        with col_d:
            st.markdown("### Occupancy Distribution")
            bins   = [0, 40, 70, 85, 100]
            labels = ["< 40%","40–70%","70–85%","≥ 85%"]
            df2 = df.copy()
            df2["occ_bucket"] = pd.cut(df2["occupancy_pct"], bins=bins, labels=labels, right=True)
            dist = df2["occ_bucket"].value_counts().reindex(labels)
            fig_dist = go.Figure(go.Bar(
                x=dist.index.tolist(), y=dist.values,
                marker_color=["#06b6d4","#10b981","#f59e0b","#ef4444"],
                text=dist.values, textposition="outside",
            ))
            fig_dist.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=12),
                xaxis=dict(gridcolor="#1e2a3a", color="#94a3b8"),
                yaxis=dict(gridcolor="#1e2a3a", color="#64748b", title="# Runs"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=340,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        # Delay distribution heatmap
        st.markdown("### Delay Distribution by Day of Week & Time Slot")
        df_delayed = df[df["delay_min"] > 0]
        if not df_delayed.empty:
            heat = (
                df_delayed.groupby(["day_name","time_slot"])["delay_min"]
                .mean().reset_index()
            )
            day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            heat["day_name"] = pd.Categorical(heat["day_name"], categories=day_order, ordered=True)
            heat = heat.sort_values("day_name")
            pivot = heat.pivot(index="day_name", columns="time_slot", values="delay_min").fillna(0)
            pivot = pivot.reindex(columns=slot_order, fill_value=0)
            fig_hm = go.Figure(go.Heatmap(
                z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
                colorscale=[[0,"#111827"],[0.4,"#1e40af"],[0.7,"#f59e0b"],[1,"#ef4444"]],
                text=pivot.values.round(1),
                texttemplate="%{text} min",
                hoverongaps=False,
                colorbar=dict(title="Avg Delay (min)", tickfont=dict(color="#94a3b8")),
            ))
            fig_hm.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=11),
                xaxis=dict(color="#94a3b8"),
                yaxis=dict(color="#94a3b8"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=300,
            )
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.info("No delayed runs in the selected filter.")

# ============================================================ TAB 3: PREDICTIONS
with tab3:
    st.markdown("### 14-Day Demand Forecast")
    st.markdown(
        "<div style='font-size:0.82rem;color:#64748b;margin-bottom:16px;'>"
        "Model: <b>Ordinary Least Squares</b> trend + <b>Day-of-Week</b> seasonal factors "
        "+ <b>Holiday</b> bump (×1.4). Using filtered dataset.</div>",
        unsafe_allow_html=True,
    )

    if df.empty:
        st.warning("No data matches the selected filters.")
    else:
        daily = df.groupby("date", as_index=False)["passengers"].sum().sort_values("date")
        preds = predict_next_days(df, n_days=14)

        if preds.empty:
            st.info("Not enough data for prediction (need ≥7 days).")
        else:
            # Combined chart
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(
                x=daily["date"], y=daily["passengers"],
                name="Historical", mode="lines",
                line=dict(color="#3b82f6", width=2),
                fill="tozeroy", fillcolor="rgba(59,130,246,0.07)",
            ))
            # MA
            ma = daily["passengers"].rolling(7, min_periods=1).mean()
            fig_pred.add_trace(go.Scatter(
                x=daily["date"], y=ma,
                name="7-Day Moving Avg", mode="lines",
                line=dict(color="#f59e0b", width=1.8, dash="dot"),
            ))
            # Predicted fill
            fig_pred.add_trace(go.Scatter(
                x=preds["date"], y=preds["predicted"],
                name="Forecast", mode="lines+markers",
                line=dict(color="#10b981", width=2.5),
                marker=dict(size=7, color="#10b981",
                            symbol=["star" if h else "circle" for h in preds["is_holiday"]]),
                fill="tozeroy", fillcolor="rgba(16,185,129,0.07)",
            ))
            # Holiday markers
            h_preds = preds[preds["is_holiday"]]
            if not h_preds.empty:
                fig_pred.add_trace(go.Scatter(
                    x=h_preds["date"], y=h_preds["predicted"],
                    name="Holiday Forecast", mode="markers",
                    marker=dict(size=14, color="#f59e0b", symbol="star"),
                    hovertemplate="<b>Holiday</b><br>%{x}<br>Predicted: %{y:,}<extra></extra>",
                ))
            # Divider line
            last_hist = daily["date"].max()
            fig_pred.add_vline(x=last_hist, line_dash="dash",
                               line_color="rgba(148,163,184,0.3)", line_width=1.5)
            fig_pred.add_annotation(
                x=last_hist, y=1, yref="paper", text="Forecast →",
                showarrow=False, font=dict(color="#64748b", size=11),
                xanchor="left", xshift=8,
            )
            fig_pred.update_layout(
                plot_bgcolor="#111827", paper_bgcolor="#111827",
                font=dict(color="#94a3b8", size=12),
                xaxis=dict(gridcolor="#1e2a3a", color="#64748b"),
                yaxis=dict(gridcolor="#1e2a3a", color="#64748b", title="Passengers"),
                legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
                hovermode="x unified",
                margin=dict(l=10, r=10, t=10, b=10),
                height=360,
            )
            st.plotly_chart(fig_pred, use_container_width=True)

            # Prediction cards (2 weeks, 7 per row)
            st.markdown("**Day-by-Day Forecast**")
            row1 = preds.iloc[:7]
            row2 = preds.iloc[7:]
            for chunk in [row1, row2]:
                cols = st.columns(7)
                for i, (_, pred) in enumerate(chunk.iterrows()):
                    with cols[i]:
                        holiday_tag = "<div class='pred-hol'>🎉 Holiday</div>" if pred["is_holiday"] else ""
                        pred_val = f"{pred['predicted']:,}"
                        st.markdown(f"""
                        <div class='pred-card'>
                          <div class='pred-date'>{pd.Timestamp(pred['date']).strftime('%a %b %d')}</div>
                          <div class='pred-value'>{pred_val}</div>
                          <div class='pred-sub'>passengers</div>
                          {holiday_tag}
                        </div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

# ============================================================ TAB 4: RECOMMENDATIONS
with tab4:
    recs = generate_recommendations(df_all)
    n_critical = sum(1 for r in recs if "Critical" in r["priority"])
    n_high     = sum(1 for r in recs if r["priority"].startswith("🟠"))
    n_medium   = sum(1 for r in recs if r["priority"].startswith("🟡"))

    st.markdown(
        f"### Resource Allocation Recommendations &nbsp;"
        f"<span style='font-size:0.75rem;color:#94a3b8;'>"
        f"🔴 {n_critical} Critical &nbsp;|&nbsp; 🟠 {n_high} High &nbsp;|&nbsp; 🟡 {n_medium} Medium"
        f"</span>", unsafe_allow_html=True
    )
    st.markdown(
        "<div style='font-size:0.82rem;color:#64748b;margin-bottom:20px;'>"
        "Rule-based engine analysing average occupancy, delay patterns, platform conflicts, "
        "and holiday demand surges across all routes.</div>",
        unsafe_allow_html=True,
    )

    if not recs:
        st.success("✅ No critical recommendations — system looks well-balanced!")
    else:
        col_a, col_b = st.columns(2)
        for i, rec in enumerate(recs):
            col = col_a if i % 2 == 0 else col_b
            prio_lower = "critical" if "Critical" in rec["priority"] else \
                         "high"     if rec["priority"].startswith("🟠") else "medium"
            with col:
                st.markdown(f"""
                <div class='rec-card rec-{prio_lower}'>
                  <div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px;'>
                    <div>
                      <div class='rec-title'>{rec["priority"]} {rec["title"]}</div>
                      <div class='rec-route'>🚦 {rec["route"]}</div>
                    </div>
                  </div>
                  <div class='rec-desc'>{rec["desc"]}</div>
                  <div class='rec-impact'>📈 Impact: {rec["impact"]}</div>
                  <div class='rec-action'>→ Suggested Action: {rec["action"]}</div>
                </div>
                """, unsafe_allow_html=True)

# ============================================================ TAB 5: ABOUT
with tab5:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 30px;'>
      <div style='font-size:4rem;filter:drop-shadow(0 0 16px rgba(59,130,246,0.5))'>🚄</div>
      <div style='font-family:Outfit;font-size:2rem;font-weight:800;
        background:linear-gradient(90deg,#60a5fa,#06b6d4);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>RailSmart</div>
      <div style='color:#64748b;font-size:0.88rem;margin-top:4px;'>Smart Railway Resource Planning System</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        **📦 Dataset**
        - Synthetic dataset generated in-app
        - **10 routes** across major Indian city pairs
        - **90 days** of data (Jan – Mar 2026)
        - **6 time slots** per day → **~5,400 records**
        - Realistic demand: holiday surges, weekend peaks, random delays (18% rate)
        """)
        st.markdown("""
        **🔮 Prediction Model**
        - **Ordinary Least Squares** (linear regression) on daily passenger totals
        - **Day-of-week seasonal factors** derived from historical averages
        - **Holiday multiplier** (×1.4) for known public holidays
        - 14-day forward projections
        """)
        st.markdown("""
        **🛠️ Tech Stack**
        - Python · Streamlit · Pandas · NumPy · Plotly
        - No external API or database — fully self-contained
        """)
    with c2:
        st.markdown("""
        **💡 Recommendation Engine**
        - Rule-based analysis of route-level average occupancy
        - 🔴 **Critical** (≥90%): Add coaches / deploy extra train
        - 🟠 **High** (≥80%): Schedule additional coaches at peak hours
        - 🟡 **Medium** (≤40%): Reduce coaches / consolidate runs
        - ⏱️ **Delay alerts** when delay rate ≥25%
        - 🏗️ **Platform conflict** detection (3+ trains on same platform)
        - 🎉 **Holiday preparedness** warnings
        """)
        st.markdown("**🚆 Routes Covered**")
        for r in ROUTES:
            st.markdown(f"- `{r['id']}` &nbsp; {r['name']}")
