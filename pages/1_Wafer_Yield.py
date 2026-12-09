import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import (ACCENT, ACCENT_LIGHT, defect_heatmap, get_data, page_header,
                    section, style, wafer_gallery)
from src.wafer_data import FAILURE_TYPES

st.set_page_config(page_title="Wafer Yield", page_icon="📈", layout="wide")

meta, maps, source = get_data()
page_header("Wafer Yield",
            "Which lots perform worst, which patterns hurt yield most, and where defects cluster.",
            source)

MIN_WAFERS_PER_LOT = 10  # lots with fewer wafers give unreliable averages
N_GROUPS = 50            # the trend chart groups lots so 10,000+ lots stay readable

# ---------- Filters (sidebar) ----------
st.sidebar.header("Filters")
types_present = [t for t in FAILURE_TYPES if t in set(meta["failure_type"])]
chosen = st.sidebar.multiselect("Failure type", types_present, default=types_present)
lo, hi = int(meta["lot_seq"].min()), int(meta["lot_seq"].max())
lot_range = st.sidebar.slider("Lot sequence", lo, hi, (lo, hi))

mask = meta["failure_type"].isin(chosen) & meta["lot_seq"].between(*lot_range)
view, view_maps = meta[mask], maps[mask.to_numpy()]

if view.empty:
    st.warning("No wafers match the filters.")
    st.stop()

# ---------- KPIs ----------
by_lot = view.groupby("lot").agg(yield_pct=("yield_pct", "mean"), wafers=("yield_pct", "size"))
big_lots = by_lot[by_lot["wafers"] >= MIN_WAFERS_PER_LOT]

c1, c2, c3 = st.columns(3)
c1.metric("Wafers", f"{len(view):,}", border=True)
c2.metric("Average yield", f"{view['yield_pct'].mean():.1f}%", border=True,
          help="Plain average over the filtered wafers (not re-weighted).")
if big_lots.empty:
    c3.metric(f"Weakest lot (≥{MIN_WAFERS_PER_LOT} wafers)", "–", border=True)
else:
    worst = big_lots["yield_pct"].idxmin()
    c3.metric(f"Weakest lot (≥{MIN_WAFERS_PER_LOT} wafers)", f"{big_lots['yield_pct'].min():.1f}%",
              border=True, help=f"{worst}, {int(big_lots.loc[worst, 'wafers'])} wafers. Lots with "
              f"fewer than {MIN_WAFERS_PER_LOT} wafers are skipped: one bad wafer would decide them.")

# ---------- Yield over production ----------
with st.container(border=True):
    lots_in_view = view["lot_seq"].nunique()
    if lots_in_view > N_GROUPS:
        section("Is yield stable across production?",
                f"Lots are grouped in production order into {N_GROUPS} groups with the same "
                "number of wafers. Line = average yield, band = middle 80% of wafers.")
        # qcut splits the lots into groups holding the same number of wafers
        groups = pd.qcut(view["lot_seq"].rank(method="first"), N_GROUPS, labels=False)
        trend = view.groupby(groups).agg(
            lot_mid=("lot_seq", "median"),
            mean=("yield_pct", "mean"),
            p10=("yield_pct", lambda s: s.quantile(0.10)),
            p90=("yield_pct", lambda s: s.quantile(0.90)),
        )
        fig = go.Figure([
            go.Scatter(x=trend["lot_mid"], y=trend["p90"], mode="lines", line=dict(width=0),
                       hoverinfo="skip"),
            go.Scatter(x=trend["lot_mid"], y=trend["p10"], mode="lines", line=dict(width=0),
                       fill="tonexty", fillcolor=ACCENT_LIGHT, hoverinfo="skip"),
            go.Scatter(x=trend["lot_mid"], y=trend["mean"], mode="lines+markers",
                       line=dict(color=ACCENT, width=2), marker=dict(size=5),
                       customdata=np.stack([trend["p10"], trend["p90"]], axis=1),
                       hovertemplate="Around lot %{x:,.0f}<br>Average %{y:.1f}%<br>"
                                     "Middle 80%%: %{customdata[0]:.0f}–%{customdata[1]:.0f}%"
                                     "<extra></extra>"),
        ])
    else:
        section("Is yield stable across production?", "Average yield of each lot, in production order.")
        per_lot = view.groupby("lot_seq", as_index=False)["yield_pct"].mean()
        fig = go.Figure(go.Scatter(x=per_lot["lot_seq"], y=per_lot["yield_pct"], mode="lines+markers",
                                   line=dict(color=ACCENT, width=2), marker=dict(size=6),
                                   hovertemplate="Lot %{x}<br>Yield %{y:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Lot (production order)")
    fig.update_yaxes(title="Yield (%)", range=[0, 100])
    st.plotly_chart(style(fig, height=320), width="stretch")

# ---------- Frequency vs severity ----------
left, right = st.columns(2)

with left, st.container(border=True):
    section("Which patterns are most frequent?", "Number of wafers per failure type.")
    counts = view["failure_type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker=dict(color=ACCENT, cornerradius=4),
                           hovertemplate="%{y}: %{x:,} wafers<extra></extra>"))
    fig.update_xaxes(title="Wafers")
    st.plotly_chart(style(fig, height=360), width="stretch")

with right, st.container(border=True):
    section("Which patterns hurt yield most?",
            "Yield of each wafer, by pattern. Box = middle half of wafers, line = median.")
    order = view.groupby("failure_type")["yield_pct"].median().sort_values().index.tolist()
    fig = px.box(view, x="yield_pct", y="failure_type", category_orders={"failure_type": order},
                 labels={"yield_pct": "Yield (%)", "failure_type": ""})
    fig.update_traces(marker_color=ACCENT, line_color=ACCENT, marker_size=3)
    st.plotly_chart(style(fig, height=360), width="stretch")

# ---------- Where do defects cluster? ----------
with st.container(border=True):
    section("Where on the wafer do defects cluster?")
    chart, notes = st.columns([3, 2])
    with chart:
        st.plotly_chart(defect_heatmap(view_maps, height=400), width="stretch")
    with notes:
        st.markdown(
            "**How to read it**\n\n"
            "- Each cell is one die position on the wafer.\n"
            "- Colour = share of the filtered wafers that have a defective die there.\n"
            "- A dark ring points to edge problems, a dark centre to centre problems.\n\n"
            "**Try it:** keep only `Edge-Ring` or `Center` in the filters and compare."
        )

# ---------- Example wafers ----------
with st.container(border=True):
    section("What do individual wafers look like?",
            "Light blue = working die, red = defective die.")
    pattern = st.selectbox("Pattern", chosen)
    idx = np.flatnonzero((view["failure_type"] == pattern).to_numpy())[:6]
    titles = [f"{view.iloc[i]['lot']} #{view.iloc[i]['wafer_index']}" for i in idx]
    st.plotly_chart(wafer_gallery([view_maps[i] for i in idx], titles, height=210), width="stretch")
