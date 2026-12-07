import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import ACCENT, data_badge, get_data, style, wafer_figure
from src.wafer_data import FAILURE_TYPES

st.set_page_config(page_title="Wafer Yield", page_icon="🔬", layout="wide")
st.title("Wafer Yield")

meta, maps, source = get_data()
data_badge(source)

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
c1, c2, c3 = st.columns(3)
c1.metric("Wafers", f"{len(view):,}")
c2.metric("Average yield", f"{view['yield_pct'].mean():.1f}%")
c3.metric("Lowest lot yield", f"{view.groupby('lot')['yield_pct'].mean().min():.1f}%")

# ---------- Yield trend by lot ----------
by_lot = view.groupby("lot_seq", as_index=False)["yield_pct"].mean()
fig = px.line(by_lot, x="lot_seq", y="yield_pct",
              labels={"lot_seq": "Lot (in production order)", "yield_pct": "Average yield (%)"},
              title="Average yield per lot")
fig.update_traces(line=dict(color=ACCENT, width=2),
                  hovertemplate="Lot %{x}<br>Yield %{y:.1f}%<extra></extra>")
st.plotly_chart(style(fig), width="stretch")

left, right = st.columns(2)

# ---------- Defect pattern mix ----------
with left:
    counts = view["failure_type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker_color=ACCENT,
                           hovertemplate="%{y}: %{x:,} wafers<extra></extra>"))
    fig.update_layout(title="Wafers per failure type", xaxis_title="Wafers")
    st.plotly_chart(style(fig), width="stretch")

# ---------- Yield spread per pattern ----------
with right:
    order = view.groupby("failure_type")["yield_pct"].median().sort_values().index.tolist()
    fig = px.box(view, x="yield_pct", y="failure_type", category_orders={"failure_type": order},
                 labels={"yield_pct": "Yield (%)", "failure_type": ""},
                 title="Yield spread by failure type")
    fig.update_traces(marker_color=ACCENT, line_color=ACCENT)
    st.plotly_chart(style(fig), width="stretch")

# ---------- Where do defects cluster? ----------
st.subheader("Where defects cluster on the wafer")
st.caption("Share of wafers with a defective die at each position (darker = more often defective).")
on_wafer = (view_maps > 0).mean(axis=0) > 0.5
density = np.where(on_wafer, (view_maps == 2).mean(axis=0) * 100, np.nan)
fig = go.Figure(go.Heatmap(z=density, colorscale="Blues", colorbar=dict(title="%"),
                           hovertemplate="row %{y}, col %{x}<br>%{z:.1f}% defective<extra></extra>"))
fig.update_yaxes(scaleanchor="x", autorange="reversed", visible=False)
fig.update_xaxes(visible=False)
st.plotly_chart(style(fig, height=460), width="stretch")

# ---------- Example wafers ----------
st.subheader("Example wafers")
pattern = st.selectbox("Pattern", chosen)
idx = np.flatnonzero((view["failure_type"] == pattern).to_numpy())[:6]
cols = st.columns(6)
for col, i in zip(cols, idx):
    row = view.iloc[i]
    col.plotly_chart(wafer_figure(view_maps[i], f"{row['lot']} #{row['wafer_index']}"),
                     width="stretch")
st.caption("Light blue = good die, red = defective die.")
