"""Shared helpers for every dashboard page: cached data, colours, wafer plots."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.wafer_data import load_dataset

# One accent colour for single-series charts; sequential blues for magnitudes
ACCENT = "#257de0"
# Wafer map colours: outside / good die / defective die
WAFER_COLORS = [[0.0, "#ffffff"], [0.33, "#ffffff"], [0.34, "#d6e4f5"],
                [0.66, "#d6e4f5"], [0.67, "#c0392b"], [1.0, "#c0392b"]]


@st.cache_data
def get_data():
    """Loaded once, then reused by every page (st.cache_data)."""
    return load_dataset()


@st.cache_resource
def get_model():
    """Trained once per app start, then reused (st.cache_resource)."""
    from src.model import train_and_evaluate  # imported here so pages without AI still work

    meta, maps, _ = get_data()
    return train_and_evaluate(meta, maps)


def data_badge(source: str) -> None:
    if source == "synthetic sample":
        st.info("Showing **synthetic sample data**. Run `scripts/prepare_data.py` "
                "with the WM-811K file to use real wafers.", icon="ℹ️")
    else:
        st.caption("Data: WM-811K wafer map dataset (Kaggle).")


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    """Quiet axes and grid so the data stands out."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
        font=dict(size=13),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", linecolor="#cccccc")
    return fig


def wafer_figure(wafer_map: np.ndarray, title: str = "", size: int = 220) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=wafer_map, zmin=0, zmax=2, colorscale=WAFER_COLORS, showscale=False,
        hovertemplate="row %{y}, col %{x}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)), height=size, width=size,
        margin=dict(l=0, r=0, t=30 if title else 0, b=0), plot_bgcolor="white",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", autorange="reversed")
    return fig
