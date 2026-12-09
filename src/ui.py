"""Shared helpers for every dashboard page: cached data, layout pieces, charts."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.wafer_data import load_dataset

# One accent colour for single-series charts; sequential blues for magnitudes
ACCENT = "#257de0"
ACCENT_LIGHT = "rgba(37, 125, 224, 0.18)"
INK = "#1f2937"
GRID = "#e8ecf2"
# Wafer map colours: outside / good die / defective die
WAFER_COLORS = [[0.0, "#ffffff"], [0.33, "#ffffff"], [0.34, "#d6e4f5"],
                [0.66, "#d6e4f5"], [0.67, "#c0392b"], [1.0, "#c0392b"]]


# ---------- Data (cached: loaded or trained once, reused by every page) ----------

@st.cache_data
def get_data():
    return load_dataset()


@st.cache_resource
def get_model():
    from src.model import train_and_evaluate  # imported here so pages without AI still work

    meta, maps, _ = get_data()
    return train_and_evaluate(meta, maps)


@st.cache_data
def get_features():
    """The 78 features of every wafer, computed once."""
    from src.model import extract_features

    _, maps, _ = get_data()
    return extract_features(maps)


@st.cache_resource
def get_similarity_index():
    """Nearest-neighbour index over all wafers, built once."""
    from src.diagnosis import build_index

    return build_index(get_features())


# ---------- Layout pieces ----------

def page_header(title: str, subtitle: str, source: str) -> None:
    """Same header on every page: title, one-line purpose, data source."""
    st.title(title)
    st.markdown(f"<p style='font-size:1.1rem;color:#4b5563;margin-top:-0.6rem'>{subtitle}</p>",
                unsafe_allow_html=True)
    if source == "synthetic sample":
        st.info("Showing **synthetic sample data**. Run `scripts/prepare_data.py` "
                "with the WM-811K file to use real wafers.", icon="ℹ️")
    else:
        st.caption("Data: WM-811K wafer map dataset (Kaggle, CC0), 811,457 wafers "
                   "from a real fab, of which 172,950 are labelled by experts.")


def section(question: str, caption: str | None = None) -> None:
    """Each chart answers one question; the question is its title."""
    st.markdown(f"#### {question}")
    if caption:
        st.caption(caption)


# ---------- Charts ----------

def style(fig: go.Figure, height: int = 340) -> go.Figure:
    """Quiet axes and grid so the data stands out; transparent so it sits in a card."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13, color=INK),
        hoverlabel=dict(font_size=13),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd2dc", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor="#cbd2dc", zeroline=False)
    return fig


def wafer_figure(wafer_map: np.ndarray, title: str = "", size: int = 220) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=wafer_map, zmin=0, zmax=2, colorscale=WAFER_COLORS, showscale=False,
        hovertemplate="row %{y}, col %{x}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13), x=0.5, xanchor="center"),
        height=size, margin=dict(l=0, r=0, t=30 if title else 0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", autorange="reversed")
    return fig


def wafer_gallery(wafer_maps: list, titles: list, height: int = 190) -> go.Figure:
    """Several wafers side by side in ONE figure, so every wafer keeps its round shape."""
    n = len(wafer_maps)
    fig = make_subplots(rows=1, cols=n, subplot_titles=titles, horizontal_spacing=0.015)
    for k, wafer in enumerate(wafer_maps, start=1):
        fig.add_trace(go.Heatmap(z=wafer, zmin=0, zmax=2, colorscale=WAFER_COLORS, showscale=False,
                                 hovertemplate=f"{titles[k - 1]}<extra></extra>"), row=1, col=k)
        fig.update_xaxes(visible=False, row=1, col=k)
        fig.update_yaxes(visible=False, autorange="reversed", scaleanchor=f"x{'' if k == 1 else k}",
                         row=1, col=k)
    fig.update_annotations(font_size=12)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=28, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def defect_heatmap(maps: np.ndarray, height: int = 380) -> go.Figure:
    """Share of wafers with a defective die at each position."""
    on_wafer = (maps > 0).mean(axis=0) > 0.5
    density = np.where(on_wafer, (maps == 2).mean(axis=0) * 100, np.nan)
    fig = go.Figure(go.Heatmap(
        z=density, colorscale="Blues", colorbar=dict(title="%", thickness=12),
        hovertemplate="row %{y}, col %{x}<br>%{z:.1f}% of wafers defective here<extra></extra>",
    ))
    fig.update_yaxes(scaleanchor="x", autorange="reversed", visible=False)
    fig.update_xaxes(visible=False)
    return style(fig, height=height)


def representative_index(meta: pd.DataFrame, maps: np.ndarray, pattern: str) -> int | None:
    """Pick the wafer of a pattern with a typical (median) defect ratio,
    so the example is neither the mildest nor the most extreme case."""
    idx = np.flatnonzero((meta["failure_type"] == pattern).to_numpy())
    if len(idx) == 0:
        return None
    ratio = (maps[idx] == 2).sum(axis=(1, 2)) / np.maximum((maps[idx] > 0).sum(axis=(1, 2)), 1)
    return int(idx[np.argsort(ratio)[len(ratio) // 2]])
