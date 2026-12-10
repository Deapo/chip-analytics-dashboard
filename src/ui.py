"""Shared helpers for every dashboard page: cached data, layout pieces, charts."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.wafer_data import load_dataset

LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo.svg"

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


@st.cache_data
def get_features():
    """The 83 features of every wafer: loaded from disk if saved, else computed once."""
    from src.model import extract_features, load_features

    _, maps, _ = get_data()
    saved = load_features(len(maps))
    return saved if saved is not None else extract_features(maps)


@st.cache_resource
def get_model():
    """The trained model: loaded from disk if saved, else trained once."""
    from src.model import load_model, train_and_evaluate

    meta, maps, _ = get_data()
    saved = load_model(len(meta))
    return saved if saved is not None else train_and_evaluate(meta, maps, features=get_features())


@st.cache_resource
def get_similarity_index():
    """Nearest-neighbour index over all wafers, built once."""
    from src.diagnosis import build_index

    return build_index(get_features())


# ---------- Layout pieces ----------

CSS = """
<style>
/* Page background is light grey; cards are white so they stand out */
[class*="st-key-card-"] {
    background: #ffffff;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(15, 39, 71, 0.06);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    animation: fadeUp 0.45s ease-out both;
}
[class*="st-key-card-"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 24px rgba(15, 39, 71, 0.10);
}

/* Key-number cards: white, accent bar on the left, lift on hover */
[data-testid="stMetric"] {
    background: #ffffff;
    border-left: 4px solid #257de0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(15, 39, 71, 0.06);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    animation: fadeUp 0.45s ease-out both;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 24px rgba(15, 39, 71, 0.10);
}
[data-testid="stMetricValue"] { color: #0f2747; }

/* Header banner at the top of every page */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #0f2747 0%, #1d4f91 55%, #257de0 100%);
    border-radius: 16px; padding: 28px 32px; margin-bottom: 18px; color: #ffffff;
    animation: fadeUp 0.45s ease-out both;
}
.hero h1 { color: #ffffff !important; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0; }
.hero p { color: #dbe7f7; font-size: 1.05rem; margin: 0 0 14px 0; max-width: 720px; }
.hero .badge {
    display: inline-block; background: rgba(255, 255, 255, 0.14); color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.25); border-radius: 999px;
    padding: 3px 12px; margin: 0 6px 6px 0; font-size: 0.82rem;
}
.hero svg { position: absolute; right: 28px; top: 50%; transform: translateY(-50%); opacity: 0.9; }

/* Chart titles: a question with a small accent bar */
.sec-title {
    font-size: 1.15rem; font-weight: 600; color: #0f2747;
    border-left: 4px solid #257de0; padding-left: 10px; margin: 4px 0 2px 0;
}
.sec-cap { color: #6b7280; font-size: 0.88rem; margin: 2px 0 8px 14px; }

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
@media (prefers-reduced-motion: reduce) {
    [class*="st-key-card-"], [data-testid="stMetric"], .hero { animation: none; transition: none; }
}
@media (max-width: 900px) { .hero svg { display: none; } }
</style>
"""


def _wafer_svg(size: int = 150) -> str:
    """Small decorative wafer for the header: a circle of dies, a few of them red."""
    n, cell = 13, size / 13
    c = (n - 1) / 2
    bad = {(2, 6), (3, 9), (5, 3), (6, 10), (8, 8), (9, 4), (10, 7), (7, 1)}
    rects = []
    for r in range(n):
        for k in range(n):
            if (r - c) ** 2 + (k - c) ** 2 <= (c + 0.2) ** 2:
                fill = "#ff8a7a" if (r, k) in bad else "rgba(255,255,255,0.55)"
                rects.append(f"<rect x='{k * cell + 1:.1f}' y='{r * cell + 1:.1f}' "
                             f"width='{cell - 2:.1f}' height='{cell - 2:.1f}' rx='2' fill='{fill}'/>")
    ring = (f"<circle cx='{size / 2}' cy='{size / 2}' r='{size / 2 + 4}' fill='none' "
            "stroke='rgba(255,255,255,0.35)' stroke-width='1.5'/>")
    return (f"<svg width='{size + 10}' height='{size + 10}' viewBox='-5 -5 {size + 10} {size + 10}' "
            f"aria-hidden='true'>{ring}{''.join(rects)}</svg>")


_cards = {"n": 0}


def page_header(title: str, subtitle: str, source: str) -> None:
    """Same header on every page: styles, logo, banner with title, purpose and data source."""
    _cards["n"] = 0
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo(str(LOGO), size="large")
    if source == "synthetic sample":
        badges = ["Synthetic sample data", "Run scripts/prepare_data.py for real wafers"]
    else:
        badges = ["WM-811K dataset", "811,457 wafers from a real fab", "172,950 labelled by experts"]
    badge_html = "".join(f"<span class='badge'>{b}</span>" for b in badges)
    st.markdown(f"<div class='hero'>{_wafer_svg()}<h1>{title}</h1><p>{subtitle}</p>"
                f"<div>{badge_html}</div></div>", unsafe_allow_html=True)


def card():
    """A white card that lifts on hover. Each card gets a stable key so CSS can style it."""
    _cards["n"] += 1
    return st.container(border=True, key=f"card-{_cards['n']}")


def section(question: str, caption: str | None = None) -> None:
    """Each chart answers one question; the question is its title."""
    st.markdown(f"<div class='sec-title'>{question}</div>", unsafe_allow_html=True)
    if caption:
        st.markdown(f"<div class='sec-cap'>{caption}</div>", unsafe_allow_html=True)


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
