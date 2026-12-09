import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.diagnosis import GUIDANCE, LOW_CONFIDENCE, find_similar, parse_wafer_csv, to_model_input
from src.model import extract_features
from src.ui import (ACCENT, get_data, get_features, get_model, get_similarity_index, page_header, section,
                    style, wafer_figure, wafer_gallery)
from src.wafer_data import wafer_yield

st.set_page_config(page_title="Wafer Diagnosis", page_icon="🩺", layout="wide")

meta, maps, source = get_data()
page_header("Wafer Diagnosis",
            "A wafer failed test. What pattern is it, where should we look first, "
            "and has it happened before?",
            source)

with st.spinner("Preparing the model (only the first time)..."):
    result = get_model()
    index = get_similarity_index()
labels = result["labels"]


def to_csv(grid: np.ndarray) -> bytes:
    buf = io.StringIO()
    pd.DataFrame(grid).to_csv(buf, header=False, index=False)
    return buf.getvalue().encode()


# ---------- 1. Choose a wafer ----------
with st.container(border=True):
    section("1. Choose a wafer to diagnose")
    mode = st.radio("Input", ["Pick a wafer from history", "Upload a wafer map (CSV)"],
                    horizontal=True, label_visibility="collapsed")

    grid, row_index, recorded_label = None, None, None

    if mode == "Pick a wafer from history":
        # Only test wafers: the model never saw them while learning
        test_idx = result["test_index"]
        if "diag_pick" not in st.session_state:
            # Start on a clear example: a wafer with a defect pattern that the model gets right.
            # "Pick a random wafer" then shows the full picture, mistakes included.
            sample = test_idx[:500]
            pred_sample = result["model"].predict(get_features()[sample])
            truth = meta["failure_type"].to_numpy()[sample]
            good = sample[(truth != "none") & (pred_sample == truth)]
            st.session_state.diag_pick = int(good[0] if len(good) else test_idx[0])
        a, b = st.columns([1, 3])
        if a.button("Pick a random wafer", type="primary"):
            st.session_state.diag_pick = int(np.random.choice(test_idx))
        row_index = st.session_state.diag_pick
        grid = maps[row_index]
        recorded_label = meta.iloc[row_index]["failure_type"]
        b.caption(f"{meta.iloc[row_index]['lot']}, wafer #{meta.iloc[row_index]['wafer_index']}. "
                  "Taken from the test set, so the model never saw it while learning.")
        b.download_button("Download this wafer as CSV (to try the upload)", to_csv(grid),
                          file_name="wafer_map.csv", mime="text/csv")
    else:
        st.caption("A grid of numbers with no header: 0 = no die, 1 = good die, 2 = defective die. "
                   "Any size; it is resized to 32 x 32 for the model.")
        upload = st.file_uploader("Wafer map CSV", type="csv", label_visibility="collapsed")
        if upload is None:
            example = maps[int(result["test_index"][0])]
            st.download_button("Download an example CSV", to_csv(example),
                               file_name="example_wafer_map.csv", mime="text/csv")
            st.stop()
        try:
            grid = parse_wafer_csv(upload)
        except ValueError as err:
            st.error(str(err))
            st.stop()

# ---------- 2. Predict ----------
model_input = to_model_input(grid)
features = extract_features(model_input[None])
probs = result["model"].predict_proba(features)[0]
order = np.argsort(probs)[::-1]
pred, confidence = labels[order[0]], probs[order[0]]

left, right = st.columns([2, 3])

with left, st.container(border=True):
    section("The wafer")
    st.plotly_chart(wafer_figure(grid, size=300), width="stretch")
    if row_index is not None:  # from history: use the numbers measured on the original map
        dies, yld = int(meta.iloc[row_index]["die_count"]), meta.iloc[row_index]["yield_pct"]
    else:
        dies, yld = np.count_nonzero(grid), wafer_yield(grid)
    c1, c2 = st.columns(2)
    c1.metric("Dies", f"{dies:,}")
    c2.metric("Yield", f"{yld:.1f}%")

with right, st.container(border=True):
    section("2. Diagnosis")
    c1, c2 = st.columns(2)
    c1.metric("Predicted pattern", pred, border=True)
    c2.metric("Confidence", f"{confidence * 100:.0f}%", border=True)
    if confidence < LOW_CONFIDENCE:
        st.warning("The model is unsure about this wafer. Review it manually before acting.",
                   icon="⚠️")
    if recorded_label is not None:
        match = "matches" if recorded_label == pred else "differs from"
        st.caption(f"The expert label in the dataset is **{recorded_label}**, which {match} "
                   "the prediction.")

    signature, advice = GUIDANCE.get(pred, ("", ""))
    st.markdown(f"**Where to look first: {signature}**")
    st.info(advice, icon="🔎")
    st.caption("A starting point for an engineer, not a diagnosis. Adapted from "
               "Averroes.ai, *Wafer Defect Map Analysis* (2026).")

    top = order[:3][::-1]
    fig = go.Figure(go.Bar(x=probs[top] * 100, y=np.array(labels)[top], orientation="h",
                           marker=dict(color=ACCENT, cornerradius=4),
                           hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 100], title="Top 3 patterns, confidence (%)")
    st.plotly_chart(style(fig, height=170), width="stretch")

# ---------- 3. Similar wafers in history ----------
with st.container(border=True):
    section("3. Has this happened before?",
            "The 6 wafers in history whose defects are most similarly placed (based on the "
            "same 78 features the model uses).")
    idx, _ = find_similar(index, features, k=6, exclude=row_index)
    similar = meta.iloc[idx]
    titles = [f"{r.lot} · {r.failure_type} · {r.yield_pct:.0f}%" for r in similar.itertuples()]
    st.plotly_chart(wafer_gallery([maps[i] for i in idx], titles, height=210), width="stretch")

    top_label = similar["failure_type"].mode().iat[0]
    n_same = int((similar["failure_type"] == top_label).sum())
    lots = ", ".join(sorted(similar["lot"].unique(), key=lambda s: int("".join(filter(str.isdigit, s)) or 0)))
    st.markdown(f"**{n_same} of 6** similar wafers were labelled **{top_label}**. "
                f"They come from: {lots}.")
    st.caption("Similar wafers from several lots suggest a recurring issue worth tracking; "
               "similar wafers from one lot point to a one-off event.")
