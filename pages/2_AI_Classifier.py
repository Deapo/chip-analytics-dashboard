import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.model import extract_features
from src.ui import ACCENT, get_data, get_model, page_header, section, style, wafer_figure

st.set_page_config(page_title="AI Classifier", page_icon="🤖", layout="wide")

meta, maps, source = get_data()
page_header("AI Defect Classifier",
            "Can a model recognise the defect pattern of a wafer on its own?",
            source)

with st.expander("How the model works"):
    st.markdown(
        "Each wafer is summarised by **78 numbers** that describe where its defects are:\n\n"
        "- **64** defect densities on an 8x8 grid: *which area?* (Loc, Scratch)\n"
        "- **5** densities in rings from centre to edge: *how far from the centre?* "
        "(Center, Donut, Edge-Ring)\n"
        "- **8** densities in angular slices, sorted: *pushed to one side?* (Edge-Loc vs Edge-Ring)\n"
        "- **1** overall defect ratio: *how much?* (none, Random, Near-full)\n\n"
        "A **Random Forest** (150 decision trees that vote) learns from the training wafers "
        "and is scored on test wafers it has never seen. Rare patterns are given more weight "
        "while learning (`class_weight='balanced'`)."
    )

with st.spinner("Training the model (only the first time)..."):
    result = get_model()

labels = result["labels"]

# ---------- Headline numbers ----------
c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{result['accuracy'] * 100:.1f}%", border=True,
          help="Share of test wafers whose pattern was predicted correctly.")
c2.metric("Macro F1", f"{result['macro_f1']:.2f}", border=True,
          help="Average F1 over the 9 classes, so rare patterns count as much as common ones.")
c3.metric("Train / test wafers", f"{result['n_train']:,} / {result['n_test']:,}", border=True)

left, right = st.columns([3, 2])

# ---------- Confusion matrix (row-normalised) ----------
with left, st.container(border=True):
    section("Which patterns does the model confuse?",
            "Each row is a true pattern; numbers show where its wafers were predicted (% of the row).")
    cm = result["confusion"].astype(float)
    cm_pct = np.divide(cm, cm.sum(axis=1, keepdims=True),
                       out=np.zeros_like(cm), where=cm.sum(axis=1, keepdims=True) > 0) * 100
    fig = go.Figure(go.Heatmap(
        z=cm_pct, x=labels, y=labels, colorscale="Blues", zmin=0, zmax=100,
        text=np.round(cm_pct).astype(int), texttemplate="%{text}",
        customdata=cm.astype(int),
        hovertemplate="True %{y} → predicted %{x}<br>%{z:.1f}% (%{customdata} wafers)<extra></extra>",
        colorbar=dict(title="%", thickness=12),
    ))
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="True", autorange="reversed", showgrid=False)
    st.plotly_chart(style(fig, height=460), width="stretch")

# ---------- F1 per class ----------
with right, st.container(border=True):
    section("Which patterns are easiest to recognise?",
            "F1 per class: 1 = perfect, 0 = never right.")
    f1 = result["per_class_f1"]
    order = np.argsort(f1)
    fig = go.Figure(go.Bar(x=f1[order], y=np.array(labels)[order], orientation="h",
                           marker=dict(color=ACCENT, cornerradius=4),
                           hovertemplate="%{y}: F1 %{x:.2f}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], title="F1")
    st.plotly_chart(style(fig, height=460), width="stretch")

# ---------- Try one wafer ----------
with st.container(border=True):
    section("Try it on a test wafer", "A wafer the model did not see while learning.")
    if "pick" not in st.session_state:
        st.session_state.pick = int(result["test_index"][0])
    if st.button("Pick a random test wafer", type="primary"):
        st.session_state.pick = int(np.random.choice(result["test_index"]))

    i = st.session_state.pick
    probs = result["model"].predict_proba(extract_features(maps[i: i + 1]))[0]
    pred = labels[int(np.argmax(probs))]
    true = meta.iloc[i]["failure_type"]

    a, b = st.columns([1, 2])
    with a:
        st.plotly_chart(wafer_figure(maps[i], size=280), width="stretch")
        if pred == true:
            st.success(f"True: **{true}** · Predicted: **{pred}**", icon="✅")
        else:
            st.error(f"True: **{true}** · Predicted: **{pred}**", icon="❌")
    with b:
        order = np.argsort(probs)
        fig = go.Figure(go.Bar(x=probs[order] * 100, y=np.array(labels)[order], orientation="h",
                               marker=dict(color=ACCENT, cornerradius=4),
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_xaxes(range=[0, 100], title="Model confidence (%)")
        st.plotly_chart(style(fig, height=320), width="stretch")
