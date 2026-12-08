import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.model import extract_features
from src.ui import ACCENT, data_badge, get_data, get_model, style, wafer_figure

st.set_page_config(page_title="AI Classifier", page_icon="🔬", layout="wide")
st.title("AI Defect Classifier")
st.write(
    "A Random Forest learns to recognise the defect pattern of a wafer from "
    "78 simple features: defect density in blocks, rings and sectors of the wafer."
)

meta, maps, source = get_data()
data_badge(source)

with st.spinner("Training the model (only the first time)..."):
    result = get_model()

labels = result["labels"]

# ---------- Headline numbers ----------
c1, c2, c3 = st.columns(3)
c1.metric("Test accuracy", f"{result['accuracy'] * 100:.1f}%")
c2.metric("Macro F1", f"{result['macro_f1']:.2f}",
          help="Average F1 over the 9 classes, so rare patterns count as much as common ones.")
c3.metric("Train / test wafers", f"{result['n_train']:,} / {result['n_test']:,}")

left, right = st.columns([3, 2])

# ---------- Confusion matrix (row-normalised) ----------
with left:
    cm = result["confusion"].astype(float)
    cm_pct = np.divide(cm, cm.sum(axis=1, keepdims=True),
                       out=np.zeros_like(cm), where=cm.sum(axis=1, keepdims=True) > 0) * 100
    fig = go.Figure(go.Heatmap(
        z=cm_pct, x=labels, y=labels, colorscale="Blues", zmin=0, zmax=100,
        text=np.round(cm_pct).astype(int), texttemplate="%{text}",
        customdata=cm.astype(int),
        hovertemplate="True %{y} → predicted %{x}<br>%{z:.1f}% (%{customdata} wafers)<extra></extra>",
        colorbar=dict(title="%"),
    ))
    fig.update_layout(title="Confusion matrix (% of each true class)",
                      xaxis_title="Predicted", yaxis_title="True")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig, height=460), width="stretch")

# ---------- F1 per class ----------
with right:
    f1 = result["per_class_f1"]
    order = np.argsort(f1)
    fig = go.Figure(go.Bar(x=f1[order], y=np.array(labels)[order], orientation="h",
                           marker_color=ACCENT,
                           hovertemplate="%{y}: F1 %{x:.2f}<extra></extra>"))
    fig.update_layout(title="F1 score per class", xaxis=dict(range=[0, 1], title="F1"))
    st.plotly_chart(style(fig, height=460), width="stretch")

# ---------- Try one wafer ----------
st.subheader("Try a test wafer")
if "pick" not in st.session_state:
    st.session_state.pick = int(result["test_index"][0])
if st.button("Pick a random test wafer"):
    st.session_state.pick = int(np.random.choice(result["test_index"]))

i = st.session_state.pick
probs = result["model"].predict_proba(extract_features(maps[i : i + 1]))[0]
pred = labels[int(np.argmax(probs))]
true = meta.iloc[i]["failure_type"]

a, b = st.columns([1, 2])
with a:
    st.plotly_chart(wafer_figure(maps[i], size=300), width="stretch")
    st.write(f"**True:** {true}  \n**Predicted:** {pred} "
             f"{'✅' if pred == true else '❌'}")
with b:
    order = np.argsort(probs)
    fig = go.Figure(go.Bar(x=probs[order] * 100, y=np.array(labels)[order], orientation="h",
                           marker_color=ACCENT,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(title="Model confidence for this wafer", xaxis=dict(range=[0, 100], title="%"))
    st.plotly_chart(style(fig, height=320), width="stretch")
