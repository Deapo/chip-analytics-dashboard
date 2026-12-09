"""Home page. Start the app with:  streamlit run Home.py"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.ui import (ACCENT, defect_heatmap, get_data, page_header, representative_index,
                    section, style, wafer_gallery)
from src.wafer_data import FAILURE_TYPES, sample_weights

st.set_page_config(page_title="Chip Analytics Dashboard", page_icon="🔬", layout="wide")

meta, maps, source = get_data()
page_header(
    "Chip Analytics Dashboard",
    "How many chips on each wafer work, which defect patterns appear, "
    "and can a model recognise them automatically?",
    source,
)

# ---------- Key numbers ----------
# The sample keeps every defect wafer but only some "none" wafers, so plain
# averages over-count defects. Weights turn the sample back into fab-wide estimates.
w = sample_weights(meta, source)
is_defect = (meta["failure_type"] != "none").to_numpy()
fab_yield = np.average(meta["yield_pct"], weights=w)
fab_defect_share = np.average(is_defect, weights=w) * 100
sample_defect_share = is_defect.mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Wafers analysed", f"{len(meta):,}", border=True,
          help="Labelled wafers kept after preprocessing.")
c2.metric("Production lots", f"{meta['lot'].nunique():,}", border=True,
          help="A lot is a batch of wafers processed together (up to 25).")
c3.metric("Average yield (fab estimate)", f"{fab_yield:.1f}%", border=True,
          help="Share of working dies per wafer, re-weighted to the full labelled dataset.")
c4.metric("Wafers with a defect pattern", f"{fab_defect_share:.1f}%", border=True,
          help=f"Fab estimate. In the sample itself it is {sample_defect_share:.1f}%, "
               "because every defect wafer was kept but only some normal ones.")

with st.expander("Why are these numbers re-weighted?"):
    st.write(
        f"To keep the dataset small, preprocessing keeps all defect wafers but only "
        f"{(~is_defect).sum():,} of the normal ('none') wafers. In that sample, "
        f"{sample_defect_share:.1f}% of wafers have a defect pattern, far more than in the fab. "
        "Each kept normal wafer is therefore counted as several wafers when computing "
        "the numbers above, which brings them back to fab-wide estimates."
    )

# ---------- Overview charts ----------
left, right = st.columns(2)

with left, st.container(border=True):
    section("Which defect patterns are most common?",
            "Wafers per pattern, among wafers that have a defect pattern.")
    counts = meta.loc[is_defect, "failure_type"].value_counts().sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h",
                           marker=dict(color=ACCENT, cornerradius=4),
                           hovertemplate="%{y}: %{x:,} wafers<extra></extra>"))
    fig.update_xaxes(title="Wafers")
    st.plotly_chart(style(fig, height=360), width="stretch")

with right, st.container(border=True):
    section("Where on the wafer do defects appear?",
            "Share of wafers with a defective die at each position. Darker = more often.")
    st.plotly_chart(defect_heatmap(maps, height=360), width="stretch")

# ---------- The 9 patterns ----------
with st.container(border=True):
    section("What do the defect patterns look like?",
            "One typical wafer per pattern. Light blue = working die, red = defective die.")
    patterns = [p for p in FAILURE_TYPES if p in set(meta["failure_type"])]
    picks = [representative_index(meta, maps, p) for p in patterns]
    st.plotly_chart(wafer_gallery([maps[i] for i in picks], patterns, height=160), width="stretch")

# ---------- Where to go next ----------
st.markdown("#### Explore")
a, b, c, d = st.columns(4)
with a, st.container(border=True):
    st.page_link("pages/1_Wafer_Yield.py", label="Wafer Yield", icon="📈")
    st.caption("Filter by pattern and lot, follow yield over production, "
               "and see where defects cluster.")
with b, st.container(border=True):
    st.page_link("pages/2_AI_Classifier.py", label="AI Classifier", icon="🤖")
    st.caption("A Random Forest that recognises the 9 patterns, with its test results.")
with c, st.container(border=True):
    st.page_link("pages/3_Wafer_Diagnosis.py", label="Wafer Diagnosis", icon="🩺")
    st.caption("Diagnose one wafer: likely pattern, where to look first, "
               "and similar wafers from history.")
with d, st.container(border=True):
    st.markdown("🧩 **ASIC Report**")
    st.caption("Synthesis results of my Verilog designs. Coming next.")
