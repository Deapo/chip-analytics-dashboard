import streamlit as st

from src.ui import data_badge, get_data

st.set_page_config(page_title="Chip Analytics Dashboard", page_icon="🔬", layout="wide")

st.title("Chip Analytics Dashboard")
st.write(
    "Wafer yield analysis and AI-based defect pattern classification, "
    "built on the WM-811K wafer map dataset."
)

meta, maps, source = get_data()
data_badge(source)

defect_share = (meta["failure_type"] != "none").mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Wafers", f"{len(meta):,}")
c2.metric("Lots", f"{meta['lot'].nunique():,}")
c3.metric("Average yield", f"{meta['yield_pct'].mean():.1f}%")
c4.metric("Defective wafers", f"{defect_share:.1f}%")

st.subheader("Pages")
st.markdown(
    """
- **Wafer Yield**: yield by lot, defect pattern mix, and where defects cluster on the wafer.
- **AI Classifier**: a Random Forest that recognises 9 defect patterns, with its test results.
- **ASIC Report**: synthesis results of my Verilog designs (coming next).
"""
)
