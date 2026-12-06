# Chip Analytics Dashboard

A web dashboard for semiconductor wafer data: yield analysis and AI-based defect pattern classification, built with Python and Streamlit on the WM-811K wafer map dataset (Kaggle).

<!-- TODO: add the live demo link and screenshots -->
**Live demo:** _coming soon_

## Pages

| Page | What it shows |
|---|---|
| Home | Key numbers: wafers, lots, average yield, share of wafers with a defect pattern |
| Wafer Yield | Yield per lot, defect pattern mix, yield spread per pattern, a heatmap of where defects cluster, example wafer maps |
| AI Classifier | A Random Forest that recognises 9 defect patterns, with test accuracy, confusion matrix, F1 per class, and a "try a wafer" demo |
| ASIC Report | Synthesis results of my Verilog designs (in progress) |

## How the classifier works

Each wafer map (resized to 32x32) is turned into 78 features that describe where the defects are:

- defect density in 8x8 blocks (a coarse picture of the wafer)
- defect density in 5 rings from centre to edge (separates Center, Donut, Edge-Ring)
- defect density in 8 angular sectors, sorted so rotation does not matter (Edge-Loc, Scratch)
- overall defect ratio (Random, Near-full)

A Random Forest with balanced class weights is trained on the dataset's training split and evaluated on its test split.

## Tech stack

Python, Streamlit, pandas, NumPy, Plotly, scikit-learn

## Run locally

```bash
git clone https://github.com/Deapo/chip-analytics-dashboard.git
cd chip-analytics-dashboard
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/make_sample_data.py   # synthetic data, works without Kaggle
streamlit run Home.py
```

To use the real dataset, download `LSWMD.pkl` from Kaggle into `data/`, then:

```bash
python scripts/prepare_data.py --input data/LSWMD.pkl
```

## Project structure

```
Home.py                 # home page
pages/                  # one file per dashboard page
src/wafer_data.py       # load data, compute yield, resize maps
src/model.py            # features + Random Forest training and evaluation
src/ui.py               # shared chart style, caching, wafer plot
scripts/                # make sample data, prepare real data, train from the command line
data/                   # processed data (raw Kaggle file is not committed)
```

## Author

**Nguyễn Phi Phụng**, final-year Information Technology student at the University of Transportation Ho Chi Minh City. GitHub: [Deapo](https://github.com/Deapo)
