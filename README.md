# Chip Analytics Dashboard

A web dashboard for semiconductor wafer test data. It shows how many chips on each wafer work, which defect patterns appear, and uses a machine learning model to diagnose a failed wafer: its likely defect pattern, where to look first, and similar wafers from history.

Built with Python and Streamlit on **WM-811K**, a public dataset of 811,457 wafer maps from a real fab.

**Live demo:** <https://chip-analytics-dashboard.streamlit.app/>

![Wafer Diagnosis page](docs/screenshots/wafer_diagnosis.png)

## The problem

When a wafer fails test, an engineer has to look at its map, decide what kind of failure it is, and dig through history to see whether it happened before. This dashboard automates that first pass and gives an overview of yield across production.

## Pages

| Page | What it answers |
|---|---|
| **Home** | Fab-wide yield and defect rate, which defect patterns are most common, and where on the wafer defects appear |
| **Wafer Yield** | Is yield stable across production? Which patterns are most frequent, and which hurt yield most? Filters by pattern and lot |
| **AI Classifier** | How well can a model recognise the 9 defect patterns? Test accuracy, confusion matrix, F1 per class, single-wafer demo |
| **Wafer Diagnosis** | Pick a wafer or upload a CSV wafer map: predicted pattern with confidence, where to look first, and the 6 most similar wafers in history with their lots |

| Home | Wafer Yield | AI Classifier |
|---|---|---|
| ![Home](docs/screenshots/home.png) | ![Wafer Yield](docs/screenshots/wafer_yield.png) | ![AI Classifier](docs/screenshots/ai_classifier.png) |

## How the classifier works

Each wafer map is resized to 32x32 and described by **83 features**:

- **Where the defects are (78):** defect density on an 8x8 grid, in 5 rings from centre to edge, in 8 angular slices (sorted, so rotation does not matter), and overall.
- **What shape they form (5):** size of the largest cluster of touching defects, how elongated it is, number of clusters, and how many defects lie on one straight line.

A Random Forest (150 trees, balanced class weights) is trained on the dataset's training split and evaluated on its test split.

## Results

| Metric (test set, 19,211 wafers) | Location features only | + shape features |
|---|---|---|
| Accuracy | 64.7% | **73.4%** |
| Macro F1 | 0.57 | **0.62** |
| Scratch F1 | 0.05 | **0.25** |

Density features alone could not tell a thin scratch from scattered defects: when the model predicted "Scratch", it was right only 3% of the time. Adding shape features raised that to 20%. Scratch is still the hardest pattern.

## Data and preprocessing

- Source: [WM-811K wafer map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (Kaggle, CC0). 172,950 of the 811,457 wafers are labelled by experts.
- Kept: all 25,519 labelled defect wafers and a random 15,000 of the 147,431 normal ("none") wafers, so the processed data stays small (about 6 MB).
- Because normal wafers are under-sampled, the home page re-weights them to give **fab-wide estimates** (average yield 88.3%, 14.8% of wafers with a defect pattern) instead of sample values.
- Yield is computed on each original map before resizing.

## Limitations

- Maps are resized to 32x32, which loses detail, especially for thin scratches.
- The "where to look first" guidance is a starting point adapted from public wafer-map analysis guides, not a root-cause diagnosis.
- The model confidence is often below 50%; the diagnosis page flags these wafers for manual review.

## Tech stack

Python · Streamlit · pandas · NumPy · SciPy · scikit-learn · Plotly

## Run locally

```bash
git clone https://github.com/Deapo/chip-analytics-dashboard.git
cd chip-analytics-dashboard
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run Home.py
```

The processed data is included. To rebuild it from the raw Kaggle file, put `LSWMD.pkl` in `data/` and run:

```bash
python scripts/prepare_data.py --input data/LSWMD.pkl
python scripts/train_model.py     # prints accuracy, macro F1 and F1 per class
```

## Project structure

```
Home.py                    overview page
pages/                     Wafer Yield, AI Classifier, Wafer Diagnosis
src/wafer_data.py          load data, compute yield, resize maps, sample weights
src/model.py               83 features + Random Forest training and evaluation
src/diagnosis.py           CSV upload, guidance per pattern, similar-wafer search
src/ui.py                  shared layout, styling and charts
scripts/                   preprocess WM-811K, make synthetic data, train from the command line
data/processed/            processed dataset used by the app
```

## Author

**Nguyễn Phi Phụng**, final-year Information Technology student at the University of Transportation Ho Chi Minh City. GitHub: [Deapo](https://github.com/Deapo)
