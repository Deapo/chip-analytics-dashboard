"""Load wafer data for the dashboard.

Wafer map values (same convention as the WM-811K dataset):
    0 = no die (outside the wafer)
    1 = good die
    2 = defective die

Processed data is stored as two files so it loads with any pandas version:
    data/processed/wafers_meta.csv   one row per wafer (lot, failure type, yield, ...)
    data/processed/wafers_maps.npz   the wafer maps, resized to MAP_SIZE x MAP_SIZE
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLE_DIR = ROOT / "data" / "sample"

MAP_SIZE = 32

# Number of labelled "none" wafers in the full WM-811K file (printed by
# scripts/prepare_data.py). We keep only a sample of them, so this is used to
# re-weight the sample back to fab-wide estimates.
LABELLED_NONE_TOTAL = 147_431

# The 9 classes used in WM-811K
FAILURE_TYPES = [
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]


def wafer_yield(wafer_map: np.ndarray) -> float:
    """Yield = good dies / all dies on the wafer, in percent."""
    good = np.count_nonzero(wafer_map == 1)
    bad = np.count_nonzero(wafer_map == 2)
    total = good + bad
    return 100.0 * good / total if total else 0.0


def sample_weights(meta: pd.DataFrame, source: str) -> np.ndarray:
    """How many real wafers each row stands for.

    prepare_data.py keeps every defect wafer but only a sample of "none" wafers,
    so each kept "none" wafer represents about LABELLED_NONE_TOTAL / kept wafers.
    Synthetic data is not sampled, so every row counts once.
    """
    is_none = (meta["failure_type"] == "none").to_numpy()
    weights = np.ones(len(meta))
    kept_none = is_none.sum()
    if source == "WM-811K" and kept_none:
        weights[is_none] = LABELLED_NONE_TOTAL / kept_none
    return weights


def resize_map(wafer_map: np.ndarray, size: int = MAP_SIZE) -> np.ndarray:
    """Nearest-neighbour resize so every map has the same shape.

    Real wafer maps have different sizes. Nearest-neighbour keeps the values
    0/1/2 exact (no blending), which matters because they are categories.
    """
    h, w = wafer_map.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return wafer_map[np.ix_(rows, cols)].astype(np.uint8)


def save_dataset(meta: pd.DataFrame, maps: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out_dir / "wafers_meta.csv", index=False)
    np.savez_compressed(out_dir / "wafers_maps.npz", maps=maps)


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, str]:
    """Return (meta, maps, source).

    Uses the real processed WM-811K data when it exists,
    otherwise falls back to the synthetic sample data.
    """
    for folder, source in [(PROCESSED_DIR, "WM-811K"), (SAMPLE_DIR, "synthetic sample")]:
        meta_path = folder / "wafers_meta.csv"
        maps_path = folder / "wafers_maps.npz"
        if meta_path.exists() and maps_path.exists():
            meta = pd.read_csv(meta_path)
            maps = np.load(maps_path)["maps"]
            return meta, maps, source

    raise FileNotFoundError(
        "No data found. Run `python scripts/make_sample_data.py` "
        "or `python scripts/prepare_data.py`."
    )
