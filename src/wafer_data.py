from pathlib import Path

import numpy as np
import pandas as pd

# Wafer maps: 0 = no die, 1 = good die, 2 = defective die

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLE_DIR = ROOT / "data" / "sample"

MAP_SIZE = 32

# Labelled "none" wafers in the full WM-811K file, used to re-weight the sample
LABELLED_NONE_TOTAL = 147_431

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
    good = np.count_nonzero(wafer_map == 1)
    bad = np.count_nonzero(wafer_map == 2)
    total = good + bad
    return 100.0 * good / total if total else 0.0


def sample_weights(meta: pd.DataFrame, source: str) -> np.ndarray:
    is_none = (meta["failure_type"] == "none").to_numpy()
    weights = np.ones(len(meta))
    kept_none = is_none.sum()
    if source == "WM-811K" and kept_none:
        weights[is_none] = LABELLED_NONE_TOTAL / kept_none
    return weights


def resize_map(wafer_map: np.ndarray, size: int = MAP_SIZE) -> np.ndarray:
    # nearest neighbour keeps the 0/1/2 values exact
    h, w = wafer_map.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return wafer_map[np.ix_(rows, cols)].astype(np.uint8)


def save_dataset(meta: pd.DataFrame, maps: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out_dir / "wafers_meta.csv", index=False)
    np.savez_compressed(out_dir / "wafers_maps.npz", maps=maps)


def load_dataset() -> tuple[pd.DataFrame, np.ndarray, str]:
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
