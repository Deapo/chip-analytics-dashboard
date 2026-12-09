"""Logic behind the Wafer Diagnosis page (no Streamlit code here).

The problem it solves: when a wafer fails test, an engineer has to look at its map,
decide what kind of failure it is, and dig through history to see whether it has
happened before. This module automates the first pass:

  1. predict the defect pattern (with the classifier from src/model.py)
  2. suggest where to look first for that pattern
  3. find the most similar wafers in history, and the lots they came from
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.wafer_data import MAP_SIZE, resize_map

# Where to look first, per pattern. A starting point for an engineer, not a diagnosis.
# Adapted from "Wafer Defect Map Analysis", Averroes.ai (2026).
GUIDANCE = {
    "none": ("No spatial pattern",
             "Failing dies look isolated. Treat as normal variation unless yield is unusually low."),
    "Center": ("Dense cluster at the centre",
               "Often linked to dispense, spin dynamics or chamber centre effects. "
               "Check first: coat and develop modules."),
    "Donut": ("Ring between centre and edge",
              "Often linked to photoresist redeposition or spin dynamics. "
              "Check first: coat module and resist batch."),
    "Edge-Ring": ("Band around the whole edge",
                  "Often linked to deposition and etch edge effects. "
                  "Check first: chamber edge hardware."),
    "Edge-Loc": ("Cluster on one part of the edge",
                 "Often linked to handling contact or a local edge fault. "
                 "Check first: handler and gripper logs."),
    "Loc": ("Local cluster inside the wafer",
            "A fault limited to one area, such as local contamination. "
            "Check first: inspection images of that area."),
    "Scratch": ("Thin line or arc across dies",
                "Often linked to handling or chemical mechanical polishing (CMP). "
                "Check first: handler paths and the CMP tool."),
    "Random": ("Scattered failures, no structure",
               "Often linked to particles and the ambient baseline. "
               "Check first: contamination rates."),
    "Near-full": ("Most of the wafer failing",
                  "A gross fault or a wrong recipe. Check first: the process history of the whole lot."),
}

LOW_CONFIDENCE = 0.5  # below this, the page asks for a manual review


def parse_wafer_csv(file) -> np.ndarray:
    """Read an uploaded wafer map: a grid of 0 (no die), 1 (good) and 2 (defective).

    Raises ValueError with a readable message when the file is not a valid map.
    """
    try:
        grid = pd.read_csv(file, header=None).to_numpy()
    except Exception as exc:  # empty file, not a CSV, ...
        raise ValueError("Could not read the file as CSV.") from exc
    if grid.ndim != 2 or min(grid.shape) < 5:
        raise ValueError("The map must be a grid of at least 5 x 5 cells.")
    if not np.isin(grid, [0, 1, 2]).all():
        raise ValueError("Every cell must be 0 (no die), 1 (good die) or 2 (defective die).")
    if np.count_nonzero(grid) == 0:
        raise ValueError("The map has no dies (only zeros).")
    return grid.astype(np.uint8)


def to_model_input(grid: np.ndarray) -> np.ndarray:
    """Resize any map to the size the model was trained on."""
    return grid if grid.shape == (MAP_SIZE, MAP_SIZE) else resize_map(grid)


def build_index(features: np.ndarray) -> NearestNeighbors:
    """An index over the 78 features of every wafer, for fast 'most similar' lookups."""
    return NearestNeighbors(n_neighbors=11).fit(features)


def find_similar(index: NearestNeighbors, query_features: np.ndarray, k: int = 6,
                 exclude: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices, distances) of the k most similar wafers.

    `exclude` drops the query wafer itself when it comes from the dataset.
    """
    dist, idx = index.kneighbors(query_features, n_neighbors=k + 1)
    dist, idx = dist[0], idx[0]
    keep = idx != exclude
    return idx[keep][:k], dist[keep][:k]
