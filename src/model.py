"""A simple, explainable defect-pattern classifier.

Instead of feeding raw pixels to a deep network, we turn each wafer map into
a short list of numbers (features).

WHERE the defects are (78 numbers):
  - defect density in 8x8 blocks          (64 numbers: a coarse picture)
  - defect density in 5 rings, centre->edge  (5 numbers: Center vs Donut vs Edge-Ring)
  - defect density in 8 angular sectors     (8 numbers: Edge-Loc, Scratch direction)
  - overall defect ratio                    (1 number: Random, Near-full)

WHAT SHAPE the defects form (5 numbers), added because the 78 numbers above
cannot tell a thin scratch from a few scattered defects:
  - size of the largest connected cluster of defects
  - how elongated that cluster is (0 = round blob, 1 = straight line)
  - number of separate clusters
  - share of defects lying on one straight line (two versions)

A Random Forest then learns which combinations mean which pattern.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Saved once by scripts/train_model.py, then just loaded by the app (much faster
# than computing features and training on every cold start of the web app).
ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.npz"
MODEL_PATH = ROOT / "models" / "classifier.joblib"

N_RINGS = 5
N_SECTORS = 8
BLOCK = 4  # 32x32 map -> 8x8 blocks


def _geometry(size: int):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    rx, ry = (xx - c) / (size / 2), (yy - c) / (size / 2)
    return np.sqrt(rx**2 + ry**2), np.arctan2(ry, rx)


LINE_ANGLES = np.deg2rad(np.arange(0, 180, 10))  # directions tested for straight lines
NEIGHBOURS = np.ones((3, 3))                       # diagonal neighbours count as touching


def shape_features(wafer: np.ndarray) -> list[float]:
    """5 numbers describing the shape the defects form on one wafer."""
    defect = wafer == 2
    n_defects = defect.sum()
    n_dies = max(np.count_nonzero(wafer), 1)
    if n_defects == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # 1) Group touching defective dies into clusters, look at the biggest one
    labels, n_clusters = ndimage.label(defect, structure=NEIGHBOURS)
    sizes = np.bincount(labels.ravel())[1:]
    ys, xs = np.nonzero(labels == np.argmax(sizes) + 1)
    if len(ys) >= 3:
        # Spread of the cluster along its two main directions: a line has one big, one tiny
        small, big = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
        elongation = 1 - np.sqrt(max(small, 1e-9) / max(big, 1e-9))
    else:
        elongation = 0.0

    # 2) Line score: try 18 directions, count defects that fall on the same 1-die-wide line
    ys, xs = np.nonzero(defect)
    on_best_line = 0
    for angle in LINE_ANGLES:
        position = xs * np.cos(angle) + ys * np.sin(angle)
        on_best_line = max(on_best_line, np.bincount(np.round(position - position.min()).astype(int)).max())

    return [sizes.max() / n_dies, elongation, n_clusters / n_dies,
            on_best_line / n_defects, on_best_line / n_dies]


def extract_features(maps: np.ndarray) -> np.ndarray:
    n, size, _ = maps.shape
    radius, angle = _geometry(size)
    on_wafer = maps > 0
    defect = (maps == 2).astype(np.float32)

    def density(mask: np.ndarray) -> np.ndarray:
        """Share of defective dies inside `mask`, for every wafer."""
        dies = (on_wafer & mask).sum(axis=(1, 2))
        bad = (defect * mask).sum(axis=(1, 2))
        return np.divide(bad, dies, out=np.zeros(n, dtype=np.float32), where=dies > 0)

    # 1) 8x8 block densities
    b = size // BLOCK
    blocks = defect.reshape(n, b, BLOCK, b, BLOCK).mean(axis=(2, 4)).reshape(n, -1)

    # 2) ring densities
    edges = np.linspace(0, 1.0001, N_RINGS + 1)
    rings = [density((radius >= lo) & (radius < hi)) for lo, hi in zip(edges[:-1], edges[1:])]

    # 3) sector densities, sorted so the feature does not depend on rotation
    sec_edges = np.linspace(-np.pi, np.pi + 1e-6, N_SECTORS + 1)
    sectors = np.stack(
        [density((angle >= lo) & (angle < hi)) for lo, hi in zip(sec_edges[:-1], sec_edges[1:])],
        axis=1,
    )
    sectors = np.sort(sectors, axis=1)

    # 4) overall defect ratio
    overall = density(np.ones((size, size), dtype=bool))

    # 5) shape of the defects
    shapes = np.array([shape_features(m) for m in maps])

    return np.column_stack([blocks, np.stack(rings, axis=1), sectors, overall, shapes])


def train_and_evaluate(meta: pd.DataFrame, maps: np.ndarray, seed: int = 42,
                       features: np.ndarray | None = None) -> dict:
    """Train on the 'train' split, evaluate on the 'test' split."""
    X = extract_features(maps) if features is None else features
    y = meta["failure_type"].to_numpy()
    train = (meta["split"] == "train").to_numpy()

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",  # rare patterns (Donut, Near-full) still count
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X[train], y[train])

    y_true, y_pred = y[~train], model.predict(X[~train])
    labels = [c for c in model.classes_]

    return {
        "model": model,
        "labels": labels,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=labels),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
        "test_index": np.flatnonzero(~train),
        "n_train": int(train.sum()),
        "n_test": int((~train).sum()),
    }


# ---------- Saved artifacts ----------

def save_artifacts(features: np.ndarray, result: dict) -> None:
    """Store the features of every wafer and the trained model with its test results."""
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_PATH, features=features.astype(np.float32))
    joblib.dump(result, MODEL_PATH, compress=3)


def load_features(n_wafers: int) -> np.ndarray | None:
    """Saved features, or None if missing or made from a different dataset."""
    if not FEATURES_PATH.exists():
        return None
    features = np.load(FEATURES_PATH)["features"]
    return features if len(features) == n_wafers else None


def load_model(n_wafers: int) -> dict | None:
    """Saved model and results, or None if missing, outdated, or not loadable."""
    if not MODEL_PATH.exists():
        return None
    try:
        result = joblib.load(MODEL_PATH)
    except Exception:  # e.g. saved with an incompatible library version
        return None
    return result if result["n_train"] + result["n_test"] == n_wafers else None
