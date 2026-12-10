from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

# Written by scripts/train_model.py, loaded by the app
ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.npz"
MODEL_PATH = ROOT / "models" / "classifier.joblib"

N_RINGS = 5
N_SECTORS = 8
BLOCK = 4


def _geometry(size: int):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    rx, ry = (xx - c) / (size / 2), (yy - c) / (size / 2)
    return np.sqrt(rx**2 + ry**2), np.arctan2(ry, rx)


LINE_ANGLES = np.deg2rad(np.arange(0, 180, 10))
NEIGHBOURS = np.ones((3, 3))  # diagonal neighbours touch


def shape_features(wafer: np.ndarray) -> list[float]:
    defect = wafer == 2
    n_defects = defect.sum()
    n_dies = max(np.count_nonzero(wafer), 1)
    if n_defects == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # largest cluster of touching defects
    labels, n_clusters = ndimage.label(defect, structure=NEIGHBOURS)
    sizes = np.bincount(labels.ravel())[1:]
    ys, xs = np.nonzero(labels == np.argmax(sizes) + 1)
    if len(ys) >= 3:
        # a line spreads along one axis only
        small, big = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
        elongation = 1 - np.sqrt(max(small, 1e-9) / max(big, 1e-9))
    else:
        elongation = 0.0

    # most defects on one straight line, over 18 directions
    ys, xs = np.nonzero(defect)
    on_best_line = 0
    for angle in LINE_ANGLES:
        position = xs * np.cos(angle) + ys * np.sin(angle)
        on_best_line = max(on_best_line, np.bincount(np.round(position - position.min()).astype(int)).max())

    return [sizes.max() / n_dies, elongation, n_clusters / n_dies,
            on_best_line / n_defects, on_best_line / n_dies]


# 83 features: 64 blocks, 5 rings, 8 sectors, overall ratio, 5 shape
def extract_features(maps: np.ndarray) -> np.ndarray:
    n, size, _ = maps.shape
    radius, angle = _geometry(size)
    on_wafer = maps > 0
    defect = (maps == 2).astype(np.float32)

    def density(mask: np.ndarray) -> np.ndarray:
        dies = (on_wafer & mask).sum(axis=(1, 2))
        bad = (defect * mask).sum(axis=(1, 2))
        return np.divide(bad, dies, out=np.zeros(n, dtype=np.float32), where=dies > 0)

    b = size // BLOCK
    blocks = defect.reshape(n, b, BLOCK, b, BLOCK).mean(axis=(2, 4)).reshape(n, -1)

    edges = np.linspace(0, 1.0001, N_RINGS + 1)
    rings = [density((radius >= lo) & (radius < hi)) for lo, hi in zip(edges[:-1], edges[1:])]

    # sorted, so rotation does not matter
    sec_edges = np.linspace(-np.pi, np.pi + 1e-6, N_SECTORS + 1)
    sectors = np.stack(
        [density((angle >= lo) & (angle < hi)) for lo, hi in zip(sec_edges[:-1], sec_edges[1:])],
        axis=1,
    )
    sectors = np.sort(sectors, axis=1)

    overall = density(np.ones((size, size), dtype=bool))

    shapes = np.array([shape_features(m) for m in maps])

    return np.column_stack([blocks, np.stack(rings, axis=1), sectors, overall, shapes])


def train_and_evaluate(meta: pd.DataFrame, maps: np.ndarray, seed: int = 42,
                       features: np.ndarray | None = None) -> dict:
    X = extract_features(maps) if features is None else features
    y = meta["failure_type"].to_numpy()
    train = (meta["split"] == "train").to_numpy()

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",  # rare patterns still count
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


def save_artifacts(features: np.ndarray, result: dict) -> None:
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_PATH, features=features.astype(np.float32))
    joblib.dump(result, MODEL_PATH, compress=3)


def load_features(n_wafers: int) -> np.ndarray | None:
    if not FEATURES_PATH.exists():
        return None
    features = np.load(FEATURES_PATH)["features"]
    return features if len(features) == n_wafers else None


def load_model(n_wafers: int) -> dict | None:
    if not MODEL_PATH.exists():
        return None
    try:
        result = joblib.load(MODEL_PATH)
    except Exception:
        return None
    return result if result["n_train"] + result["n_test"] == n_wafers else None
