import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

N_RINGS = 5
N_SECTORS = 8
BLOCK = 4  # 32x32 map -> 8x8 blocks


def _geometry(size: int):
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    rx, ry = (xx - c) / (size / 2), (yy - c) / (size / 2)
    return np.sqrt(rx**2 + ry**2), np.arctan2(ry, rx)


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

    return np.column_stack([blocks, np.stack(rings, axis=1), sectors, overall])


def train_and_evaluate(meta: pd.DataFrame, maps: np.ndarray, seed: int = 42) -> dict:
    """Train on the 'train' split, evaluate on the 'test' split."""
    X = extract_features(maps)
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
