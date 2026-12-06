"""Generate a small synthetic wafer dataset.

Why: the real WM-811K file is large and needs a Kaggle account. This script
creates fake wafers with the same 9 defect patterns so the dashboard can be
built and tested right away. The dashboard always labels this data as synthetic.

Run:  python scripts/make_sample_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.wafer_data import MAP_SIZE, SAMPLE_DIR, save_dataset, wafer_yield  # noqa: E402

rng = np.random.default_rng(42)

# Share of each pattern (roughly skewed like real fabs: most wafers are fine)
PATTERN_SHARE = {
    "none": 0.70,
    "Edge-Ring": 0.08,
    "Edge-Loc": 0.06,
    "Center": 0.05,
    "Loc": 0.04,
    "Scratch": 0.03,
    "Random": 0.02,
    "Donut": 0.01,
    "Near-full": 0.01,
}

N_LOTS = 120
WAFERS_PER_LOT = 25

# Coordinates of every die, relative to the wafer centre (radius 1 = edge)
yy, xx = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE]
cx = cy = (MAP_SIZE - 1) / 2
rx = (xx - cx) / (MAP_SIZE / 2)
ry = (yy - cy) / (MAP_SIZE / 2)
radius = np.sqrt(rx**2 + ry**2)
angle = np.arctan2(ry, rx)
on_wafer = radius <= 1.0


def make_wafer(pattern: str, base_defect_rate: float) -> np.ndarray:
    """Return one wafer map (0 outside, 1 good, 2 defect)."""
    defect = rng.random((MAP_SIZE, MAP_SIZE)) < base_defect_rate  # background noise

    if pattern == "Center":
        defect |= (radius < rng.uniform(0.25, 0.4)) & (rng.random(radius.shape) < 0.8)
    elif pattern == "Donut":
        r0 = rng.uniform(0.35, 0.55)
        defect |= (np.abs(radius - r0) < 0.12) & (rng.random(radius.shape) < 0.8)
    elif pattern == "Edge-Ring":
        defect |= (radius > 0.85) & (rng.random(radius.shape) < 0.85)
    elif pattern == "Edge-Loc":
        a0 = rng.uniform(-np.pi, np.pi)
        near_angle = np.abs(np.angle(np.exp(1j * (angle - a0)))) < 0.6
        defect |= (radius > 0.7) & near_angle & (rng.random(radius.shape) < 0.8)
    elif pattern == "Loc":
        px, py = rng.uniform(-0.5, 0.5, size=2)
        blob = np.sqrt((rx - px) ** 2 + (ry - py) ** 2) < rng.uniform(0.15, 0.25)
        defect |= blob & (rng.random(radius.shape) < 0.85)
    elif pattern == "Scratch":
        a0 = rng.uniform(0, np.pi)
        offset = rng.uniform(-0.3, 0.3)
        dist_to_line = np.abs(np.sin(a0) * rx - np.cos(a0) * ry - offset)
        length_ok = np.abs(np.cos(a0) * rx + np.sin(a0) * ry) < rng.uniform(0.4, 0.8)
        defect |= (dist_to_line < 0.05) & length_ok
    elif pattern == "Random":
        defect |= rng.random(radius.shape) < rng.uniform(0.15, 0.3)
    elif pattern == "Near-full":
        defect |= rng.random(radius.shape) < rng.uniform(0.8, 0.95)

    wafer = np.where(defect, 2, 1)
    wafer[~on_wafer] = 0
    return wafer.astype(np.uint8)


def main() -> None:
    patterns = list(PATTERN_SHARE)
    probs = np.array(list(PATTERN_SHARE.values()))
    probs = probs / probs.sum()

    rows, maps = [], []
    for lot in range(1, N_LOTS + 1):
        # Some lots are a bit worse than others, so the trend chart has a shape
        lot_noise = rng.uniform(0.01, 0.05)
        for w in range(1, WAFERS_PER_LOT + 1):
            pattern = rng.choice(patterns, p=probs)
            wafer = make_wafer(pattern, lot_noise)
            maps.append(wafer)
            rows.append(
                {
                    "lot": f"LOT{lot:03d}",
                    "lot_seq": lot,
                    "wafer_index": w,
                    "failure_type": pattern,
                    "split": "train" if rng.random() < 0.8 else "test",
                    "yield_pct": round(wafer_yield(wafer), 2),
                    "die_count": int(np.count_nonzero(wafer)),
                }
            )

    meta = pd.DataFrame(rows)
    save_dataset(meta, np.stack(maps), SAMPLE_DIR)
    print(f"Saved {len(meta):,} synthetic wafers to {SAMPLE_DIR}")
    print(meta["failure_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
