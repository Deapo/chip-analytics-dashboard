import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.wafer_data import PROCESSED_DIR, resize_map, save_dataset, wafer_yield  # noqa: E402


class OldPandasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes", 1)
        if name == "FrozenNDArray":
            return np.ndarray
        if module == "pandas.core.indexes.numeric" and name in ("Int64Index", "Float64Index"):
            return pd.Index
        return super().find_class(module, name)


def load_raw(path: Path) -> pd.DataFrame:
    try:
        return pd.read_pickle(path)
    except Exception as first_error:  # old-format pickle: try the compatibility loader
        print(f"pd.read_pickle failed ({first_error!r}), trying compatibility loader...")
        with open(path, "rb") as f:
            return OldPandasUnpickler(f, encoding="latin1").load()


def first_label(value):
    arr = np.asarray(value)
    return str(arr.ravel()[0]) if arr.size > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/LSWMD.pkl")
    parser.add_argument("--max-none", type=int, default=15000,
                        help="max number of 'none' wafers to keep")
    args = parser.parse_args()

    df = load_raw(Path(args.input))
    print(f"Loaded {len(df):,} wafers. Columns: {list(df.columns)}")

    df["failure_type"] = df["failureType"].apply(first_label)
    df["split"] = df["trainnTestLabel"].apply(first_label)  # sic: typo is in the dataset
    df = df[df["failure_type"].notna()].copy()
    print(f"Labelled wafers: {len(df):,}")

    # Cap the 'none' class, keep every defect wafer
    none_part = df[df["failure_type"] == "none"]
    none_part = none_part.sample(min(args.max_none, len(none_part)), random_state=42)
    df = pd.concat([none_part, df[df["failure_type"] != "none"]])

    # Order lots like 'lot1', 'lot2', ... by their number
    df["lot_seq"] = df["lotName"].str.extract(r"(\d+)").astype(int)
    df = df.sort_values(["lot_seq", "waferIndex"]).reset_index(drop=True)

    maps, rows = [], []
    for r in df.itertuples():
        wafer = np.asarray(r.waferMap)
        maps.append(resize_map(wafer))
        rows.append(
            {
                "lot": r.lotName,
                "lot_seq": r.lot_seq,
                "wafer_index": int(r.waferIndex),
                "failure_type": r.failure_type,
                "split": "train" if r.split == "Training" else "test",
                "yield_pct": round(wafer_yield(wafer), 2),
                "die_count": int(np.count_nonzero(wafer)),
            }
        )

    meta = pd.DataFrame(rows)
    save_dataset(meta, np.stack(maps), PROCESSED_DIR)
    print(f"Saved {len(meta):,} wafers to {PROCESSED_DIR}")
    print(meta["failure_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
