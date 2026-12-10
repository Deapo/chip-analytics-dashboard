"""Train the classifier, print the results, and save it for the dashboard.

Saves data/processed/features.npz and models/classifier.joblib. The dashboard
loads these instead of computing features and training on every cold start.
Run this again (and commit both files) whenever the data or src/model.py changes.

Run:  python scripts/train_model.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model import (FEATURES_PATH, MODEL_PATH, extract_features, save_artifacts,  # noqa: E402
                       train_and_evaluate)
from src.wafer_data import load_dataset  # noqa: E402


def main() -> None:
    meta, maps, source = load_dataset()
    print(f"Data: {source}, {len(meta):,} wafers")

    start = time.time()
    features = extract_features(maps)
    print(f"Features: {features.shape[1]} per wafer, computed in {time.time() - start:.1f}s")

    start = time.time()
    result = train_and_evaluate(meta, maps, features=features)
    print(f"Trained on {result['n_train']:,}, tested on {result['n_test']:,} "
          f"in {time.time() - start:.1f}s")
    print(f"Accuracy: {result['accuracy']:.3f}   Macro F1: {result['macro_f1']:.3f}")
    print("\nF1 per class:")
    for label, f1 in zip(result["labels"], result["per_class_f1"]):
        print(f"  {label:<10} {f1:.3f}")

    save_artifacts(features, result)
    print(f"\nSaved {FEATURES_PATH.name} and {MODEL_PATH.name} for the dashboard.")


if __name__ == "__main__":
    main()
