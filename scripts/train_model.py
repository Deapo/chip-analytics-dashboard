import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model import train_and_evaluate  # noqa: E402
from src.wafer_data import load_dataset  # noqa: E402


def main() -> None:
    meta, maps, source = load_dataset()
    print(f"Data: {source}, {len(meta):,} wafers")

    start = time.time()
    result = train_and_evaluate(meta, maps)
    print(f"Trained on {result['n_train']:,}, tested on {result['n_test']:,} "
          f"in {time.time() - start:.1f}s")
    print(f"Accuracy: {result['accuracy']:.3f}   Macro F1: {result['macro_f1']:.3f}")
    print("\nF1 per class:")
    for label, f1 in zip(result["labels"], result["per_class_f1"]):
        print(f"  {label:<10} {f1:.3f}")


if __name__ == "__main__":
    main()
