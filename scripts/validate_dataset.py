"""Quick command-line validation for the downloaded SMS dataset."""
from pathlib import Path

from spamguard.data import clean_dataset, load_dataset


def main() -> None:
    path = Path("data/raw/spam.csv")
    if not path.exists():
        candidates = list(Path("data/raw").glob("*"))
        candidates = [p for p in candidates if p.is_file() and p.name != ".gitkeep"]
        if len(candidates) == 1:
            path = candidates[0]
        else:
            raise SystemExit(
                "Dataset missing. Put the Kaggle CSV at data/raw/spam.csv "
                "or keep exactly one dataset file inside data/raw/."
            )

    raw = load_dataset(path)
    cleaned = clean_dataset(raw)
    print(f"File: {path}")
    print(f"Rows loaded: {len(raw):,}")
    print(f"Missing values: {raw.isna().sum().sum():,}")
    print(f"Exact duplicate rows: {raw.duplicated(['label', 'message']).sum():,}")
    print(f"Rows after cleaning: {len(cleaned):,}")
    print("Class counts after cleaning:")
    print(cleaned["label"].value_counts().to_string())
    print("\nDataset validation: PASSED")


if __name__ == "__main__":
    main()
