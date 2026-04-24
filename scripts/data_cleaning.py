from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")
    return pd.read_csv(path)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    if "Sex" in cleaned.columns:
        cleaned["Sex"] = cleaned["Sex"].astype(str).str.strip().str.lower()

    if "Embarked" in cleaned.columns:
        cleaned["Embarked"] = cleaned["Embarked"].fillna(cleaned["Embarked"].mode().iloc[0])

    if "Age" in cleaned.columns:
        cleaned["AgeMissing"] = cleaned["Age"].isna().astype(int)
        cleaned["Age"] = cleaned["Age"].fillna(cleaned["Age"].median())

    if "Fare" in cleaned.columns:
        cleaned["FareMissing"] = cleaned["Fare"].isna().astype(int)
        cleaned["Fare"] = cleaned["Fare"].fillna(cleaned["Fare"].median())
        upper_cap = cleaned["Fare"].quantile(0.99)
        cleaned["Fare"] = cleaned["Fare"].clip(upper=upper_cap)

    if "Cabin" in cleaned.columns:
        cleaned["CabinMissing"] = cleaned["Cabin"].isna().astype(int)

    cleaned = cleaned.drop_duplicates()
    return cleaned


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = clean_dataframe(load_csv(TRAIN_PATH))
    train_df.to_csv(OUTPUT_DIR / "train_cleaned.csv", index=False)

    if TEST_PATH.exists():
        test_df = clean_dataframe(load_csv(TEST_PATH))
        test_df.to_csv(OUTPUT_DIR / "test_cleaned.csv", index=False)

    print("Cleaned Titanic datasets saved to outputs/.")


if __name__ == "__main__":
    main()
