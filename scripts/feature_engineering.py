from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
CLEANED_TRAIN_PATH = OUTPUT_DIR / "train_cleaned.csv"
CLEANED_TEST_PATH = OUTPUT_DIR / "test_cleaned.csv"


def extract_title(name: str) -> str:
    if pd.isna(name) or "," not in str(name) or "." not in str(name):
        return "Unknown"
    return str(name).split(",")[1].split(".")[0].strip()


def extract_deck(cabin: object) -> str:
    if pd.isna(cabin):
        return "Unknown"
    return str(cabin)[0]


def age_group(age: float) -> str:
    if age < 13:
        return "Child"
    if age < 20:
        return "Teen"
    if age < 60:
        return "Adult"
    return "Senior"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    featured = df.copy()
    featured["FamilySize"] = featured["SibSp"] + featured["Parch"] + 1
    featured["IsAlone"] = (featured["FamilySize"] == 1).astype(int)
    featured["Title"] = featured["Name"].apply(extract_title)
    featured["Deck"] = featured["Cabin"].apply(extract_deck) if "Cabin" in featured.columns else "Unknown"
    featured["AgeGroup"] = featured["Age"].apply(age_group)
    featured["FarePerPerson"] = featured["Fare"] / featured["FamilySize"].replace(0, 1)
    featured["LogFare"] = np.log1p(featured["Fare"])
    featured["LogAge"] = np.log1p(featured["Age"])
    featured["Pclass_Fare"] = featured["Pclass"] * featured["Fare"]

    categorical_columns = ["Sex", "Embarked", "Title", "Deck", "AgeGroup"]
    existing_categories = [column for column in categorical_columns if column in featured.columns]
    featured = pd.get_dummies(featured, columns=existing_categories, drop_first=False)
    return featured


def main() -> None:
    train_df = pd.read_csv(CLEANED_TRAIN_PATH)
    train_featured = engineer_features(train_df)
    train_featured.to_csv(OUTPUT_DIR / "train_featured.csv", index=False)

    if CLEANED_TEST_PATH.exists():
        test_df = pd.read_csv(CLEANED_TEST_PATH)
        test_featured = engineer_features(test_df)
        test_featured.to_csv(OUTPUT_DIR / "test_featured.csv", index=False)

    print("Feature-engineered Titanic datasets saved to outputs/.")


if __name__ == "__main__":
    main()
