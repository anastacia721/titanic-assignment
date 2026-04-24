from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
TRAIN_FEATURED_PATH = OUTPUT_DIR / "train_featured.csv"


def main() -> None:
    df = pd.read_csv(TRAIN_FEATURED_PATH)

    if "Survived" not in df.columns:
        raise ValueError("Expected 'Survived' column in train_featured.csv")

    drop_columns = [column for column in ["Name", "Ticket", "Cabin"] if column in df.columns]
    model_df = df.drop(columns=drop_columns)
    numeric_df = model_df.select_dtypes(include=["number", "bool"]).copy()

    correlation_matrix = numeric_df.corr(numeric_only=True)["Survived"].sort_values(ascending=False)
    correlation_matrix.to_csv(OUTPUT_DIR / "feature_correlations.csv", header=["correlation_with_survived"])

    X = numeric_df.drop(columns=["Survived"])
    y = numeric_df["Survived"]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    selected_features = importance_df.head(10)["feature"]
    selected_features.to_csv(OUTPUT_DIR / "selected_features.csv", index=False, header=["feature"])

    print("Feature selection outputs saved to outputs/.")


if __name__ == "__main__":
    main()
