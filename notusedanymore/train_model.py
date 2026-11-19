
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "training_model.csv"
MODEL_PATH = PROJECT_DIR / "data" / "processed" / "final_model.json"


def train_model():
    """Train and save the final Premier League prediction model."""

    data = pd.read_csv(DATA_PATH)

    # Separate features, targets, and sample weights.
    X = data.drop(columns=["Target", "SampleWeight"])
    y = data["Target"]
    sample_weights = data["SampleWeight"]

    # Create the XGBoost model using the selected settings.
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss"
    )

    # Train the model using the sample weights.
    model.fit(
        X,
        y,
        sample_weight=sample_weights
    )

    # Save the trained model.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)

    print("Model training completed!")
    print(f"Training matches: {len(data)}")
    print(f"Model features: {X.shape[1]}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
