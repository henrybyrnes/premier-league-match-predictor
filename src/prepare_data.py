
from pathlib import Path
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

INPUT_PATH = DATA_DIR / "matches_with_features.csv"
OUTPUT_PATH = DATA_DIR / "training_model.csv"
ENCODER_PATH = DATA_DIR / "team_encoder.joblib"

CURRENT_SEASON_WEIGHT = 1.0
COMPLETED_SEASONS = 7


FEATURE_COLUMNS = [
    # Previous five-match averages
    "HomeAvgGoalsScored",
    "HomeAvgGoalsConceded",
    "HomeAvgShots",
    "HomeAvgShotsOnTarget",
    "HomeAvgPoints",
    "AwayAvgGoalsScored",
    "AwayAvgGoalsConceded",
    "AwayAvgShots",
    "AwayAvgShotsOnTarget",
    "AwayAvgPoints",

    # Ten-match averages
    "HomeAvg10GoalsScored",
    "HomeAvg10GoalsConceded",
    "HomeAvg10Shots",
    "HomeAvg10ShotsOnTarget",
    "HomeAvg10Points",
    "AwayAvg10GoalsScored",
    "AwayAvg10GoalsConceded",
    "AwayAvg10Shots",
    "AwayAvg10ShotsOnTarget",
    "AwayAvg10Points",

    # Comparative features
    "PointsDiff",
    "ShotsOnTargetDiff",

    # Season-to-date averages
    "HomeSeasonAvgPoints",
    "HomeSeasonAvgGoalsScored",
    "HomeSeasonAvgGoalsConceded",
    "AwaySeasonAvgPoints",
    "AwaySeasonAvgGoalsScored",
    "AwaySeasonAvgGoalsConceded",

    # Season matches played
    "HomeSeasonMatchesPlayed",
    "AwaySeasonMatchesPlayed",

    # Venue-specific averages
    "HomeVenueAvgPoints",
    "HomeVenueAvgGoalsScored",
    "HomeVenueAvgGoalsConceded",
    "AwayVenueAvgPoints",
    "AwayVenueAvgGoalsScored",
    "AwayVenueAvgGoalsConceded"
]


def prepare_data():
    """Prepare the production training dataset."""

    data = pd.read_csv(INPUT_PATH)
    data["Date"] = pd.to_datetime(data["Date"])

    # Identify each Premier League season.
    data["Season"] = data["Date"].dt.year - (data["Date"].dt.month < 8)

    # Identify the current season.
    current_season = data["Season"].max()

    # Select the seven most recent completed seasons.
    completed_seasons = sorted(
        data.loc[data["Season"] < current_season, "Season"].unique()
    )

    selected_seasons = completed_seasons[-COMPLETED_SEASONS:]

    # Include the current season.
    selected_seasons = list(selected_seasons) + [current_season]

    data = data[data["Season"].isin(selected_seasons)].copy()
    data = data.sort_values("Date").reset_index(drop=True)

    print(f"Training seasons: {selected_seasons}")
    print(f"Current season: {current_season}")

    # Create comparative features.
    data["PointsDiff"] = (
        data["HomeAvgPoints"] - data["AwayAvgPoints"]
    )

    data["ShotsOnTargetDiff"] = (
        data["HomeAvgShotsOnTarget"]
        - data["AwayAvgShotsOnTarget"]
    )

    # Separate numerical and team features.
    X_numeric = data[FEATURE_COLUMNS].fillna(0)

    X_teams = data[["HomeTeam", "AwayTeam"]]

    # Fit the encoder using the selected training data.
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    X_encoded = encoder.fit_transform(X_teams)

    joblib.dump(encoder, ENCODER_PATH)

    # Get encoded feature names.
    encoded_columns = encoder.get_feature_names_out(
        ["HomeTeam", "AwayTeam"]
    )

    # Combine numerical and encoded features.
    X = pd.concat([
        X_numeric.reset_index(drop=True),
        pd.DataFrame(X_encoded, columns=encoded_columns)
    ], axis=1)

    # Create target labels.
    y = data["FTR"].map({
        "H": 0,
        "D": 1,
        "A": 2
    })

    if y.isna().any():
        raise ValueError("Unexpected match result found in FTR.")

    # Assign sample weights.
    sample_weights = pd.Series(
        1.0,
        index=data.index
    )

    sample_weights.loc[
        data["Season"] == current_season
    ] = CURRENT_SEASON_WEIGHT

    # Save the prepared training dataset.
    training_data = X.copy()
    training_data["Target"] = y.reset_index(drop=True)
    training_data["SampleWeight"] = (
        sample_weights.reset_index(drop=True)
    )

    training_data.to_csv(OUTPUT_PATH, index=False)

    print("\nData preparation completed!")
    print(f"Training matches: {len(data)}")
    print(f"Model features: {X.shape[1]}")
    print(f"Current-season matches: "
          f"{(data['Season'] == current_season).sum()}")
    print(f"Current-season weight: {CURRENT_SEASON_WEIGHT}")

    print("\nTraining matches by season:")
    print(data.groupby("Season").size().to_string())

    print(f"\nSaved training data to: {OUTPUT_PATH}")
    print(f"Saved team encoder to: {ENCODER_PATH}")


if __name__ == "__main__":
    prepare_data()
