
from pathlib import Path
import re
import subprocess
import sys

import joblib
import pandas as pd
from xgboost import XGBClassifier

from prepare_data import FEATURE_COLUMNS


# Define project directories and data file locations.
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
RAW_CURRENT_DIR = PROJECT_DIR / "data" / "raw" / "current"
OUTPUT_DIR = PROJECT_DIR / "data" / "output"

RESULTS_PATH = DATA_DIR / "all_matches.csv"
TRAINING_PATH = DATA_DIR / "training_model.csv"
ENCODER_PATH = DATA_DIR / "team_encoder.joblib"

SCHEDULE_PATH = RAW_CURRENT_DIR / "currentschedule.csv"
OUTPUT_PATH = OUTPUT_DIR / "predictions.csv"


# Feature configuration
STATS = [
    "GoalsScored",
    "GoalsConceded",
    "Shots",
    "ShotsOnTarget",
    "Points"
]

SEASON_VENUE_STATS = [
    "Points",
    "GoalsScored",
    "GoalsConceded"
]

SHORT_ROLLING_WINDOW = 5
LONG_ROLLING_WINDOW = 10


# League configuration
SEASON_START_MONTH = 8

POINTS_FOR_WIN = 3
POINTS_FOR_DRAW = 1
POINTS_FOR_LOSS = 0

# Convert match results into points from each team's perspective.
HOME_POINTS = {
    "H": POINTS_FOR_WIN,
    "D": POINTS_FOR_DRAW,
    "A": POINTS_FOR_LOSS
}

AWAY_POINTS = {
    "A": POINTS_FOR_WIN,
    "D": POINTS_FOR_DRAW,
    "H": POINTS_FOR_LOSS
}

# Model class indices correspond to home win, draw, and away win.
RESULT_LABELS = ["H", "D", "A"]


# Model configuration
MODEL_PARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "max_depth": 2,
    "random_state": 42,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss"
}


# Map alternative team names to the official names used in historical results.
TEAM_ALIASES = {
    "AFC Bournemouth": "Bournemouth",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Cardiff City": "Cardiff",
    "Coventry City": "Coventry",
    "Derby County": "Derby",
    "Huddersfield Town": "Huddersfield",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Leicester City": "Leicester",
    "Luton Town": "Luton",
    "Man Utd": "Man United",
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle Utd": "Newcastle",
    "Newcastle United": "Newcastle",
    "Norwich City": "Norwich",
    "Nottingham Forest": "Nott'm Forest",
    "Nottm Forest": "Nott'm Forest",
    "Queens Park Rangers": "QPR",
    "Sheffield United": "Sheff Utd",
    "Sheffield Utd": "Sheff Utd",
    "Sheffield Wednesday": "Sheff Wed",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Tottenham Hotspur": "Tottenham",
    "West Bromwich": "West Brom",
    "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
    "Wigan Athletic": "Wigan",
    "Wolverhampton Wanderers": "Wolves"
}


def run_script(script_name):
    """Run another project script."""

    script_path = PROJECT_DIR / "src" / script_name

    # Use the current Python environment and stop if the script fails.
    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR,
        check=True
    )


def refresh_data():
    """Rebuild match data, features, and the training dataset."""

    # Run data preparation scripts in dependency order.
    print("\nRefreshing match data...")
    run_script("combine_data.py")

    print("\nBuilding match features...")
    run_script("build_features.py")

    print("\nPreparing training data...")
    run_script("prepare_data.py")


def normalize_name(name):
    """Standardize a team name by removing punctuation and capitalization."""

    # Remove non-alphanumeric characters to make name comparisons consistent.
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def normalize_team_name(team, known_teams):
    """Match a schedule team name to its historical results name."""

    team = str(team).strip()

    # Check whether the name already matches the historical data.
    if team in known_teams:
        return team

    # Check for a known alternative name.
    alias = TEAM_ALIASES.get(team)

    if alias in known_teams:
        return alias

    # Fall back to matching names without punctuation or capitalization.
    normalized_team = normalize_name(team)

    for known_team in known_teams:
        if normalize_name(known_team) == normalized_team:
            return known_team

    return None


def get_season(date):
    """Determine the Premier League season using its August start."""

    # Matches before August belong to the season that started the previous year.
    return date.year - (date.month < SEASON_START_MONTH)


def load_team_history():
    """Create a chronological match history for every team."""

    data = pd.read_csv(RESULTS_PATH)
    data["Date"] = pd.to_datetime(data["Date"])

    # Convert each match into separate home and away team records.
    home = pd.DataFrame({
        "Date": data["Date"],
        "Team": data["HomeTeam"],
        "Venue": "Home",
        "GoalsScored": data["FTHG"],
        "GoalsConceded": data["FTAG"],
        "Shots": data["HS"],
        "ShotsOnTarget": data["HST"],
        "Points": data["FTR"].map(HOME_POINTS)
    })

    away = pd.DataFrame({
        "Date": data["Date"],
        "Team": data["AwayTeam"],
        "Venue": "Away",
        "GoalsScored": data["FTAG"],
        "GoalsConceded": data["FTHG"],
        "Shots": data["AS"],
        "ShotsOnTarget": data["AST"],
        "Points": data["FTR"].map(AWAY_POINTS)
    })

    history = pd.concat(
        [home, away],
        ignore_index=True
    )

    # Assign each match to its Premier League season.
    history["Season"] = history["Date"].apply(get_season)

    # Keep each team's matches chronological for rolling averages.
    return history.sort_values(
        ["Team", "Date"]
    ).reset_index(drop=True)


def load_unplayed_fixtures(history):
    """Load upcoming fixtures and remove matches already completed."""

    schedule = pd.read_csv(SCHEDULE_PATH)
    schedule["date"] = pd.to_datetime(schedule["date"])

    known_teams = set(history["Team"].unique())

    # Identify schedule names that cannot be matched to historical teams.
    schedule_teams = (
        set(schedule["home_team"])
        | set(schedule["away_team"])
    )

    unmatched_teams = [
        team
        for team in sorted(schedule_teams)
        if normalize_team_name(team, known_teams) is None
    ]

    if unmatched_teams:
        raise ValueError(
            "The following schedule team names could not be matched:\n"
            + "\n".join(unmatched_teams)
            + "\n\nUpdate TEAM_ALIASES to resolve these names."
        )

    # Standardize schedule names to match the historical dataset.
    schedule["home_team"] = schedule["home_team"].apply(
        lambda team: normalize_team_name(team, known_teams)
    )

    schedule["away_team"] = schedule["away_team"].apply(
        lambda team: normalize_team_name(team, known_teams)
    )

    results = pd.read_csv(RESULTS_PATH)
    results["Date"] = pd.to_datetime(results["Date"])

    # Match fixtures by season and teams so postponed matches are
    # still recognized even when their scheduled dates have changed.
    results["Season"] = results["Date"].apply(get_season)
    schedule["Season"] = schedule["date"].apply(get_season)

    completed = set(zip(
        results["Season"],
        results["HomeTeam"],
        results["AwayTeam"]
    ))

    schedule["fixture_key"] = list(zip(
        schedule["Season"],
        schedule["home_team"],
        schedule["away_team"]
    ))

    # Keep only fixtures that do not have a corresponding result.
    fixtures = schedule[
        ~schedule["fixture_key"].isin(completed)
    ].copy()

    fixtures = fixtures.sort_values(
        "date"
    ).reset_index(drop=True)

    if fixtures.empty:
        raise ValueError("No unplayed fixtures were found.")

    return fixtures


def get_team_features(
    history,
    team,
    venue,
    fixture_date,
    season,
    prefix
):
    """Calculate team features using only matches before the fixture."""

    previous = history[
        (history["Team"] == team)
        & (history["Date"] < fixture_date)
    ]

    current_season = previous[
        previous["Season"] == season
    ]

    venue_matches = previous[
        previous["Venue"] == venue
    ]

    features = {}

    # Calculate recent form using the previous five and ten matches.
    for stat in STATS:
        features[f"{prefix}Avg{stat}"] = (
            previous[stat].tail(SHORT_ROLLING_WINDOW).mean()
        )

        features[f"{prefix}Avg{LONG_ROLLING_WINDOW}{stat}"] = (
            previous[stat].tail(LONG_ROLLING_WINDOW).mean()
        )

    # Calculate averages using only matches from the current season.
    for stat in SEASON_VENUE_STATS:
        features[f"{prefix}SeasonAvg{stat}"] = (
            current_season[stat].mean()
        )

    features[f"{prefix}SeasonMatchesPlayed"] = len(current_season)

    # Calculate historical performance at the fixture's venue.
    for stat in SEASON_VENUE_STATS:
        features[f"{prefix}{venue}Avg{stat}"] = (
            venue_matches[stat].mean()
        )

    return features


def build_fixture_features(fixtures, history):
    """Build numerical model features for every upcoming fixture."""

    rows = []

    for _, fixture in fixtures.iterrows():
        fixture_date = fixture["date"]
        season = get_season(fixture_date)

        home_features = get_team_features(
            history,
            fixture["home_team"],
            "Home",
            fixture_date,
            season,
            "Home"
        )

        away_features = get_team_features(
            history,
            fixture["away_team"],
            "Away",
            fixture_date,
            season,
            "Away"
        )

        features = {
            **home_features,
            **away_features
        }

        # Compare recent home and away team performance.
        features["PointsDiff"] = (
            features["HomeAvgPoints"]
            - features["AwayAvgPoints"]
        )

        features["ShotsOnTargetDiff"] = (
            features["HomeAvgShotsOnTarget"]
            - features["AwayAvgShotsOnTarget"]
        )

        rows.append(features)

    # Match the numerical features and their order to model training.
    return pd.DataFrame(rows).reindex(
        columns=FEATURE_COLUMNS
    ).fillna(0)


def train_fresh_model():
    """Train a new model using the latest prepared training data."""

    training_data = pd.read_csv(TRAINING_PATH)

    X_train = training_data.drop(
        columns=["Target", "SampleWeight"]
    )

    y_train = training_data["Target"]
    sample_weights = training_data["SampleWeight"]

    model = XGBClassifier(**MODEL_PARAMETERS)

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )

    print("\nFresh model trained!")
    print(f"Training matches: {len(training_data)}")
    print(f"Model features: {X_train.shape[1]}")

    return model, X_train.columns.tolist()


def predict_fixtures():
    """Run the complete data preparation, training, and prediction pipeline."""

    refresh_data()

    print("\nLoading team history...")
    history = load_team_history()

    print("\nLoading upcoming fixtures...")
    fixtures = load_unplayed_fixtures(history)

    print(f"Unplayed fixtures found: {len(fixtures)}")

    print("\nBuilding fixture features...")
    X_numeric = build_fixture_features(
        fixtures,
        history
    )

    # Apply the same team encoding used during model preparation.
    encoder = joblib.load(ENCODER_PATH)

    X_teams = fixtures[
        ["home_team", "away_team"]
    ].copy()

    X_teams.columns = [
        "HomeTeam",
        "AwayTeam"
    ]

    X_encoded = encoder.transform(X_teams)

    encoded_columns = encoder.get_feature_names_out(
        ["HomeTeam", "AwayTeam"]
    )

    X_encoded = pd.DataFrame(
        X_encoded,
        columns=encoded_columns
    )

    # Combine numerical statistics and encoded team identities.
    X = pd.concat(
        [
            X_numeric.reset_index(drop=True),
            X_encoded.reset_index(drop=True)
        ],
        axis=1
    )

    model, training_columns = train_fresh_model()

    # Catch differences between prediction and training features.
    missing_features = set(training_columns) - set(X.columns)
    unexpected_features = set(X.columns) - set(training_columns)

    if missing_features or unexpected_features:
        raise ValueError(
            "Prediction features do not match training features.\n"
            f"Missing features: {sorted(missing_features)}\n"
            f"Unexpected features: {sorted(unexpected_features)}"
        )

    # Match the exact feature order used during model training.
    X = X.reindex(columns=training_columns)

    print("\nGenerating predictions...")

    probabilities = model.predict_proba(X)

    if probabilities.shape[1] != len(RESULT_LABELS):
        raise ValueError(
            f"Expected {len(RESULT_LABELS)} prediction classes, "
            f"but found {probabilities.shape[1]}."
        )

    results = fixtures[
        ["date", "home_team", "away_team"]
    ].copy()

    # Select the outcome with the highest predicted probability.
    results["predicted_result"] = [
        RESULT_LABELS[index]
        for index in probabilities.argmax(axis=1)
    ]

    results["home_win_probability"] = probabilities[:, 0]
    results["draw_probability"] = probabilities[:, 1]
    results["away_win_probability"] = probabilities[:, 2]

    results = results.rename(columns={
        "date": "Date",
        "home_team": "HomeTeam",
        "away_team": "AwayTeam"
    })

    # Create the output directory if it does not already exist.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nPredictions completed!")
    print(f"Fixtures predicted: {len(results)}")
    print(f"Output saved to: {OUTPUT_PATH}")

    print("\nPredictions:")
    print(results.to_string(index=False))


if __name__ == "__main__":
    predict_fixtures()
