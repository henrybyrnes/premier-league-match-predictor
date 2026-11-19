
from pathlib import Path
import re
import subprocess
import sys

import joblib
import pandas as pd
from xgboost import XGBClassifier

from prepare_data import FEATURE_COLUMNS


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
RAW_CURRENT_DIR = PROJECT_DIR / "data" / "raw" / "current"

RESULTS_PATH = DATA_DIR / "all_matches.csv"
SCHEDULE_PATH = RAW_CURRENT_DIR / "currentschedule.csv"
TRAINING_PATH = DATA_DIR / "training_model.csv"
ENCODER_PATH = DATA_DIR / "team_encoder.joblib"

OUTPUT_DIR = PROJECT_DIR / "data" / "output"
OUTPUT_PATH = OUTPUT_DIR / "predictions.csv"


STATS = [
    "GoalsScored",
    "GoalsConceded",
    "Shots",
    "ShotsOnTarget",
    "Points"
]


TEAM_ALIASES = {
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Coventry City": "Coventry",
    "Tottenham Hotspur": "Tottenham",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "West Ham United": "West Ham",
    "Nottingham Forest": "Nott'm Forest",
    "Sheffield United": "Sheff Utd",
    "Sheffield Wednesday": "Sheff Wed",
    "Leicester City": "Leicester",
    "Norwich City": "Norwich",
    "Cardiff City": "Cardiff",
    "Huddersfield Town": "Huddersfield",
    "Ipswich Town": "Ipswich",
    "Queens Park Rangers": "QPR",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Hull City": "Hull",
    "West Bromwich Albion": "West Brom",
    "West Bromwich": "West Brom",
    "Blackburn Rovers": "Blackburn",
    "Birmingham City": "Birmingham",
    "Bolton Wanderers": "Bolton",
    "Wigan Athletic": "Wigan",
    "Wolverhampton Wanderers": "Wolves",
    "Luton Town": "Luton",
    "Derby County": "Derby",
    "Leeds United": "Leeds",
    "AFC Bournemouth": "Bournemouth",
    "Newcastle Utd": "Newcastle",
    "Man Utd": "Man United",
    "Man City": "Man City",
    "Nottm Forest": "Nott'm Forest",
    "Sheffield Utd": "Sheff Utd"
}


def run_script(script_name):
    """Run another project script."""

    script_path = PROJECT_DIR / "src" / script_name

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR,
        check=True
    )


def refresh_data():
    """Rebuild the combined data, features, and training dataset."""

    print("\nRefreshing match data...")
    run_script("combine_data.py")

    print("\nBuilding match features...")
    run_script("build_features.py")

    print("\nPreparing training data...")
    run_script("prepare_data.py")


def normalize_name(name):
    """Standardize a team name for comparison."""

    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def normalize_team_name(team, known_teams):
    """Match a schedule team to its historical results name."""

    team = str(team).strip()

    # Check for an exact match.
    if team in known_teams:
        return team

    # Check the alias dictionary.
    alias = TEAM_ALIASES.get(team)

    if alias in known_teams:
        return alias

    # Check for a match ignoring punctuation and capitalization.
    normalized_team = normalize_name(team)

    for known_team in known_teams:
        if normalize_name(known_team) == normalized_team:
            return known_team

    return None


def load_team_history():
    """Create a history of each team's previous matches."""

    data = pd.read_csv(RESULTS_PATH)
    data["Date"] = pd.to_datetime(data["Date"])

    home = pd.DataFrame({
        "Date": data["Date"],
        "Team": data["HomeTeam"],
        "Venue": "Home",
        "GoalsScored": data["FTHG"],
        "GoalsConceded": data["FTAG"],
        "Shots": data["HS"],
        "ShotsOnTarget": data["HST"],
        "Points": data["FTR"].map({
            "H": 3,
            "D": 1,
            "A": 0
        })
    })

    away = pd.DataFrame({
        "Date": data["Date"],
        "Team": data["AwayTeam"],
        "Venue": "Away",
        "GoalsScored": data["FTAG"],
        "GoalsConceded": data["FTHG"],
        "Shots": data["AS"],
        "ShotsOnTarget": data["AST"],
        "Points": data["FTR"].map({
            "A": 3,
            "D": 1,
            "H": 0
        })
    })

    history = pd.concat(
        [home, away],
        ignore_index=True
    )

    history["Season"] = (
        history["Date"].dt.year
        - (history["Date"].dt.month < 8)
    )

    history = history.sort_values(
        ["Team", "Date"]
    ).reset_index(drop=True)

    return history


def load_unplayed_fixtures(history):
    """Load the schedule and remove fixtures that have already been played."""

    schedule = pd.read_csv(SCHEDULE_PATH)

    schedule["date"] = pd.to_datetime(schedule["date"])

    known_teams = set(history["Team"].unique())

    # Check every team name in the schedule.
    schedule_teams = (
        set(schedule["home_team"])
        | set(schedule["away_team"])
    )

    unmatched_teams = []

    for team in sorted(schedule_teams):
        if normalize_team_name(team, known_teams) is None:
            unmatched_teams.append(team)

    if unmatched_teams:
        raise ValueError(
            "The following schedule team names could not be matched:\n"
            + "\n".join(unmatched_teams)
            + "\n\nUpdate TEAM_ALIASES to resolve these names."
        )

    # Normalize all schedule team names.
    schedule["home_team"] = schedule["home_team"].apply(
        lambda team: normalize_team_name(team, known_teams)
    )

    schedule["away_team"] = schedule["away_team"].apply(
        lambda team: normalize_team_name(team, known_teams)
    )

    # Load completed matches.
    results = pd.read_csv(RESULTS_PATH)
    results["Date"] = pd.to_datetime(results["Date"])

    completed = set(
        zip(
            results["Date"].dt.date,
            results["HomeTeam"],
            results["AwayTeam"]
        )
    )

    # Create fixture identifiers.
    schedule["fixture_key"] = list(zip(
        schedule["date"].dt.date,
        schedule["home_team"],
        schedule["away_team"]
    ))

    # Remove completed fixtures.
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
    """Calculate a team's features using only previous matches."""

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

    # Previous five-match and ten-match averages.
    for stat in STATS:
        features[f"{prefix}Avg{stat}"] = (
            previous[stat].tail(5).mean()
        )

        features[f"{prefix}Avg10{stat}"] = (
            previous[stat].tail(10).mean()
        )

    # Current-season averages.
    for stat in [
        "Points",
        "GoalsScored",
        "GoalsConceded"
    ]:
        features[f"{prefix}SeasonAvg{stat}"] = (
            current_season[stat].mean()
        )

    features[f"{prefix}SeasonMatchesPlayed"] = (
        len(current_season)
    )

    # Venue-specific averages.
    for stat in [
        "Points",
        "GoalsScored",
        "GoalsConceded"
    ]:
        features[f"{prefix}{venue}Avg{stat}"] = (
            venue_matches[stat].mean()
        )

    return features


def build_fixture_features(fixtures, history):
    """Build numerical features for upcoming fixtures."""

    rows = []

    for _, fixture in fixtures.iterrows():
        fixture_date = fixture["date"]

        season = (
            fixture_date.year
            - (fixture_date.month < 8)
        )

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

        # Comparative features.
        features["PointsDiff"] = (
            features["HomeAvgPoints"]
            - features["AwayAvgPoints"]
        )

        features["ShotsOnTargetDiff"] = (
            features["HomeAvgShotsOnTarget"]
            - features["AwayAvgShotsOnTarget"]
        )

        rows.append(features)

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

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss"
    )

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
    """Run the complete prediction pipeline."""

    # Refresh all data and retrain the encoder.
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

    # Load the encoder fitted during data preparation.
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

    # Combine numerical and encoded features.
    X = pd.concat(
        [
            X_numeric.reset_index(drop=True),
            X_encoded.reset_index(drop=True)
        ],
        axis=1
    )

    # Train a fresh model using the latest results.
    model, training_columns = train_fresh_model()

    # Ensure feature names and order match training.
    X = X.reindex(
        columns=training_columns,
        fill_value=0
    )

    if X.shape[1] != 96:
        raise ValueError(
            f"Expected 96 features, but found {X.shape[1]}."
        )

    print("\nGenerating predictions...")

    probabilities = model.predict_proba(X)

    results = fixtures[
        ["date", "home_team", "away_team"]
    ].copy()

    results["predicted_result"] = [
        ["H", "D", "A"][index]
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

    # Save predictions.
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
