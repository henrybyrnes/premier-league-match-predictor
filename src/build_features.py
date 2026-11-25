"""This file is a feature engineering pipeline, it takes historical match data and transforms it into
containing how each team has performed before the match
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent


#Input and output file locations for the data
DATA_PATH = PROJECT_DIR / "data" / "processed" / "all_matches.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "matches_with_features.csv"


#Configures statistics
STATS = ["GoalsScored", "GoalsConceded", "Shots", "ShotsOnTarget", "Points"]

#statistics based on home vs away
VENUE_STATS = ["Points", "GoalsScored", "GoalsConceded"]


SEASON_START_MONTH = 8

def load_matches():
    """Load and prepare match data."""
    data = pd.read_csv(DATA_PATH)
    data["Date"] = pd.to_datetime(data["Date"])   #converts to Pandas datetime object
    data = data.sort_values("Date").reset_index(drop=True)   #sorts from oldest to newest
    data["MatchID"] = data.index   #creates a unique id for each match

    return data


def calculate_team_features(data):
    """Calculate rolling and season-to-date averages from previous matches."""


    # Create a DataFrame containing each team's home performances.
    # Standardize column names so home and away statistics can be
    # processed using the same calculations later.
    home = pd.DataFrame({
        "Venue": "Home",
        "MatchID": data["MatchID"],
        "Date": data["Date"],
        "Team": data["HomeTeam"],
        "GoalsScored": data["FTHG"],
        "GoalsConceded": data["FTAG"],
        "Shots": data["HS"],
        "ShotsOnTarget": data["HST"],
        "Points": data["FTR"].map({"H": 3, "D": 1, "A": 0})
    })

    #Does the same for away fixtures
    away = pd.DataFrame({
        "Venue": "Away",
        "MatchID": data["MatchID"],
        "Date": data["Date"],
        "Team": data["AwayTeam"],
        "GoalsScored": data["FTAG"],
        "GoalsConceded": data["FTHG"],
        "Shots": data["AS"],
        "ShotsOnTarget": data["AST"],
        "Points": data["FTR"].map({"A": 3, "D": 1, "H": 0})
    })

    #Combines both hokme and away into one, giving one line for each team
    team_matches = pd.concat([home, away], ignore_index=True)


    # Assign each match to its Premier League season.
    # Seasons begin in August, so matches from January through July
    # are assigned to the previous calendar year.
    team_matches["Season"] = (
        team_matches["Date"].dt.year
        - (team_matches["Date"].dt.month < SEASON_START_MONTH)
    )


    # Sort by team and date to ensure historical calculations use
    # matches in chronological order.
    # MatchID provides a secondary sorting key when dates are identical.
    team_matches = team_matches.sort_values(["Team", "Date", "MatchID"])

    # Calculate historical averages separately for each team's
    # home and away performances.
    for stat in VENUE_STATS:
        team_matches[f"VenueAvg{stat}"] = (
            team_matches.groupby(["Team", "Venue"])[stat]
            .transform(
                # Exclude the current match, then calculate the
                # expanding average using all previous matches.
                lambda x: x.shift(1).expanding(min_periods=1).mean() #shift(1) so we do not include current match
            )
        )

    # Calculate rolling averages using each team's previous five matches.
    for stat in STATS:
        team_matches[f"Avg{stat}"] = (
            team_matches.groupby("Team")[stat]
            .transform(
                # Exclude the current match and calculate the average
                # using at most the five most recent observations.
                lambda x: x.shift(1).rolling(window=5, min_periods=1).mean()
            )
        )

        # Calculate rolling averages using each team's previous ten matches.
        team_matches[f"Avg10{stat}"] = (
            team_matches.groupby("Team")[stat]
            .transform(
                # Exclude the current match and calculate the average
                # using at most the ten most recent observations.
                lambda x: x.shift(1).rolling(window=10, min_periods=1).mean()
            )
        )

        # Calculate season-to-date averages using all previous matches
        # played by the team in the current season.
        team_matches[f"SeasonAvg{stat}"] = (
            team_matches.groupby(["Team", "Season"])[stat]
            .transform(
                # Exclude the current match and calculate the expanding
                # average within the current season only.
                lambda x: x.shift(1).expanding(min_periods=1).mean()
            )
        )

    # Count the number of matches each team has played in the current
    # season before the match being considered.
    team_matches["SeasonMatchesPlayed"] = (
        team_matches.groupby(["Team", "Season"]).cumcount()
    )

    # Select the historical performance features and identifiers
    # that will be returned for each team's match.
    feature_columns = (
        [f"Avg{s}" for s in STATS]
        + [f"Avg10{s}" for s in STATS]
        + [
            "SeasonAvgPoints",
            "SeasonAvgGoalsScored",
            "SeasonAvgGoalsConceded",
            "SeasonMatchesPlayed"
        ]
        + [f"VenueAvg{s}" for s in VENUE_STATS]
    )

    return team_matches[["MatchID", "Team"] + feature_columns]


def build_features():
    """Build the final match dataset with historical team features."""

    # Load and prepare the original historical match data.
    data = load_matches()

    # Calculate historical performance features for every team's
    # participation in each match.
    team_features = calculate_team_features(data)

        # Rename the team features to identify them as belonging to
    # the home team. The venue averages represent the team's
    # historical performance in home matches.
    home_features = team_features.rename(columns={
        "VenueAvgPoints": "HomeVenueAvgPoints",
        "VenueAvgGoalsScored": "HomeVenueAvgGoalsScored",
        "VenueAvgGoalsConceded": "HomeVenueAvgGoalsConceded",
        "Team": "HomeTeam",
        "SeasonMatchesPlayed": "HomeSeasonMatchesPlayed",
        **{f"Avg{s}": f"HomeAvg{s}" for s in STATS},
        **{f"Avg10{s}": f"HomeAvg10{s}" for s in STATS},
        **{
            f"SeasonAvg{s}": f"HomeSeasonAvg{s}"
            for s in ["Points", "GoalsScored", "GoalsConceded"]
        }
    })

    # Rename the same features to identify them as belonging to
    # the away team. The venue averages now represent away matches.
    away_features = team_features.rename(columns={
        "VenueAvgPoints": "AwayVenueAvgPoints",
        "VenueAvgGoalsScored": "AwayVenueAvgGoalsScored",
        "VenueAvgGoalsConceded": "AwayVenueAvgGoalsConceded",
        "Team": "AwayTeam",
        "SeasonMatchesPlayed": "AwaySeasonMatchesPlayed",
        **{f"Avg{s}": f"AwayAvg{s}" for s in STATS},
        **{f"Avg10{s}": f"AwayAvg10{s}" for s in STATS},
        **{
            f"SeasonAvg{s}": f"AwaySeasonAvg{s}"
            for s in ["Points", "GoalsScored", "GoalsConceded"]
        }
    })

    # Attach each home team's historical features to its match.
    # A left join preserves every original match.
    data = data.merge(
        home_features,
        on=["MatchID", "HomeTeam"],
        how="left",
        validate="one_to_one"
    )

    # Attach each away team's historical features in the same way.
    data = data.merge(
        away_features,
        on=["MatchID", "AwayTeam"],
        how="left",
        validate="one_to_one"
    )

    # MatchID was only needed to connect the feature rows to matches.
    data = data.drop(columns=["MatchID"])

    # Create the output directory if it does not already exist.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Export the completed dataset without the DataFrame index.
    data.to_csv(OUTPUT_PATH, index=False)



if __name__ == "__main__":
    build_features()
