
"""
Combine historical and current Premier League match results
into a standardized, chronologically ordered dataset.

Input:
    - Historical season CSVs from data/raw/historic/
    - Current-season results from data/raw/current/

Output:
    - Combined match dataset at data/processed/all_matches.csv
"""

from pathlib import Path

import pandas as pd


# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

HISTORIC_DIR = PROJECT_DIR / "data" / "raw" / "historic"
CURRENT_DIR = PROJECT_DIR / "data" / "raw" / "current"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"


# Input and output filenames
CURRENT_RESULTS_FILE = "currentresults.csv"
OUTPUT_FILENAME = "all_matches.csv"


# Columns required from each results CSV.
REQUIRED_COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
    "HS",
    "AS",
    "HST",
    "AST"
]

# Columns required for a match to be considered completed.
REQUIRED_RESULT_COLUMNS = [
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR"
]

# Columns used to identify duplicate matches.
DUPLICATE_CHECK_COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam"
]


def load_matches(file: Path) -> pd.DataFrame:
    """
    Load and standardize a match results CSV.

    Validates required columns, retains relevant match statistics,
    converts dates, and removes incomplete match records.
    """
    df = pd.read_csv(file)

    # Ensure the CSV contains all required columns.
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file.name} is missing columns: {missing_columns}"
        )

    # Retain only the columns used by the prediction pipeline.
    df = df[REQUIRED_COLUMNS].copy()

    # Convert dates to datetime objects for chronological sorting.
    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    # Remove rows without completed match results.
    df = df.dropna(subset=REQUIRED_RESULT_COLUMNS)

    # Invalid dates cannot be used reliably in chronological processing.
    if df["Date"].isna().any():
        raise ValueError(
            f"{file.name} contains matches with invalid dates."
        )

    return df


# Load historical season results from the raw historic data directory.
historic_files = sorted(HISTORIC_DIR.glob("*.csv"))

if not historic_files:
    raise FileNotFoundError(
        f"No historical CSV files found in {HISTORIC_DIR}"
    )

# Standardize each historical season and collect the resulting DataFrames.
match_dataframes = [
    load_matches(file) for file in historic_files
]


# Load current-season results separately from the historical season files.
current_file = CURRENT_DIR / CURRENT_RESULTS_FILE

if not current_file.exists():
    raise FileNotFoundError(
        f"Current results file not found: {current_file}"
    )

# Standardize current-season results and add them to the historical datasets.
current_matches = load_matches(current_file)
match_dataframes.append(current_matches)


# Combine all seasons into a single dataset.
all_matches = pd.concat(match_dataframes, ignore_index=True)

# Sort matches chronologically for downstream feature engineering.
all_matches = all_matches.sort_values("Date").reset_index(drop=True)


# Identify duplicate matches using date and home/away team combinations.
duplicate_matches = all_matches.duplicated(
    subset=DUPLICATE_CHECK_COLUMNS
)

if duplicate_matches.any():
    raise ValueError(
        f"Found {duplicate_matches.sum()} duplicate matches."
    )


# Create the processed data directory if it does not already exist.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Export the combined dataset for use in downstream feature engineering.
output_file = OUTPUT_DIR / OUTPUT_FILENAME
all_matches.to_csv(output_file, index=False)


# Display a summary of the combined dataset for basic validation.
print("Combined dataset created!")
print(f"Historical files loaded: {len(historic_files)}")
print(f"Current-season matches: {len(current_matches)}")
print(f"Total matches: {len(all_matches)}")
print(
    f"Date range: {all_matches['Date'].min()} "
    f"to {all_matches['Date'].max()}"
)

print("\nMissing values:")
print(all_matches.isna().sum())

print("\nFirst five matches:")
print(all_matches.head())

print("\nLast five matches:")
print(all_matches.tail())
