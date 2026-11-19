
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

HISTORIC_DIR = PROJECT_DIR / "data" / "raw" / "historic"
CURRENT_DIR = PROJECT_DIR / "data" / "raw" / "current"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# Columns we want to retain
columns = [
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


def load_matches(file: Path) -> pd.DataFrame:
    """Load a results CSV and retain the required match columns."""
    df = pd.read_csv(file)

    missing_columns = [col for col in columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"{file.name} is missing columns: {missing_columns}"
        )

    df = df[columns].copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )

    # Remove rows without actual match results
    df = df.dropna(
        subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    )

    return df


# Load historical seasons, excluding the current results file
files = sorted(HISTORIC_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(f"No historical CSV files found in {HISTORIC_DIR}")

matches = []

for file in files:
    matches.append(load_matches(file))

# Load current-season results separately
current_file = CURRENT_DIR / "currentresults.csv"

if not current_file.exists():
    raise FileNotFoundError(f"Current results file not found: {current_file}")

current_matches = load_matches(current_file)
matches.append(current_matches)

# Combine historical and current-season results
data = pd.concat(matches, ignore_index=True)

# Sort chronologically
data = data.sort_values("Date").reset_index(drop=True)

# Check for duplicate matches
duplicate_matches = data.duplicated(
    subset=["Date", "HomeTeam", "AwayTeam"]
)

if duplicate_matches.any():
    raise ValueError(
        f"Found {duplicate_matches.sum()} duplicate matches."
    )

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save combined dataset
data.to_csv(OUTPUT_DIR / "all_matches.csv", index=False)

# Display summary
print("Combined dataset created!")
print(f"Historical files loaded: {len(files)}")
print(f"Current-season matches: {len(current_matches)}")
print(f"Total matches: {len(data)}")
print(f"Date range: {data['Date'].min()} to {data['Date'].max()}")

print("\nMissing values:")
print(data.isna().sum())

print("\nFirst five matches:")
print(data.head())

print("\nLast five matches:")
print(data.tail())
