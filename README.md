# premier-league-match-predictor
Premier League match outcome prediction using XGBoost and historical match statistics
## Overview

This project is a Premier League match outcome predictor built using Python and XGBoost. It uses historical match results and current-season data to predict the outcome of upcoming fixtures: Home Win, Draw, or Away Win.

The model uses match statistics, including recent form, goals scored and conceded, shots, points, venue-specific performance, and team information. It is trained on the seven most recent completed seasons, alongside results from the current season.

## How to Run

1. Clone the repository and navigate to the project directory.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Update the CSV files in `data/raw/`:
   - `historic/` contains historical Premier League results.
   - `current/` contains the current season's completed results and full fixture schedule.
4. Run the predictor:
   ```bash
   python src/predict.py
   ```

The script automatically:
- Combines historical and current-season results.
- Processes the data and generates match features.
- Prepares the training dataset using the seven most recent completed seasons and current-season results.
- Trains a new XGBoost model.
- Identifies upcoming fixtures from the current schedule.
- Generates Home Win, Draw, and Away Win probabilities for each fixture.

Predictions are saved to:

`data/output/predictions.csv`

The model is retrained every time the script runs, so predictions reflect the latest available match results.
