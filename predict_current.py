# predict_current.py
# Loads the saved model (trained on 2016-2024) and scrapes 2024-25 season stats
# from Basketball Reference to predict MVP vote share and compare against
# the actual 2024-25 vote results (SGA won, Jokić 2nd, etc.)

import pandas as pd
import requests
from io import StringIO
import time
import joblib

# The season year to predict for — 2025 = the 2024-25 season
# We use this year because the MVP award has already been given out,
# allowing us to directly compare our predictions against actual vote shares.
CURRENT_YEAR = 2025

# Features must match exactly what the model was trained on in model.py
features = [
    "PTS", "TRB", "AST", "STL", "BLK",
    "FG%", "TS%", "PER", "USG%", "WS", "BPM", "VORP",
    "Team_Wins"
]

# Maps Basketball Reference team abbreviations to full team names
# "CHA" removed — standardized to "CHO" to prevent broken reverse lookup
# from duplicate values in the dictionary
team_abbrev_to_name = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BRK": "Brooklyn Nets",
    "CHO": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHO": "Phoenix Suns", "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

def flatten_columns(df):
    # Collapse multi-level column headers down to a single level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    df.columns = df.columns.astype(str).str.strip()
    return df

def read_bref_table(url, table_id):
    # Fetch a specific HTML table from Basketball Reference by its id attribute
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text), attrs={"id": table_id})
    df = flatten_columns(tables[0])
    # Remove repeated header rows that Basketball Reference injects mid-table
    df = df[df["Rk"] != "Rk"]
    return df

def get_current_team_wins(year):
    # Scrape the standings page to get each team's win total for the given season
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}.html"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    for table in tables:
        table = flatten_columns(table)
        if "Team" in table.columns and "W" in table.columns:
            table = table[table["Team"] != "Team"]
            table["Team"] = table["Team"].str.replace("*", "", regex=False).str.strip()
            table["W"] = pd.to_numeric(table["W"], errors="coerce")
            name_to_abbrev = {v: k for k, v in team_abbrev_to_name.items()}
            table["Tm"] = table["Team"].map(name_to_abbrev)
            return table[["Tm", "W"]].rename(columns={"W": "Team_Wins"})

    raise ValueError(f"No team wins table found for {year}")

# Load the model saved by model.py
# Trained exclusively on 2016-2024 data — 2025 was never seen during training
print("Loading saved model...")
model = joblib.load("../models/mvp_model.pkl")
print("Model loaded.")

# Build URLs for the 2024-25 season
per_game_url = f"https://www.basketball-reference.com/leagues/NBA_{CURRENT_YEAR}_per_game.html"
advanced_url = f"https://www.basketball-reference.com/leagues/NBA_{CURRENT_YEAR}_advanced.html"

# Scrape per-game and advanced stats with a delay between requests
# to avoid getting blocked by Basketball Reference
per_game = read_bref_table(per_game_url, "per_game_stats")
time.sleep(5)

advanced = read_bref_table(advanced_url, "advanced")
time.sleep(5)

print("Per-game columns:", per_game.columns.tolist())

# Keep only the first row per player to remove traded player duplicates
per_game = per_game.drop_duplicates(subset=["Player"], keep="first")
advanced = advanced.drop_duplicates(subset=["Player"], keep="first")

# Basketball Reference renamed "Tm" to "Team" at some point — normalize it
if "Team" in per_game.columns and "Tm" not in per_game.columns:
    per_game = per_game.rename(columns={"Team": "Tm"})

if "Tm" not in per_game.columns:
    raise ValueError(f"Could not find team column. Available columns: {per_game.columns.tolist()}")

# Select only the columns we need from each table
per_game_cols = [
    "Player", "Tm", "G", "PTS", "TRB", "AST", "STL", "BLK",
    "FG%", "3P%", "FT%"
]
advanced_cols = [
    "Player", "PER", "TS%", "USG%", "WS", "BPM", "VORP"
]

# Merge per-game and advanced stats on player name
current = per_game[per_game_cols].merge(
    advanced[advanced_cols],
    on="Player",
    how="left"
)

# Scrape 2024-25 team win totals and merge onto player data
print("Fetching 2024-25 team wins...")
team_wins_current = get_current_team_wins(CURRENT_YEAR)
time.sleep(5)

print("Team wins sample:\n", team_wins_current.head())

current = current.merge(team_wins_current, on="Tm", how="left")

# Print null counts to help debug any missing data before dropping rows
print("Null counts:\n", current[features].isnull().sum())

# Convert all feature columns to numeric, forcing any bad values to NaN
for col in features:
    current[col] = pd.to_numeric(current[col], errors="coerce")

current["G"] = pd.to_numeric(current["G"], errors="coerce")

# Drop rows with any missing feature values
current = current.dropna(subset=features)

# Filter to realistic MVP candidates only
# Minimum 50 games played and 20 PPG to exclude fringe players
current = current[
    (current["G"] >= 50) &
    (current["PTS"] >= 20)
]

print(f"Candidates after filter: {len(current)}")

# Generate predicted MVP vote share for each candidate
current["Predicted Share"] = model.predict(current[features])

# Display the top 10 predicted MVP candidates
top10 = current.sort_values("Predicted Share", ascending=False).head(10)

print("\n2024-25 MVP Predictions (compare against actual results where SGA won):")
print(
    top10[
        ["Player", "Tm", "Team_Wins", "PTS", "TRB", "AST", "PER", "WS", "BPM", "Predicted Share"]
    ]
)