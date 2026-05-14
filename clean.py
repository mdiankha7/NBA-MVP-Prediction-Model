import pandas as pd
import os

df = pd.read_csv("../data/raw/nba_mvp_candidates_2016_2025.csv")

df = df.rename(columns={
    "PTS_x": "PTS",
    "TRB_x": "TRB",
    "AST_x": "AST",
    "STL_x": "STL",
    "BLK_x": "BLK",
    "FG%_x": "FG%",
    "3P%_x": "3P%",
    "FT%_x": "FT%",
    "WS_y": "WS"
})

team_wins = pd.read_csv("../data/raw/team_wins.csv")

df = df.merge(
    team_wins,
    on=["Year", "Tm"],
    how="left"
)

if "Team_Wins_y" in df.columns:
    df["Team_Wins"] = df["Team_Wins_y"]
elif "Team_Wins_x" in df.columns:
    df["Team_Wins"] = df["Team_Wins_x"]

cols = [
    "Share", "PTS", "TRB", "AST", "STL", "BLK",
    "FG%", "TS%", "PER", "USG%", "WS", "BPM", "VORP",
    "Team_Wins"
]

for col in cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

rows_before = len(df)
df = df.dropna(subset=cols)
rows_after = len(df)
rows_dropped = rows_before - rows_after
print(f"Rows before dropna: {rows_before}")
print(f"Rows after dropna:  {rows_after}")
print(f"Rows dropped:       {rows_dropped}")

os.makedirs("../data/processed", exist_ok=True)

df.to_csv("../data/processed/cleaned_data.csv", index=False)

print("Cleaning complete!")
print(df[["Year", "Player", "Tm", "Team_Wins"] + cols].head())