import pandas as pd
import time
import os

# "CHA" removed — standardized to "CHO" (Basketball Reference standard since 2014-15)
# to prevent broken reverse lookup from duplicate values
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
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    return df

def read_table(url, attrs=None, pause=5):
    print(f"Reading: {url}")
    table = pd.read_html(url, attrs=attrs)[0]
    time.sleep(pause)
    return table

def get_team_wins(year):
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}.html"

    tables = pd.read_html(url)
    time.sleep(5)

    for table in tables:
        table = flatten_columns(table)

        if "Team" in table.columns and "W" in table.columns:
            table = table[table["Team"] != "Team"]
            table["Team"] = table["Team"].str.replace("*", "", regex=False)
            table["W"] = pd.to_numeric(table["W"], errors="coerce")
            return table[["Team", "W"]]

    raise ValueError(f"No team wins table found for {year}")

years = range(2016, 2026)
all_data = []

for year in years:
    print(f"\nScraping {year}...")

    awards_url = f"https://www.basketball-reference.com/awards/awards_{year}.html"
    per_game_url = f"https://www.basketball-reference.com/leagues/NBA_{year}_per_game.html"
    advanced_url = f"https://www.basketball-reference.com/leagues/NBA_{year}_advanced.html"

    try:
        mvp = read_table(awards_url, attrs={"id": "mvp"})
        per_game = read_table(per_game_url, attrs={"id": "per_game_stats"})
        advanced = read_table(advanced_url, attrs={"id": "advanced"})
        team_wins = get_team_wins(year)

        mvp = flatten_columns(mvp)
        per_game = flatten_columns(per_game)
        advanced = flatten_columns(advanced)

        per_game = per_game[per_game["Rk"] != "Rk"]
        advanced = advanced[advanced["Rk"] != "Rk"]

        per_game = per_game.drop_duplicates(subset=["Player"], keep="first")
        advanced = advanced.drop_duplicates(subset=["Player"], keep="first")

        per_game_cols = [
            "Player", "G", "PTS", "TRB", "AST", "STL", "BLK",
            "FG%", "3P%", "FT%"
        ]

        advanced_cols = [
            "Player", "PER", "TS%", "USG%", "WS", "BPM", "VORP"
        ]

        df = mvp.merge(per_game[per_game_cols], on="Player", how="left")
        df = df.merge(advanced[advanced_cols], on="Player", how="left")

        df["TeamName"] = df["Tm"].map(team_abbrev_to_name)

        df = df.merge(
            team_wins,
            left_on="TeamName",
            right_on="Team",
            how="left"
        )

        df = df.rename(columns={"W": "Team_Wins"})
        df["Year"] = year

        all_data.append(df)

        print(f"Finished {year}")
        time.sleep(10)

    except Exception as e:
        print(f"Error scraping {year}: {e}")
        print("Stopping so you do not keep hitting the site.")
        break

if len(all_data) > 0:
    final_df = pd.concat(all_data, ignore_index=True)

    os.makedirs("../data/raw", exist_ok=True)

    final_df.to_csv("../data/raw/nba_mvp_candidates_2016_2025.csv", index=False)

    print("\nScraping complete!")
    print(final_df.head())
else:
    print("No data was scraped.")