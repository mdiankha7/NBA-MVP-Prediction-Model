# NBA-MVP-Prediction-Model
OLS Linear Regression model predicting NBA MVP vote share using 10 seasons of Basketball Reference data. Trained on 2016–2024, tested on 2024-25: R² = 0.944, RMSE = 0.005. Correctly identified top 4 MVP candidates (SGA, Jokić, Antetokounmpo, Tatum). Built with Python, pandas, and scikit-learn.
NBA MVP Prediction Model is a Python machine learning project that uses historical NBA stats to predict MVP vote share. It's structured as a clean three-stage pipeline across four files:
Stage 1 — scrape.py (Data Collection)
Scrapes Basketball Reference for every season from 2016 to 2025, pulling three tables per year: MVP voting results, per-game stats, and advanced stats. It merges all of these together with each team's win total for that season, then saves everything to a raw CSV. Polite rate-limiting delays (5–10 seconds between requests) are built in to avoid getting blocked.
Stage 2 — clean.py (Data Preparation)
Loads the raw CSV, resolves column name collisions from the multi-table merge (e.g. PTS_x → PTS), merges in team wins, converts all feature columns to numeric, drops rows with missing values, and saves a clean processed CSV ready for modeling.
Stage 3 — model.py (Training & Evaluation)
Trains a Linear Regression model on seasons 2016–2024 to predict MVP vote share using 13 features: points, rebounds, assists, steals, blocks, FG%, TS%, PER, USG%, Win Shares, BPM, VORP, and team wins. It uses the 2024–25 season as a held-out test set, evaluates with MSE and R², prints feature coefficients to show which stats matter most, and saves the trained model to disk via joblib.
Stage 4 — predict_current.py (Live Prediction)
Loads the saved model, live-scrapes the 2024–25 season stats directly from Basketball Reference, filters to realistic MVP candidates (50+ games, 20+ PPG), and outputs a ranked top-10 prediction — validated against the actual 2024–25 results where SGA won.
Tech stack: Python, pandas, scikit-learn, matplotlib, requests, joblib.
