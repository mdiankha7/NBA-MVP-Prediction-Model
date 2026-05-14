# model.py
# Trains a Linear Regression model on historical MVP voting data (2015-16 through 2023-24),
# evaluates it on the held-out 2024-25 season, and saves the model to disk.

import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the cleaned dataset produced by clean.py
df = pd.read_csv("../data/processed/cleaned_data.csv")

# Define features used to predict MVP vote share
features = [
    "PTS", "TRB", "AST", "STL", "BLK",
    "FG%", "TS%", "PER", "USG%", "WS", "BPM", "VORP",
    "Team_Wins"
]

# Temporal train/test split:
# Train on 2015-16 through 2023-24 (Years 2016-2024)
# Test on 2024-25 (Year 2025) — results are already public so we can validate
train_df = df[df["Year"] != 2025]
test_df  = df[df["Year"] == 2025]

X_train = train_df[features]
y_train = train_df["Share"]

X_test = test_df[features]
y_test = test_df["Share"]

print(f"Training rows (2016-2024): {len(train_df)}")
print(f"Test rows     (2025):      {len(test_df)}")

# Train the linear regression model on historical seasons only
model = LinearRegression()
model.fit(X_train, y_train)

# Save the trained model so predict_current.py can load it
# without retraining from scratch
os.makedirs("../models", exist_ok=True)
joblib.dump(model, "../models/mvp_model.pkl")
print("Model saved to ../models/mvp_model.pkl")

# Evaluate model on the held-out 2024-25 test set
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)
print(f"MSE: {mse}")
print(f"R^2: {r2}")

# Show how much each feature influences the prediction
coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
})
print("\nFeature Importance:")
print(coefficients.sort_values(by="Coefficient", ascending=False))

# Compute fitted values on the full training set
# These are NOT out-of-sample predictions and should not be interpreted as true generalization
train_df = train_df.copy()
train_df["Fitted Share"] = model.predict(X_train)

top10_fitted = train_df.sort_values(by="Fitted Share", ascending=False).head(10)
print("\nTop In-Sample Fitted MVP Shares (training data — not out-of-sample predictions):")
print(top10_fitted[["Year", "Player", "Team_Wins", "Fitted Share"]])

# Show predicted vs actual for the 2024-25 test set
test_df = test_df.copy()
test_df["Predicted Share"] = y_pred
print("\n2024-25 Test Set — Predicted vs Actual:")
print(
    test_df[["Player", "Tm", "Share", "Predicted Share"]]
    .sort_values("Predicted Share", ascending=False)
    .to_string()
)

# Plot actual vs predicted share on the 2024-25 test set
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", label="y = x (perfect prediction)")

ax.set_xlabel("Actual MVP Share — 2024-25 season")
ax.set_ylabel("Predicted MVP Share — 2024-25 season")
ax.set_title("Actual vs Predicted MVP Share — 2024-25 Test Set")
ax.legend()
plt.show()