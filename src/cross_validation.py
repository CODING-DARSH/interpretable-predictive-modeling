import pandas as pd
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)
y = df["PRICE"]

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("Cross Validation Scores:", scores)
print("Mean CV Score:", scores.mean())