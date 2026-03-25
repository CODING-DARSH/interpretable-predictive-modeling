import pandas as pd
import joblib
import sys
import os
sys.path.append("../utils")
from metrics import evaluate_regression

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)
y = df["PRICE"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


models = [
    "Linear",
    "Ridge",
    "Lasso",
    "RandomForest",
    "XGBoost",
    "NeuralNet"
]

results = []

for model_name in models:

    model = joblib.load(f"../models/{model_name}.pkl")

    preds = model.predict(X_test_scaled)

    evaluation = evaluate_regression(y_test, preds)

    evaluation["model"] = model_name

    results.append(evaluation)


results_df = pd.DataFrame(results)
os.makedirs("../reports", exist_ok=True)
results_df.to_csv("../reports/model_results.csv", index=False)
print(results_df.sort_values("R2", ascending=False))