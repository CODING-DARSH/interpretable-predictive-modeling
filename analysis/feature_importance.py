import pandas as pd
import joblib
import matplotlib.pyplot as plt


df = pd.read_csv("../data/features_dataset.csv")

X = df.drop("price", axis=1)

model = joblib.load("../models/RandomForest.pkl")

importance = model.feature_importances_

feat = pd.Series(importance, index=X.columns)

feat.sort_values().plot(kind="barh", figsize=(10,6))

plt.title("Feature Importance")

plt.show()