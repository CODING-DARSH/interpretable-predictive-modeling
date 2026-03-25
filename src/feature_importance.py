import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)

model = joblib.load("../models/RandomForest.pkl")

importance = model.feature_importances_

feat = pd.Series(importance, index=X.columns)

feat.nlargest(20).plot(kind="barh")

plt.title("Top Features Affecting Price")

plt.show()