import shap
import pandas as pd
import joblib

df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)

model = joblib.load("../models/XGBoost.pkl")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)

shap.summary_plot(shap_values, X)