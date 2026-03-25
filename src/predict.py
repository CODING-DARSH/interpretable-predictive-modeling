import joblib
import numpy as np

model = joblib.load("../models/XGBoost.pkl")

sample = np.array([[1200,3,2,1,0,1,0]])

pred = model.predict(sample)

print("Predicted Price:", pred[0])