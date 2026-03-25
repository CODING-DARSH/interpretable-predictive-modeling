import pandas as pd
import joblib
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor

from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)
y = df["PRICE"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {

    "Linear": LinearRegression(),
    
    "Ridge": Ridge(alpha=1.0),

    "Lasso": Lasso(alpha=0.1),

    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5
    ),

    "XGBoost": XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8
    ),

    "NeuralNet": MLPRegressor(
        hidden_layer_sizes=(128,64,32),
        max_iter=200
    )
}

results = {}

for name, model in models.items():

    print(f"\nTraining {name}")
    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)

    import numpy as np
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    results[name] = (r2, rmse)

    joblib.dump(model, f"../models/{name}.pkl")

print("\nModel Performance")

for m in results:
    print(m, results[m])