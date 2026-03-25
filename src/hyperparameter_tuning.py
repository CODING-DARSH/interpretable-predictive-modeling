import optuna
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
import pandas as pd

df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)
y = df["PRICE"]


def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators",100,800),
        "max_depth": trial.suggest_int("max_depth",3,12),
        "learning_rate": trial.suggest_float("learning_rate",0.01,0.3)
    }

    model = XGBRegressor(**params)

    score = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="r2"
    ).mean()

    return score


study = optuna.create_study(direction="maximize")

study.optimize(objective, n_trials=50)

print(study.best_params)