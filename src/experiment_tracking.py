import pandas as pd
import time

results = []

def log_result(model_name, r2, rmse, training_time):

    results.append({
        "model": model_name,
        "R2": r2,
        "RMSE": rmse,
        "training_time": training_time
    })

def save_results():

    df = pd.DataFrame(results)

    df.to_csv("../reports/model_results.csv", index=False)