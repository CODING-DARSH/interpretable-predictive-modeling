import os

print("STEP 1: Data Cleaning")
os.system("python data_cleaning.py")

print("STEP 2: Feature Engineering")
os.system("python feature_engineering.py")

print("STEP 3: Data Exploration")
os.system("python exploration.py")

print("STEP 4: Hypothesis Testing")
os.system("python hypothesis_testing.py")

print("STEP 5: Train Models")
os.system("python train_models.py")

print("STEP 6: Evaluate Models")
os.system("python evaluate_models.py")

print("STEP 7: Cross Validation")
os.system("python cross_validation.py")

print("STEP 8: Hyperparameter Tuning")
os.system("python hyperparameter_tuning.py")

print("STEP 9: Ensemble Model")
os.system("python ensemble_model.py")

print("STEP 10: SHAP Analysis")
os.system("python shap_analysis.py")

print("STEP 11: Feature Importance")
os.system("python feature_importance.py")

print("STEP 12: LSTM Forecasting")
os.system("python lstm_forecasting.py")

print("PIPELINE FINISHED")