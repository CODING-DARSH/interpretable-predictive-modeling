import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import StackingRegressor

from xgboost import XGBRegressor

# load data
df = pd.read_csv("../data/processed/features.csv")

X = df.drop("PRICE", axis=1)
y = df["PRICE"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# base models
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    random_state=42
)

xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8
)

# stacking
stack_model = StackingRegressor(

    estimators=[
        ("rf", rf),
        ("xgb", xgb)
    ],

    final_estimator=Ridge(),

    cv=5,

    n_jobs=-1
)

# train
stack_model.fit(X_train_scaled, y_train)

print("Stacking model trained")