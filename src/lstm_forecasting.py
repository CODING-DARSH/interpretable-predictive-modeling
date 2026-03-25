import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("../data/processed/features.csv")

prices = df["PRICE"].values.reshape(-1,1)

scaler = MinMaxScaler()

scaled = scaler.fit_transform(prices)

X = []
y = []

window = 10

for i in range(window, len(scaled)):

    X.append(scaled[i-window:i])
    y.append(scaled[i])

X = np.array(X)
y = np.array(y)

model = Sequential()

model.add(LSTM(64, return_sequences=True))
model.add(LSTM(32))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X,
    y,
    epochs=20,
    batch_size=32
)