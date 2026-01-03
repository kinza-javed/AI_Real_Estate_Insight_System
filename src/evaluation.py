import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_csv("data/final_features.csv")
model = joblib.load("models/linear_model.pkl")

X = df.drop(columns=["price", "affordable"])
y = df["price"]

predictions = model.predict(X)

plt.figure()
plt.scatter(y, predictions)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()
