import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("house_data.csv")

X = data[["size_sqft"]]
y = data["price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict price
predicted_price = model.predict([[1200]])

print("Predicted price for 1200 sqft house:", predicted_price[0])

# Plot
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("House Size (sqft)")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.show()