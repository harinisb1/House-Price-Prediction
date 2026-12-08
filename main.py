import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df=pd.read_csv("house_data.csv")
print(df)

print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("Missing Values:")
print(df.isnull().sum())

plt.figure(figsize=(8, 5))

plt.scatter(df['Area'], df['Price'])

plt.xlabel("House Area (sq. ft.)")
plt.ylabel("House Price (₹)")
plt.title("House Area vs House Price")

plt.show()

X = df[['Area', 'Bedrooms', 'Age', 'Location']]

y = df['Price']

print("Input Features:")
print(X.head())

print("\nTarget Output:")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model trained successfully!")

y_pred = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("Predicted Prices:")
print(y_pred)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)

print("R2 Score:", r2)

new_house = [[1200, 3, 5, 1]]

predicted_price = model.predict(new_house)

print("Predicted House Price: ₹", predicted_price[0])

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()

importance = model.feature_importances_

features = X.columns

plt.figure(figsize=(8, 5))

plt.bar(features, importance)

plt.xlabel("House Features")
plt.ylabel("Importance")
plt.title("Feature Importance in House Price Prediction")

plt.show()

print("Feature Importance:")
for feature, value in zip(features, importance):
    print(feature, ":", value)

new_house = [[1200, 3, 5, 1]]

predicted_price = model.predict(new_house)[0]

print("House Details")
print("----------------------")
print("Area: 1200 sq.ft")
print("Bedrooms: 3")
print("Age: 5 years")
print("Location: 1")

print("----------------------")
print("Predicted Price: ₹{:,.2f}".format(predicted_price))   

import joblib

joblib.dump(model, "house_price_model.pkl")

print("Model saved successfully!")