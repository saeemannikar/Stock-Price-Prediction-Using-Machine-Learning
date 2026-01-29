# StockPricePredictor.py
# Predictive Stock Price Modeling using ML

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------
# Step 1: Fetch historical stock data
# ------------------------------
ticker = 'AAPL'  # You can change to any stock
start_date = '2023-01-01'
end_date = '2025-12-01'

data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

# ------------------------------
# Step 2: Feature Engineering
# ------------------------------
data['Return'] = data['Close'].pct_change()
data['MA5'] = data['Close'].rolling(window=5).mean()
data['MA10'] = data['Close'].rolling(window=10).mean()
data['MA20'] = data['Close'].rolling(window=20).mean()
data['STD5'] = data['Close'].rolling(window=5).std()
data['STD10'] = data['Close'].rolling(window=10).std()
data['Prev_Close'] = data['Close'].shift(1)
data = data.dropna()

# Features and target
features = ['Return', 'MA5', 'MA10', 'MA20', 'STD5', 'STD10', 'Prev_Close']
X = data[features]
y = data['Close']

# ------------------------------
# Step 3: Train/Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ------------------------------
# Step 4: Train Models
# ------------------------------
# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# ------------------------------
# Step 5: Evaluate Performance
# ------------------------------
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R^2: {r2:.2f}")
    print("----------------------------")

evaluate_model(y_test, lr_pred, "Linear Regression")
evaluate_model(y_test, rf_pred, "Random Forest")

# ------------------------------
# Step 6: Plot Predictions vs Actual
# ------------------------------
plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test.values, label='Actual', color='blue')
plt.plot(y_test.index, lr_pred, label='Linear Regression', color='orange')
plt.plot(y_test.index, rf_pred, label='Random Forest', color='green')
plt.title(f'{ticker} Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.savefig('StockPricePrediction.png', dpi=300)
plt.show()

# ------------------------------
# Step 7: Save predictions to CSV
# ------------------------------
pred_df = pd.DataFrame({
    'Date': y_test.index,
    'Actual': y_test.values,
    'LinearRegression': lr_pred,
    'RandomForest': rf_pred
})
pred_df.to_csv('StockPricePredictions.csv', index=False)
