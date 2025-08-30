import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_days = 365
dates = pd.date_range(start='2022-01-01', periods=num_days)
sales = 100 + 50 * np.sin(2 * np.pi * np.arange(num_days) / 30) + 20 * np.random.randn(num_days) # Seasonal trend + noise
sales = np.maximum(0, sales) # Ensure no negative sales
df = pd.DataFrame({'Date': dates, 'Sales': sales})
# --- 2. Data Preprocessing and Feature Engineering ---
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['DayofWeek'] = df['Date'].dt.dayofweek #0=Monday, 6=Sunday
# --- 3. Time Series Analysis and Forecasting ---
# Prepare data for forecasting (using ARIMA for demonstration)
sales_ts = df['Sales']
model = sm.tsa.ARIMA(sales_ts, order=(5,1,0)) # Example ARIMA order, needs tuning
model_fit = model.fit()
# Forecast future sales (e.g., next 30 days)
forecast_steps = 30
forecast = model_fit.predict(start=len(sales_ts), end=len(sales_ts) + forecast_steps -1)
# --- 4. Visualization ---
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Sales'], label='Actual Sales')
plt.plot(pd.date_range(start=df['Date'].max() + pd.Timedelta(days=1), periods=forecast_steps), forecast, label='Forecasted Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales Forecast')
plt.legend()
plt.grid(True)
plt.tight_layout()
output_filename = 'sales_forecast.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
# --- 5. Accuracy Assessment (Illustrative) ---
# In a real-world scenario, you'd compare the forecast to actual sales data
#  (which we don't have here, since we generated synthetic data).
# This section provides a placeholder for accuracy metrics.
#Example:  Calculate RMSE (Root Mean Squared Error)  -  requires actual future data for comparison.
# from sklearn.metrics import mean_squared_error
# rmse = np.sqrt(mean_squared_error(actual_future_sales, forecast)) # Replace actual_future_sales with real data.
# print(f"RMSE: {rmse}")
#Note:  Achieving 90% accuracy in sales forecasting is very ambitious and depends heavily on data quality and model selection.  This example uses a simple ARIMA model for demonstration.  More sophisticated models (e.g., Prophet, LSTM) and feature engineering may be needed for better accuracy.