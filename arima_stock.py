import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# Step 1: Download Data
data = yf.download("AAPL", period="5y", auto_adjust=True)

if data.empty:
    print("Download failed")
    exit()

df = data[['Close']]
df = df.asfreq('B')
df = df.ffill()

# Step 2: Plot Original Series
plt.figure(figsize=(10,5))
plt.plot(df['Close'])
plt.title("Apple Stock Price")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# Step 3: ADF Test
result = adfuller(df['Close'])
print("Original Series p-value:", result[1])

# Step 4: Differencing
df['Diff'] = df['Close'].diff()
df = df.dropna()

plt.figure(figsize=(10,5))
plt.plot(df['Diff'])
plt.title("Differenced Series")
plt.show()

# ADF after differencing
result = adfuller(df['Diff'])
print("Differenced Series p-value:", result[1])

# Step 5: ACF and PACF
plot_acf(df['Diff'])
plot_pacf(df['Diff'])
plt.show()

# Step 6: ARIMA Model
model = ARIMA(df['Close'], order=(1,1,1))
model_fit = model.fit()

print(model_fit.summary())

# Step 7: Forecast
forecast = model_fit.forecast(steps=30)

plt.figure(figsize=(10,5))
plt.plot(df['Close'], label='Actual')
plt.plot(range(len(df), len(df)+30), forecast, label='Forecast', color='red')
plt.legend()
plt.title("ARIMA Forecast")
plt.show()

# Step 8: RMSE
pred = model_fit.predict(start=len(df)-100, end=len(df)-1)
actual = df['Close'].iloc[-100:]

rmse = np.sqrt(mean_squared_error(actual, pred))
print("RMSE:", rmse)
plt.savefig("stock_price.png")