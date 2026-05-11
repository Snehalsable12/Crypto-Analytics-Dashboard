# ================================
# CRYPTO ANALYTICS PROJECT (FINAL UPDATED)
# ================================

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ================================
# FETCH DATA
# ================================
def fetch_data():
    data = yf.download("BTC-USD", start="2019-01-01")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data


# ================================
# PREPROCESS
# ================================
def preprocess_data(data):
    data.columns = [col.lower() for col in data.columns]

    data = data[['close', 'high', 'low']].copy()
    data.dropna(inplace=True)

    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"

    data['ma50'] = data['close'].rolling(50).mean()
    data['volatility'] = data['high'] - data['low']

    return data


# ================================
# SAVE CSVs
# ================================
def save_crypto_data(data):
    df = data[['close', 'ma50']].copy().reset_index()

    df.rename(columns={
        'close': 'Close',
        'ma50': 'MA50'
    }, inplace=True)

    df.to_csv("crypto_data.csv", index=False)


def save_full_data():
    data = yf.download("BTC-USD", start="2019-01-01")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [col.lower() for col in data.columns]

    data = data[['open', 'high', 'low', 'close', 'volume']].copy()
    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"

    data['ma50'] = data['close'].rolling(50).mean()
    data['volatility'] = data['high'] - data['low']

    data.reset_index(inplace=True)

    data.rename(columns={
        'open': 'Open',
        'high': 'High',
        'low': 'Low',
        'close': 'Close',
        'volume': 'Volume',
        'ma50': 'MA50',
        'volatility': 'Volatility'
    }, inplace=True)

    data.to_csv("crypto_full.csv", index=False)


# ================================
# GRAPHS
# ================================
def plot_price(data):
    plt.figure(figsize=(10, 5))
    plt.plot(data['close'], color='blue')
    plt.title("Bitcoin Price Trend")
    plt.grid()
    plt.show()


def moving_average_graph(data):
    plt.figure(figsize=(10, 5))
    plt.plot(data['close'], label='Close')
    plt.plot(data['ma50'], label='MA50', color='orange')
    plt.legend()
    plt.title("Moving Average")
    plt.grid()
    plt.show()


# ================================
# ARIMA MODEL
# ================================
def train_arima(series):
    model = ARIMA(series, order=(2, 1, 2))
    model_fit = model.fit()
    return model_fit


def plot_forecast(model, series):
    forecast = model.forecast(steps=30)

    last_date = series.index.max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=30,
        freq='D'
    )

    plt.figure(figsize=(10, 5))
    plt.plot(series.tail(100), label='Actual', color='blue')
    plt.plot(future_dates, forecast, label='Forecast', color='green')

    plt.legend()
    plt.title("ARIMA Forecast - Next 30 Days")
    plt.grid()
    plt.show()


# ================================
# PROPHET MODEL
# ================================
def prophet_model(data):
    df = data[['close']].copy().reset_index()
    df.columns = ['ds', 'y']

    model = Prophet()
    model.fit(df)

    future = model.make_future_dataframe(periods=30)
    forecast = model.predict(future)

    model.plot(forecast)
    plt.title("Prophet Forecast")
    plt.show()


# ================================
# MODEL EVALUATION
# ================================
def evaluate_model(series):
    split = int(len(series) * 0.8)

    train = series[:split]
    test = series[split:]

    model = ARIMA(train, order=(2, 1, 2))
    model_fit = model.fit()

    pred = model_fit.forecast(steps=len(test))

    mae = mean_absolute_error(test, pred)
    rmse = np.sqrt(mean_squared_error(test, pred))

    print("MAE:", mae)
    print("RMSE:", rmse)

    plt.figure(figsize=(5, 3))
    plt.text(0.1, 0.6, f"MAE: {round(mae, 2)}", fontsize=12)
    plt.text(0.1, 0.3, f"RMSE: {round(rmse, 2)}", fontsize=12)
    plt.axis('off')
    plt.title("Model Evaluation")

    plt.savefig("model_evaluation.png")
    plt.show()


# ================================
# FINAL DYNAMIC FORECAST
# ================================
def generate_forecast(data):
    series = data['close'].copy()

    forecast_values = []
    history = series.copy()

    for i in range(30):
        model = ARIMA(history, order=(2, 1, 2))
        model_fit = model.fit()

        pred = model_fit.forecast(steps=1)
        value = float(pred.iloc[0])

        recent_trend = history.tail(5).diff().mean()
        trend_component = recent_trend * 0.2

        noise = np.random.normal(0, value * 0.003)

        value = value + trend_component + noise
        forecast_values.append(value)

        next_date = history.index.max() + pd.Timedelta(days=1)
        history.loc[next_date] = value

    last_historical_date = data.index.max()

    future_dates = pd.date_range(
        start=last_historical_date + pd.Timedelta(days=1),
        periods=30,
        freq='D'
    )

    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'Close': np.nan,
        'MA50': np.nan,
        'Volatility': np.nan,
        'Forecast': forecast_values,
        'Data_Type': 'Forecast'
    })

    hist_df = data.reset_index()

    hist_df.rename(columns={
        'close': 'Close',
        'ma50': 'MA50',
        'volatility': 'Volatility'
    }, inplace=True)

    hist_df['Forecast'] = np.nan
    hist_df['Data_Type'] = 'Historical'

    final_df = pd.concat([hist_df, forecast_df], ignore_index=True)

    final_df['Date'] = pd.to_datetime(final_df['Date'])

    return final_df


def save_csv(df):
    df.to_csv("crypto_forecast.csv", index=False)


# ================================
# MAIN
# ================================
def main():
    data = fetch_data()
    data = preprocess_data(data)

    save_crypto_data(data)
    save_full_data()

    plot_price(data)
    moving_average_graph(data)

    model = train_arima(data['close'])
    plot_forecast(model, data['close'])

    prophet_model(data)

    evaluate_model(data['close'])

    final_df = generate_forecast(data)
    save_csv(final_df)

    print("CSV files generated successfully.")
    print("crypto_data.csv")
    print("crypto_full.csv")
    print("crypto_forecast.csv")
    print("Forecast starts after:", data.index.max().date())


# ================================
if __name__ == "__main__":
    main()
