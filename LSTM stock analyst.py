"""
Stock price forecasting — functional analyst reference implementation.

Three independent forecasting approaches on the same closing-price series:
  1. LSTM        — deep learning sequence model
  2. ARIMA        — classical seasonal time-series model (pmdarima auto_arima)
  3. Monte Carlo  — Geometric Brownian Motion simulation, the standard way
                    analysts do "MCMC-style" stock path simulation

Each function is self-contained: give it price data, get back predictions,
an RMSE, and a plotly figure. Run standalone or import into another script.
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import yfinance as yf
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_price_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download OHLCV data and flatten yfinance's MultiIndex columns."""
    data = yf.download(ticker, start=start, end=end)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if data.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")
    return data


# ---------------------------------------------------------------------------
# 1. LSTM
# ---------------------------------------------------------------------------

def lstm_forecast(ticker: str, data: pd.DataFrame, lookback: int = 60,
                   train_frac: float = 0.8, epochs: int = 20):
    """
    Train an LSTM on the closing price and forecast the held-out test window.

    Returns: (predictions: np.ndarray, actuals: np.ndarray, rmse: float, fig)
    """
    from keras.callbacks import EarlyStopping
    from keras.layers import LSTM, Dense, Dropout
    from keras.models import Sequential

    close = data[['Close']].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(close)

    train_len = int(np.ceil(len(scaled) * train_frac))

    def make_windows(series):
        X, y = [], []
        for i in range(lookback, len(series)):
            X.append(series[i - lookback:i, 0])
            y.append(series[i, 0])
        return np.array(X), np.array(y)

    train_series = scaled[:train_len]
    X_train, y_train = make_windows(train_series)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], 1)),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(25, activation='relu'),
        Dense(1),
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(
        X_train, y_train,
        batch_size=32, epochs=epochs, validation_split=0.1,
        callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
        verbose=1,
    )

    # Test window needs `lookback` extra points before train_len for context
    test_series = scaled[train_len - lookback:]
    X_test, _ = make_windows(test_series)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    actual = close[train_len:]

    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)

    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    print(f"[LSTM] RMSE: {rmse:.4f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=close[:train_len].flatten(), mode='lines',
                              name='train', line=dict(color='#39304A')))
    valid_x = list(range(train_len, train_len + len(actual)))
    fig.add_trace(go.Scatter(x=valid_x, y=actual.flatten(), mode='lines',
                              name='actual', line=dict(color='#A98D75')))
    fig.add_trace(go.Scatter(x=valid_x, y=predictions.flatten(), mode='lines',
                              name='predicted', line=dict(color='#FFAA00')))
    fig.update_layout(title=f'{ticker} — LSTM forecast', plot_bgcolor='#FFFFFF',
                       xaxis_title='Trading day', yaxis_title='Price ($)',
                       xaxis=dict(gridcolor='lightgrey'), yaxis=dict(gridcolor='lightgrey'))

    return predictions.flatten(), actual.flatten(), rmse, fig


# ---------------------------------------------------------------------------
# 2. ARIMA
# ---------------------------------------------------------------------------

def arima_forecast(ticker: str, data: pd.DataFrame, train_frac: float = 0.9,
                    horizon: int = 22):
    """
    Fit a seasonal auto-ARIMA model on the closing price and forecast
    `horizon` steps beyond the training window.

    Returns: (predictions: np.ndarray, actuals: np.ndarray, rmse: float, fig)
    """
    import pmdarima as pm

    close = data['Close']
    train_len = int(len(close) * train_frac)
    train, test = close[:train_len], close[train_len:]

    model = pm.auto_arima(
        train, seasonal=True, m=7,
        start_p=0, start_q=0, max_p=5, max_q=5, max_d=2,
        stepwise=True, suppress_warnings=True, error_action='ignore',
        trace=False,
    )

    n_periods = min(horizon, len(test))
    predictions = np.asarray(model.predict(n_periods=n_periods))
    actual = test.values[:n_periods]

    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    print(f"[ARIMA] order={model.order}, seasonal_order={model.seasonal_order}, RMSE: {rmse:.4f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=train.values, mode='lines', name='train',
                              line=dict(color='#39304A')))
    test_x = list(range(train_len, train_len + n_periods))
    fig.add_trace(go.Scatter(x=test_x, y=actual, mode='lines', name='actual',
                              line=dict(color='#A98D75')))
    fig.add_trace(go.Scatter(x=test_x, y=predictions, mode='lines', name='predicted',
                              line=dict(color='#FFAA00')))
    fig.update_layout(title=f'{ticker} — ARIMA forecast', plot_bgcolor='#FFFFFF',
                       xaxis_title='Trading day', yaxis_title='Price ($)',
                       xaxis=dict(gridcolor='lightgrey'), yaxis=dict(gridcolor='lightgrey'))

    return predictions, actual, rmse, fig


# ---------------------------------------------------------------------------
# 3. Monte Carlo (Geometric Brownian Motion)
# ---------------------------------------------------------------------------

def monte_carlo_forecast(ticker: str, data: pd.DataFrame, horizon: int = 22,
                          n_simulations: int = 5000, train_frac: float = 0.9,
                          seed: int = 42):
    """
    Simulate `n_simulations` future price paths using Geometric Brownian
    Motion, with drift (mu) and volatility (sigma) estimated from the
    training window's historical daily log returns. The mean path across
    simulations is used as the point forecast.

    Returns: (predictions: np.ndarray, actuals: np.ndarray, rmse: float, fig)
    """
    rng = np.random.default_rng(seed)

    close = data['Close']
    train_len = int(len(close) * train_frac)
    train, test = close[:train_len], close[train_len:]
    n_periods = min(horizon, len(test))

    log_returns = np.log(train / train.shift(1)).dropna()
    mu = log_returns.mean()
    sigma = log_returns.std()

    last_price = train.iloc[-1]
    dt = 1  # one trading day per step

    # Simulate all paths at once: shape (n_simulations, n_periods)
    shocks = rng.normal(
        loc=(mu - 0.5 * sigma ** 2) * dt,
        scale=sigma * math.sqrt(dt),
        size=(n_simulations, n_periods),
    )
    log_paths = np.cumsum(shocks, axis=1)
    price_paths = last_price * np.exp(log_paths)

    predictions = price_paths.mean(axis=0)
    lower_ci = np.percentile(price_paths, 5, axis=0)
    upper_ci = np.percentile(price_paths, 95, axis=0)
    actual = test.values[:n_periods]

    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    print(f"[Monte Carlo] mu={mu:.5f}, sigma={sigma:.5f}, RMSE: {rmse:.4f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=train.values, mode='lines', name='train',
                              line=dict(color='#39304A')))
    test_x = list(range(train_len, train_len + n_periods))
    fig.add_trace(go.Scatter(x=test_x, y=actual, mode='lines', name='actual',
                              line=dict(color='#A98D75')))
    fig.add_trace(go.Scatter(x=test_x, y=predictions, mode='lines', name='mean simulated path',
                              line=dict(color='#FFAA00')))
    fig.add_trace(go.Scatter(x=test_x + test_x[::-1], y=list(upper_ci) + list(lower_ci[::-1]),
                              fill='toself', fillcolor='rgba(255,170,0,0.15)',
                              line=dict(color='rgba(255,255,255,0)'), name='90% CI',
                              showlegend=True))
    fig.update_layout(title=f'{ticker} — Monte Carlo (GBM) forecast', plot_bgcolor='#FFFFFF',
                       xaxis_title='Trading day', yaxis_title='Price ($)',
                       xaxis=dict(gridcolor='lightgrey'), yaxis=dict(gridcolor='lightgrey'))

    return predictions, actual, rmse, fig


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare_rmse(results: dict) -> go.Figure:
    """results: {'LSTM': rmse, 'ARIMA': rmse, 'Monte Carlo': rmse}"""
    fig = go.Figure(data=[go.Bar(
        x=list(results.keys()), y=list(results.values()),
        marker_color='#FFAA00', marker_line_color='#39304A', marker_line_width=1.5,
    )])
    fig.update_layout(title='Forecast RMSE by method', plot_bgcolor='#FFFFFF',
                       xaxis=dict(gridcolor='lightgrey'), yaxis=dict(gridcolor='lightgrey'))
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    TICKER = 'AMD'
    START, END = '2007-03-26', '2026-08-07'

    data = load_price_history(TICKER, START, END)
    print(data.head())

    lstm_preds, lstm_actual, lstm_rmse, lstm_fig = lstm_forecast(TICKER, data)
    lstm_fig.show()

    arima_preds, arima_actual, arima_rmse, arima_fig = arima_forecast(TICKER, data)
    arima_fig.show()

    mc_preds, mc_actual, mc_rmse, mc_fig = monte_carlo_forecast(TICKER, data)
    mc_fig.show()

    compare_rmse({'LSTM': lstm_rmse, 'ARIMA': arima_rmse, 'Monte Carlo': mc_rmse}).show()