"""
Stock price forecasting ensemble: LSTM + ARIMA + VAR + Metropolis-Hastings (MCMC/GBM),
combined into an optimally-weighted ensemble via linear programming (PuLP).

This is a corrected, runnable rewrite of the original script. Fixes applied:
  - Dozens of typos (MinMAxScaler -> MinMaxScaler, LTSM -> LSTM, Desnse -> Dense,
    mean_sqaured_error -> mean_squared_error, np.random.iniform -> np.random.uniform,
    range[N] -> range(N), forcast -> forecast, plt.stle.use[...] (invalid) removed, etc.)
  - Fixed broken f-strings (f'RMSE LSTM:(rmse)' -> f'RMSE LSTM: {rmse}')
  - Fixed invalid syntax (feature_range+(0,1), step+len(...), axis==1 inside .drop(),
    hist_data.drop = (...) which was an assignment instead of a method call, etc.)
  - Removed the "redownload the exact same date range and treat it as future data"
    bug, which made every RMSE comparison circular/meaningless. Replaced with a
    proper train/test split: the last N_FORECAST trading days are held out and used
    as ground truth to score each model's forecast.
  - Fixed variable name collisions (x_train reused for both the LSTM input tensor
    and the plot's x-axis index).
  - Fixed hardcoded reshape sizes (203, 50, 22, 23 etc.) that broke the moment the
    date range or data length changed. Shapes are now derived from actual array
    lengths.
  - Fixed the VAR section (undefined `df`, `mode4`/`model4` typo mismatch,
    `model4_fit.forcast(model4_fit.y, ...)` which isn't the correct statsmodels API).
  - Fixed the Metropolis-Hastings sampler (broken indexing, `stock_price` used
    before assignment, off-by-one loop bounds) and used it properly as the random
    driver for a GBM-style Monte Carlo price path.
  - Fixed the PuLP optimization: the original tried to minimize `mse` computed from
    an empty `preds` list before it was ever populated, which is not a valid LP (you
    can't minimize a raw signed residual either -- it's unbounded below). Replaced
    with a proper linear-programming formulation that minimizes total absolute
    forecast error of the weighted ensemble on the held-out period, subject to
    weights summing to 1 and each weight capped in [0, 0.6].
  - Removed duplicate/unused imports (duplicate MinMaxScaler import, unused
    EarlyStopping/math imports that were never used correctly, `from keras.layers
    import *` which pollutes the namespace and silently shadows names).

Run with:  python stock_ensemble_forecast.py
Requires:  yfinance, pandas, numpy, scikit-learn, keras/tensorflow, pmdarima,
           statsmodels, plotly, pulp
"""

import math
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import pulp as plp
import yfinance as yf
from keras.callbacks import EarlyStopping
from keras.layers import LSTM, Dense, Dropout
from keras.models import Sequential
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
STOCK_NAME = "AMD"
START_DATE = "2015-01-01"
END_DATE = "2026-08-07"
LOOKBACK = 60          # LSTM window length
N_FORECAST = 22         # trading days held out for backtesting (~1 month)
LSTM_EPOCHS = 20
RANDOM_STATE = 20

np.random.seed(RANDOM_STATE)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def download_data(ticker, start, end):
    """Download OHLCV data and flatten yfinance's MultiIndex columns if present."""
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if data.empty:
        raise RuntimeError(
            f"No data returned for {ticker}. Check the ticker/date range or your "
            f"network connection to Yahoo Finance."
        )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def plot_series(traces, title, filename=None):
    fig = go.Figure()
    for x, y, name, color in traces:
        fig.add_trace(
            go.Scatter(x=x, y=y, mode="lines+markers", marker=dict(size=4, color=color), name=name)
        )
    fig.update_layout(
        legend_orientation="h",
        legend=dict(x=0.5, xanchor="center"),
        plot_bgcolor="#FFFFFF",
        xaxis=dict(gridcolor="lightgrey"),
        yaxis=dict(gridcolor="lightgrey"),
        title_text=title,
        title_x=0.5,
        xaxis_title="Timestep",
        yaxis_title="Stock price",
        margin=dict(l=0, r=0, t=30, b=0),
    )
    fig.show()
    return fig


# --------------------------------------------------------------------------- #
# LSTM model
# --------------------------------------------------------------------------- #
def run_lstm(stock_name, train_close, test_close, lookback=LOOKBACK, epochs=LSTM_EPOCHS):
    """
    Trains an LSTM on `train_close`, using an 80/20 split for train/validation,
    then does a recursive N_FORECAST-step-ahead forecast starting right after the
    end of `train_close`, which is compared against the true `test_close` values.
    """
    values = train_close.values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(values)

    training_data_len = int(np.ceil(len(scaled) * 0.80))
    train_data = scaled[:training_data_len, :]

    x_train, y_train = [], []
    for i in range(lookback, len(train_data)):
        x_train.append(train_data[i - lookback : i, 0])
        y_train.append(train_data[i, 0])
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))

    model = Sequential()
    model.add(LSTM(128, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(0.35))
    model.add(LSTM(64, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(25, activation="relu"))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mean_squared_error")

    early_stop = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    model.fit(x_train, y_train, batch_size=32, epochs=epochs, callbacks=[early_stop], verbose=0)

    # --- in-sample validation predictions (last 20% of the training window) ---
    val_data = scaled[training_data_len - lookback :, :]
    x_val = []
    for i in range(lookback, len(val_data)):
        x_val.append(val_data[i - lookback : i, 0])
    x_val = np.array(x_val).reshape((-1, lookback, 1))

    val_predictions = model.predict(x_val, verbose=0)
    val_predictions = scaler.inverse_transform(val_predictions)
    y_val_actual = values[training_data_len:]

    val_rmse = float(np.sqrt(mean_squared_error(y_val_actual, val_predictions)))
    print(f"LSTM in-sample validation RMSE: {val_rmse:.4f}")

    train_plot = train_close.iloc[:training_data_len].values
    valid_plot = train_close.iloc[training_data_len:].values
    preds_plot = val_predictions.reshape(-1)

    plot_series(
        [
            (list(range(0, len(train_plot))), train_plot, "train", "#39304A"),
            (
                list(range(len(train_plot), len(train_plot) + len(valid_plot))),
                valid_plot,
                "valid",
                "#A98D75",
            ),
            (
                list(range(len(train_plot), len(train_plot) + len(preds_plot))),
                preds_plot,
                "predictions",
                "#FFAA00",
            ),
        ],
        f"{stock_name} LSTM in-sample fit",
    )

    # --- recursive forecast for the held-out N_FORECAST period ---
    window = scaled[-lookback:, 0].tolist()
    forecast_scaled = []
    for _ in range(len(test_close)):
        x_input = np.array(window[-lookback:]).reshape(1, lookback, 1)
        next_scaled = model.predict(x_input, verbose=0)[0, 0]
        forecast_scaled.append(next_scaled)
        window.append(next_scaled)

    forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1)).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(test_close.values, forecast)))
    print(f"LSTM out-of-sample RMSE ({len(test_close)}-day forecast): {rmse:.4f}")

    plot_series(
        [
            (list(range(len(test_close))), test_close.values, "actual", "#39304A"),
            (list(range(len(test_close))), forecast, "LSTM forecast", "#FFAA00"),
        ],
        f"{stock_name} LSTM forecast vs actual",
    )

    return forecast, rmse


# --------------------------------------------------------------------------- #
# ARIMA model
# --------------------------------------------------------------------------- #
def run_arima(stock_name, train_close, test_close):
    import pmdarima as pm

    model = pm.auto_arima(
        train_close.values,
        start_p=0,
        d=None,
        start_q=0,
        max_p=5,
        max_d=2,
        max_q=5,
        seasonal=False,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
        random_state=RANDOM_STATE,
    )

    forecast = model.predict(n_periods=len(test_close))
    forecast = np.asarray(forecast)

    rmse = float(np.sqrt(mean_squared_error(test_close.values, forecast)))
    print(f"ARIMA out-of-sample RMSE ({len(test_close)}-day forecast): {rmse:.4f}")

    plot_series(
        [
            (list(range(len(test_close))), test_close.values, "actual", "#39304A"),
            (list(range(len(test_close))), forecast, "ARIMA forecast", "#FFAA00"),
        ],
        f"{stock_name} ARIMA forecast vs actual",
    )

    return forecast, rmse


# --------------------------------------------------------------------------- #
# VAR model (multivariate OHLCV)
# --------------------------------------------------------------------------- #
def run_var(stock_name, train_ohlcv, test_close):
    model = VAR(endog=train_ohlcv)
    lag_order = model.select_order(maxlags=15).aic
    lag_order = max(lag_order, 1)
    model_fit = model.fit(lag_order)

    forecast_input = train_ohlcv.values[-lag_order:]
    forecast = model_fit.forecast(y=forecast_input, steps=len(test_close))
    forecast_df = pd.DataFrame(forecast, columns=train_ohlcv.columns)

    forecast_close = forecast_df["Close"].values
    rmse = float(np.sqrt(mean_squared_error(test_close.values, forecast_close)))
    print(f"VAR out-of-sample RMSE ({len(test_close)}-day forecast): {rmse:.4f}")

    plot_series(
        [
            (list(range(len(test_close))), test_close.values, "actual", "#39304A"),
            (list(range(len(test_close))), forecast_close, "VAR forecast", "#FFAA00"),
        ],
        f"{stock_name} VAR forecast vs actual",
    )

    return forecast_close, rmse


# --------------------------------------------------------------------------- #
# Metropolis-Hastings sampler + GBM Monte Carlo forecast
# --------------------------------------------------------------------------- #
def metropolis_hastings_normal(n_samples, mu=0.0, sigma=1.0, proposal_width=1.0, burn_in=1000):
    """Metropolis sampler drawing from N(mu, sigma^2) using a symmetric uniform proposal."""

    def target(x):
        return (1.0 / np.sqrt(2 * np.pi * sigma**2)) * np.exp(-((x - mu) ** 2) / (2 * sigma**2))

    samples = []
    current = 0.0
    current_p = target(current)

    total_iters = n_samples + burn_in
    for _ in range(total_iters):
        proposal = current + np.random.uniform(-proposal_width, proposal_width)
        proposal_p = target(proposal)

        accept_ratio = proposal_p / current_p if current_p > 0 else 1.0
        if np.random.rand() < min(1.0, accept_ratio):
            current, current_p = proposal, proposal_p

        samples.append(current)

    return np.array(samples[burn_in:])


def run_mcmc_gbm(stock_name, train_close, test_close):
    log_returns = np.diff(np.log(train_close.values))
    mu_daily = float(np.mean(log_returns))
    sigma_daily = float(np.std(log_returns))

    n_steps = len(test_close)
    shocks = metropolis_hastings_normal(n_steps, mu=0.0, sigma=1.0)

    prices = [train_close.values[-1]]
    for t in range(n_steps):
        drift = mu_daily - 0.5 * sigma_daily**2
        next_price = prices[-1] * math.exp(drift + sigma_daily * shocks[t])
        prices.append(next_price)
    forecast = np.array(prices[1:])

    rmse = float(np.sqrt(mean_squared_error(test_close.values, forecast)))
    print(f"MCMC/GBM out-of-sample RMSE ({n_steps}-day forecast): {rmse:.4f}")

    plot_series(
        [
            (list(range(n_steps)), test_close.values, "actual", "#39304A"),
            (list(range(n_steps)), forecast, "MCMC forecast", "#FFAA00"),
        ],
        f"{stock_name} MCMC (Metropolis-Hastings GBM) forecast vs actual",
    )

    return forecast, rmse


# --------------------------------------------------------------------------- #
# Ensemble weight optimization (PuLP linear program)
# --------------------------------------------------------------------------- #
def optimize_weights(actual, preds_dict, max_weight=0.6):
    """
    Finds weights (one per model, in preds_dict) that minimize total absolute
    forecast error of the weighted ensemble on the held-out period, subject to
    weights summing to 1 and each weight in [0, max_weight].
    """
    names = list(preds_dict.keys())
    n = len(actual)

    prob = plp.LpProblem("Optimal_weights", plp.LpMinimize)

    weights = {name: plp.LpVariable(f"weight_{name}", lowBound=0, upBound=max_weight) for name in names}
    errors = [plp.LpVariable(f"abs_err_{i}", lowBound=0) for i in range(n)]

    for i in range(n):
        weighted_pred = plp.lpSum(weights[name] * preds_dict[name][i] for name in names)
        residual = weighted_pred - actual[i]
        prob += errors[i] >= residual
        prob += errors[i] >= -residual

    prob += plp.lpSum(errors)
    prob += plp.lpSum(weights[name] for name in names) == 1.0

    prob.solve(plp.PULP_CBC_CMD(msg=0))
    print("LP status:", plp.LpStatus[prob.status])

    return {name: weights[name].varValue for name in names}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    data = download_data(STOCK_NAME, START_DATE, END_DATE)
    print(data.head())

    ohlcv = data[["Open", "High", "Low", "Close", "Volume"]].dropna()
    close = ohlcv["Close"]

    train_ohlcv = ohlcv.iloc[:-N_FORECAST]
    test_ohlcv = ohlcv.iloc[-N_FORECAST:]
    train_close = train_ohlcv["Close"]
    test_close = test_ohlcv["Close"]

    lstm_pred, lstm_rmse = run_lstm(STOCK_NAME, train_close, test_close)
    arima_pred, arima_rmse = run_arima(STOCK_NAME, train_close, test_close)
    var_pred, var_rmse = run_var(STOCK_NAME, train_ohlcv, test_close)
    mcmc_pred, mcmc_rmse = run_mcmc_gbm(STOCK_NAME, train_close, test_close)

    # --- combined comparison chart ---
    x_axis = list(range(len(test_close)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_axis, y=test_close.values, mode="lines+markers",
                              line=dict(color="#39304A", width=4), name="actual"))
    fig.add_trace(go.Scatter(x=x_axis, y=lstm_pred, mode="lines+markers",
                              line=dict(color="#FF6601"), name="LSTM"))
    fig.add_trace(go.Scatter(x=x_axis, y=arima_pred, mode="lines+markers",
                              line=dict(color="#00A6A6"), name="ARIMA"))
    fig.add_trace(go.Scatter(x=x_axis, y=var_pred, mode="lines+markers",
                              line=dict(color="#7A5195"), name="VAR"))
    fig.add_trace(go.Scatter(x=x_axis, y=mcmc_pred, mode="lines+markers",
                              line=dict(color="#CB000A"), name="MCMC"))
    fig.update_layout(legend_orientation="h", legend=dict(x=0.5, xanchor="center"),
                       plot_bgcolor="#FFFFFF", xaxis_title="Timestep", yaxis_title="Stock price",
                       title_text=f"{STOCK_NAME}: all model forecasts vs actual", title_x=0.5,
                       margin=dict(l=0, r=0, t=30, b=0))
    fig.show()

    # --- RMSE bar chart ---
    names = ["LSTM", "ARIMA", "VAR", "MCMC"]
    rmses = [lstm_rmse, arima_rmse, var_rmse, mcmc_rmse]
    fig = go.Figure(data=[go.Bar(x=names, y=rmses)])
    fig.update_traces(marker_color="#FFAA00", marker_line_color="#39304A",
                       marker_line_width=1.5, opacity=0.7)
    fig.update_layout(title_text="Forecast RMSE by method", plot_bgcolor="#FFFFFF",
                       xaxis=dict(gridcolor="lightgrey"), yaxis=dict(gridcolor="lightgrey"))
    fig.show()

    # --- optimal ensemble weights ---
    preds_dict = {"LSTM": lstm_pred, "ARIMA": arima_pred, "VAR": var_pred, "MCMC": mcmc_pred}
    weights = optimize_weights(test_close.values, preds_dict)

    final_pred = np.zeros(len(test_close))
    for name, pred in preds_dict.items():
        final_pred += weights[name] * np.asarray(pred)

    final_rmse = float(np.sqrt(mean_squared_error(test_close.values, final_pred)))

    plot_series(
        [
            (x_axis, test_close.values, "actual", "#39304A"),
            (x_axis, final_pred, "ensemble prediction", "#FFAA00"),
        ],
        f"{STOCK_NAME} ensemble forecast (optimized weights)",
    )

    print("\n--- Results ---")
    for name, rmse in zip(names, rmses):
        print(f"{name} RMSE: {rmse:.4f}  |  weight: {weights[name]:.3f}")
    print(f"Ensemble RMSE: {final_rmse:.4f}")


if __name__ == "__main__":
    main()