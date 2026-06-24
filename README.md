# Cryptocurrency Price Prediction (BTC-USD) with AutoTS

A time-series forecasting project that predicts Bitcoin's closing price using [AutoTS](https://github.com/winedarksea/AutoTS), an automated time-series modeling library that searches across dozens of forecasting models and ensembles to find the best fit for the data.

## Overview

This notebook pulls ~2 years of daily BTC-USD price history, visualizes it, and forecasts the next 30 days of closing prices — without manually picking a single forecasting algorithm. Instead, AutoTS evaluates many candidate models (ETS, GLM, GLS, FFT, DatepartRegression, SectionalMotif, and more) across multiple validation splits and automatically builds a weighted ensemble of the top performers.

## What it does

1. **Fetches data** — Downloads daily BTC-USD OHLCV (Open, High, Low, Close, Volume) data for the trailing ~770 days using `yfinance`.
2. **Cleans and structures the data** — Flattens the multi-index columns returned by yfinance and reshapes the dataframe into a clean `Date, Open, High, Low, Close, Volume` format.
3. **Visualizes price action** — Plots an interactive candlestick chart using `Plotly` to inspect Bitcoin's price trend over the period.
4. **Checks data quality** — Verifies there are no missing values in the OHLC columns and inspects feature correlation with the `Close` price.
5. **Forecasts with AutoTS** — Runs `AutoTS` with a 30-day forecast horizon and simple ensembling enabled. AutoTS automatically:
   - Tests dozens of statistical and ML-based forecasting models across multiple generations of evolutionary search
   - Validates each candidate across 3 validation rounds to avoid overfitting to one time window
   - Selects and blends the best-performing models into a final ensemble
6. **Outputs the forecast** — Prints the predicted closing price for each of the next 30 days.

## Tech Stack

| Tool | Purpose |
|---|---|
| `yfinance` | Fetching historical BTC-USD market data |
| `pandas` | Data cleaning and manipulation |
| `plotly` | Interactive candlestick visualization |
| `autots` | Automated model search, validation, and ensembling for forecasting |

## Why AutoTS instead of a single model?

Rather than committing to one model (e.g., ARIMA or LSTM) upfront, AutoTS treats model selection itself as a search problem. It trains a wide variety of model families, scores them with SMAPE (Symmetric Mean Absolute Percentage Error) on held-out validation windows, and automatically builds an ensemble from the strongest performers — which tends to be more robust on noisy, volatile series like crypto prices than relying on a single hand-picked model.

## How to run

```bash
pip install yfinance pandas plotly autots
```

Then run the notebook cells top to bottom. The forecast horizon, lookback window, and ticker symbol can be adjusted via:

```python
forecast_length = 30        # days to forecast
start_date = ...            # lookback window (currently ~770 days)
data = yf.download("BTC-USD", ...)  # change ticker for other assets
```

## Notes & Limitations

- This is an exploratory/educational forecasting exercise, **not financial advice**. Cryptocurrency prices are highly volatile and influenced by factors (news, sentiment, macro events) that a pure price-history model cannot capture.
- AutoTS's internal model search produces a large volume of training/validation logs (model fitting attempts, convergence warnings, etc.) — this is expected and doesn't indicate notebook errors.
- The forecast is univariate (Close price only); incorporating Volume or external regressors could improve results in a future iteration.

## Possible Next Steps

- Backtest the forecast against actual realized prices to evaluate real-world accuracy
- Extend to multivariate forecasting using Volume or on-chain metrics as regressors
- Compare AutoTS's ensemble against a dedicated deep learning baseline (e.g., LSTM) on the same data
- Deploy as an interactive Streamlit dashboard for live forecasting
