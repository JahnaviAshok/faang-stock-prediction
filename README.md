# FAANG Stock Price Prediction & Correlation Analysis

> Predicting stock prices across Meta, Apple, Amazon, Netflix, and Google using XGBoost and LSTM, with statistical analysis of cross-stock influence and lead-lag relationships.

---

## Project Overview

This project builds an end-to-end machine learning pipeline to:
- **Predict** next-day closing prices for all 5 FAANG stocks
- **Analyze** how one stock's movement statistically influences another
- **Visualize** price trends, volatility, correlations, and model outputs

---

## Results Summary

| Model    | Avg R²  | Avg RMSE |
|----------|---------|----------|
| XGBoost  | ~0.97   | ~4.2 USD |
| LSTM     | ~0.95   | ~5.8 USD |

> Actual results vary per ticker and training run. See `/results` folder for all plots.

---

## Project Structure

```
faang_stock_project/
│
├── data/                        # Auto-generated — downloaded CSVs
├── results/                     # Auto-generated — all output plots
│
├── data_loader.py               # yfinance download & caching
├── feature_engineering.py       # SMA, volatility, RSI, momentum, lag features
├── correlation_analysis.py      # Pearson, rolling corr, lead-lag, Granger causality
├── xgboost_model.py             # XGBoost regressor with GridSearchCV
├── lstm_model.py                # PyTorch 2-layer LSTM
├── visualizations.py            # Price history, returns, volatility, model comparison
├── main.py                      # End-to-end pipeline runner
│
├── requirements.txt
└── README.md
```

---

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/faang-stock-prediction.git
cd faang-stock-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

Or run individual modules:

```bash
python data_loader.py          # Download data only
python correlation_analysis.py # Correlation analysis only
python xgboost_model.py        # XGBoost only
python lstm_model.py           # LSTM only
```

---

## Key Features Engineered

| Feature | Description |
|---|---|
| SMA (5, 10, 20, 50) | Simple moving averages |
| Volatility (5, 10, 20, 50) | Rolling standard deviation |
| Momentum (5, 10, 20, 50) | Percentage change over window |
| RSI-14 | Relative Strength Index |
| Daily Return | Day-over-day % change |
| Lag 1–5 | Previous 5 days' close prices |

---

## Correlation Analysis Methods

- **Pearson Correlation** — static return correlations across all stocks
- **Rolling Correlation** — 30-day sliding window vs AAPL as base
- **Lead-Lag Analysis** — cross-correlation at lags -10 to +10 days
- **Granger Causality** — tests whether one stock's past predicts another's future

---

## Tech Stack

| Category | Tools |
|---|---|
| Data | yfinance, pandas |
| ML | XGBoost, PyTorch, scikit-learn |
| Statistics | SciPy, statsmodels |
| Visualization | Matplotlib, Seaborn |
| Environment | Python 3.10+ |

---

## Author

**Jahnavi Ashok**  
M.S. Data Science — University of Texas at Arlington  
[LinkedIn](https://linkedin.com/in/jahnavi-ashok) | [GitHub](https://github.com/JahnaviAshok)
