"""
main.py
-------
End-to-end pipeline for FAANG Stock Price Prediction & Correlation Analysis.

Run:
    python main.py

Steps:
    1. Download / load data
    2. Feature engineering
    3. Correlation analysis
    4. XGBoost training & evaluation
    5. LSTM training & evaluation
    6. Model comparison visualizations
"""

import pandas as pd
from data_loader         import load_combined_data
from feature_engineering import build_features_all
from correlation_analysis import (compute_returns, plot_correlation_heatmap,
                                   plot_rolling_correlation, lead_lag_analysis,
                                   granger_causality_matrix)
from xgboost_model       import train_xgboost
from lstm_model          import train_lstm
from visualizations      import (plot_price_history, plot_returns_distribution,
                                  plot_rolling_volatility, plot_model_comparison)

TICKERS = ["AAPL", "GOOGL", "AMZN", "META", "NFLX"]


def main():
    print("=" * 60)
    print("  FAANG Stock Prediction & Correlation Analysis")
    print("=" * 60)

    # ── Step 1: Data ─────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    combined = load_combined_data()
    print(f"  Shape: {combined.shape}  |  "
          f"Date range: {combined.index[0].date()} → {combined.index[-1].date()}")

    # ── Step 2: Features ─────────────────────────────────────────
    print("\n[2/6] Engineering features...")
    features = build_features_all(combined)

    # ── Step 3: Correlation Analysis ─────────────────────────────
    print("\n[3/6] Running correlation analysis...")
    returns = compute_returns(combined)
    plot_correlation_heatmap(returns)
    plot_rolling_correlation(returns, base="AAPL")
    lead_lag_analysis(returns, "AAPL", "GOOGL")
    granger_causality_matrix(returns)

    # ── Step 4: XGBoost ──────────────────────────────────────────
    print("\n[4/6] Training XGBoost models...")
    xgb_metrics = {}
    for ticker in TICKERS:
        _, metrics = train_xgboost(features[ticker], ticker)
        xgb_metrics[ticker] = metrics

    # ── Step 5: LSTM ─────────────────────────────────────────────
    print("\n[5/6] Training LSTM models...")
    lstm_metrics = {}
    for ticker in TICKERS:
        _, metrics = train_lstm(combined[ticker], ticker)
        lstm_metrics[ticker] = metrics

    # ── Step 6: Summary ──────────────────────────────────────────
    print("\n[6/6] Generating summary visualizations...")
    plot_price_history(combined)
    plot_returns_distribution(combined)
    plot_rolling_volatility(combined)
    plot_model_comparison(xgb_metrics, lstm_metrics)

    print("\n" + "=" * 60)
    print("  XGBoost Results")
    print("=" * 60)
    print(pd.DataFrame(xgb_metrics).T.round(4).to_string())

    print("\n" + "=" * 60)
    print("  LSTM Results")
    print("=" * 60)
    print(pd.DataFrame(lstm_metrics).T.round(4).to_string())

    print("\nAll results saved to /results folder.")
    print("Done!")


if __name__ == "__main__":
    main()
