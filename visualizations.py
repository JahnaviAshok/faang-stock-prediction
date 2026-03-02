"""
visualizations.py
-----------------
Standalone visualization functions for price trends and model comparisons.
Generates publication-quality plots saved to /results.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


# ── 1. Price History ──────────────────────────────────────────────────────────

def plot_price_history(combined_df: pd.DataFrame, save=True):
    """Normalized price history (base=100) for all FAANG stocks."""
    normalized = combined_df.div(combined_df.iloc[0]) * 100

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, col in enumerate(normalized.columns):
        ax.plot(normalized.index, normalized[col],
                label=col, color=PALETTE[i], linewidth=1.8)

    ax.set_title("FAANG Normalized Price History (Base = 100)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Normalized Price")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(); fig.tight_layout()

    if save:
        fig.savefig(f"{RESULTS_DIR}/price_history.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/price_history.png")
    plt.show()


# ── 2. Daily Returns Distribution ────────────────────────────────────────────

def plot_returns_distribution(combined_df: pd.DataFrame, save=True):
    returns = combined_df.pct_change().dropna()
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)

    for ax, (col, color) in zip(axes, zip(returns.columns, PALETTE)):
        ax.hist(returns[col], bins=60, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(returns[col].mean(), color="black", linestyle="--", linewidth=1)
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Daily Return")

    axes[0].set_ylabel("Frequency")
    fig.suptitle("Daily Return Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save:
        fig.savefig(f"{RESULTS_DIR}/returns_distribution.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/returns_distribution.png")
    plt.show()


# ── 3. Volatility Over Time ───────────────────────────────────────────────────

def plot_rolling_volatility(combined_df: pd.DataFrame,
                             window: int = 30, save=True):
    returns  = combined_df.pct_change().dropna()
    vol      = returns.rolling(window).std() * np.sqrt(252)   # annualised

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, col in enumerate(vol.columns):
        ax.plot(vol.index, vol[col], label=col, color=PALETTE[i], linewidth=1.5)

    ax.set_title(f"Rolling {window}-Day Annualised Volatility",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Volatility")
    ax.legend(); fig.tight_layout()

    if save:
        fig.savefig(f"{RESULTS_DIR}/rolling_volatility.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/rolling_volatility.png")
    plt.show()


# ── 4. Model Comparison Bar Chart ────────────────────────────────────────────

def plot_model_comparison(xgb_metrics: dict, lstm_metrics: dict, save=True):
    """Side-by-side RMSE / R² comparison for XGBoost vs LSTM per ticker."""
    tickers = list(xgb_metrics.keys())
    x       = np.arange(len(tickers))
    width   = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # RMSE
    xgb_rmse  = [xgb_metrics[t]["rmse"] for t in tickers]
    lstm_rmse = [lstm_metrics[t]["rmse"] for t in tickers]
    ax1.bar(x - width/2, xgb_rmse,  width, label="XGBoost", color="#1f77b4")
    ax1.bar(x + width/2, lstm_rmse, width, label="LSTM",     color="#ff7f0e")
    ax1.set_xticks(x); ax1.set_xticklabels(tickers)
    ax1.set_title("RMSE by Model & Ticker", fontweight="bold")
    ax1.set_ylabel("RMSE (USD)"); ax1.legend()

    # R²
    xgb_r2  = [xgb_metrics[t]["r2"] for t in tickers]
    lstm_r2 = [lstm_metrics[t]["r2"] for t in tickers]
    ax2.bar(x - width/2, xgb_r2,  width, label="XGBoost", color="#1f77b4")
    ax2.bar(x + width/2, lstm_r2, width, label="LSTM",     color="#ff7f0e")
    ax2.set_xticks(x); ax2.set_xticklabels(tickers)
    ax2.set_title("R² Score by Model & Ticker", fontweight="bold")
    ax2.set_ylabel("R²"); ax2.legend()

    fig.suptitle("XGBoost vs LSTM — Model Performance Comparison",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save:
        fig.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/model_comparison.png")
    plt.show()


if __name__ == "__main__":
    from data_loader import load_combined_data
    combined = load_combined_data()

    print("Generating visualizations...")
    plot_price_history(combined)
    plot_returns_distribution(combined)
    plot_rolling_volatility(combined)
