"""
correlation_analysis.py
------------------------
Analyzes inter-stock relationships:
  - Pearson correlation of daily returns
  - Rolling correlation over time
  - Lead-lag cross-correlation
  - Granger causality test
  - Heatmap & cross-correlation plots
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import grangercausalitytests
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── 1. Daily Returns ──────────────────────────────────────────────────────────

def compute_returns(combined_df: pd.DataFrame) -> pd.DataFrame:
    return combined_df.pct_change().dropna()


# ── 2. Pearson Correlation Heatmap ───────────────────────────────────────────

def plot_correlation_heatmap(returns_df: pd.DataFrame, save=True):
    corr = returns_df.corr()
    plt.figure(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("FAANG Stock Return Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/correlation_heatmap.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/correlation_heatmap.png")
    plt.show()
    return corr


# ── 3. Rolling Correlation ────────────────────────────────────────────────────

def plot_rolling_correlation(returns_df: pd.DataFrame,
                              base="AAPL", window=30, save=True):
    """Plot rolling 30-day correlation of all stocks against `base`."""
    others = [t for t in returns_df.columns if t != base]
    rolling_corr = returns_df[others].apply(
        lambda col: col.rolling(window).corr(returns_df[base])
    )

    plt.figure(figsize=(12, 5))
    for col in rolling_corr.columns:
        plt.plot(rolling_corr.index, rolling_corr[col], label=col)
    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.title(f"Rolling {window}-Day Correlation vs {base}", fontsize=14, fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Pearson Correlation")
    plt.legend()
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/rolling_correlation_{base}.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/rolling_correlation_{base}.png")
    plt.show()


# ── 4. Lead-Lag Cross-Correlation ────────────────────────────────────────────

def lead_lag_analysis(returns_df: pd.DataFrame,
                       stock_a="AAPL", stock_b="GOOGL",
                       max_lag=10, save=True):
    """
    Compute cross-correlation between stock_a and stock_b at various lags.
    Positive lag → stock_a leads stock_b.
    """
    lags, corrs = [], []
    a = returns_df[stock_a].values
    b = returns_df[stock_b].values

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            r, _ = pearsonr(a[:lag], b[-lag:])
        elif lag > 0:
            r, _ = pearsonr(a[lag:], b[:-lag])
        else:
            r, _ = pearsonr(a, b)
        lags.append(lag)
        corrs.append(r)

    results = pd.DataFrame({"lag": lags, "correlation": corrs})

    plt.figure(figsize=(10, 4))
    plt.bar(results["lag"], results["correlation"], color="steelblue", edgecolor="white")
    plt.axvline(0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Lag (days)  [+ = A leads B]")
    plt.ylabel("Pearson Correlation")
    plt.title(f"Lead-Lag Cross-Correlation: {stock_a} vs {stock_b}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/lead_lag_{stock_a}_{stock_b}.png", dpi=150)
        print(f"  Saved → {RESULTS_DIR}/lead_lag_{stock_a}_{stock_b}.png")
    plt.show()
    return results


# ── 5. Granger Causality ──────────────────────────────────────────────────────

def granger_causality_matrix(returns_df: pd.DataFrame, max_lag=5):
    """
    Test whether each stock Granger-causes every other stock.
    Returns a DataFrame of p-values (lag=1).
    """
    tickers = returns_df.columns.tolist()
    pvals = pd.DataFrame(index=tickers, columns=tickers, dtype=float)

    for cause in tickers:
        for effect in tickers:
            if cause == effect:
                pvals.loc[cause, effect] = np.nan
                continue
            data = returns_df[[effect, cause]].dropna()
            try:
                test_result = grangercausalitytests(data, maxlag=max_lag, verbose=False)
                # Take p-value at lag=1 (ssr_ftest)
                p = test_result[1][0]["ssr_ftest"][1]
                pvals.loc[cause, effect] = round(p, 4)
            except Exception:
                pvals.loc[cause, effect] = np.nan

    print("\nGranger Causality P-Values (row causes column):")
    print(pvals)

    plt.figure(figsize=(8, 6))
    sns.heatmap(pvals.astype(float), annot=True, fmt=".3f", cmap="YlOrRd_r",
                linewidths=0.5, vmin=0, vmax=0.1)
    plt.title("Granger Causality P-Values\n(< 0.05 = significant)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/granger_causality.png", dpi=150)
    print(f"  Saved → {RESULTS_DIR}/granger_causality.png")
    plt.show()
    return pvals


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_loader import load_combined_data

    print("=== Correlation Analysis ===\n")
    combined = load_combined_data()
    returns  = compute_returns(combined)

    print("1. Correlation Heatmap")
    corr = plot_correlation_heatmap(returns)

    print("\n2. Rolling Correlation vs AAPL")
    plot_rolling_correlation(returns, base="AAPL")

    print("\n3. Lead-Lag Analysis: AAPL vs GOOGL")
    ll = lead_lag_analysis(returns, "AAPL", "GOOGL")
    print(ll)

    print("\n4. Granger Causality Matrix")
    granger_causality_matrix(returns)
