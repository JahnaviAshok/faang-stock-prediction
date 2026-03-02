"""
feature_engineering.py
-----------------------
Builds time-series features for each stock:
  - Simple Moving Averages (SMA)
  - Rolling Volatility
  - Momentum signals
  - RSI (Relative Strength Index)
  - Lag features
Also prepares LSTM sequences.
"""

import numpy as np
import pandas as pd


# ── Technical indicators ──────────────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window=period).mean()
    loss  = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def add_technical_features(price_series: pd.Series,
                            windows: list = [5, 10, 20, 50]) -> pd.DataFrame:
    """
    Given a single-stock close price series, return a DataFrame of features
    plus a 'target' column (next-day close).
    """
    df = pd.DataFrame({"close": price_series})

    for w in windows:
        df[f"sma_{w}"]        = price_series.rolling(w).mean()
        df[f"volatility_{w}"] = price_series.rolling(w).std()
        df[f"momentum_{w}"]   = price_series.pct_change(periods=w)

    df["rsi_14"]      = compute_rsi(price_series)
    df["daily_return"] = price_series.pct_change()

    for lag in range(1, 6):
        df[f"lag_{lag}"] = price_series.shift(lag)

    df["target"] = price_series.shift(-1)   # next-day close

    return df.dropna()


def build_features_all(combined_df: pd.DataFrame) -> dict:
    """Return a dict of {ticker: feature_DataFrame} for all tickers."""
    features = {}
    for ticker in combined_df.columns:
        features[ticker] = add_technical_features(combined_df[ticker])
        print(f"  {ticker}: {features[ticker].shape[0]} rows, "
              f"{features[ticker].shape[1]} features")
    return features


# ── LSTM sequence builder ─────────────────────────────────────────────────────

def prepare_lstm_sequences(scaled_prices: np.ndarray,
                            seq_len: int = 30):
    """
    Convert a 1-D scaled price array into overlapping windows.
    Returns:
        X  → (n_samples, seq_len, 1)
        y  → (n_samples,)
    """
    X, y = [], []
    for i in range(len(scaled_prices) - seq_len):
        X.append(scaled_prices[i : i + seq_len])
        y.append(scaled_prices[i + seq_len])
    return np.array(X).reshape(-1, seq_len, 1), np.array(y)


if __name__ == "__main__":
    from data_loader import load_combined_data
    combined  = load_combined_data()
    features  = build_features_all(combined)
    print("\nSample features (AAPL):")
    print(features["AAPL"].head())
