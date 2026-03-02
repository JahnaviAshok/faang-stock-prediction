"""
data_loader.py
--------------
Downloads historical FAANG stock data using yfinance and saves to /data folder.
"""

import os
import yfinance as yf
import pandas as pd

TICKERS = ["META", "AAPL", "AMZN", "NFLX", "GOOGL"]
START_DATE = "2018-01-01"
END_DATE   = "2024-01-01"
DATA_DIR   = "data"


def fetch_stock_data(tickers=TICKERS, start=START_DATE, end=END_DATE) -> pd.DataFrame:
    """Download adjusted closing prices for all FAANG tickers and save CSVs."""
    os.makedirs(DATA_DIR, exist_ok=True)
    all_close = {}

    for ticker in tickers:
        print(f"  Fetching {ticker}...")
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        df.to_csv(f"{DATA_DIR}/{ticker}_raw.csv")
        all_close[ticker] = df["Close"]

    combined = pd.DataFrame(all_close)
    combined.index.name = "Date"
    combined.to_csv(f"{DATA_DIR}/faang_close_prices.csv")
    print(f"  Saved combined close prices → {DATA_DIR}/faang_close_prices.csv\n")
    return combined


def load_combined_data() -> pd.DataFrame:
    """Load combined close prices; fetch from yfinance if not cached."""
    path = f"{DATA_DIR}/faang_close_prices.csv"
    if not os.path.exists(path):
        print("Data not found locally — fetching from yfinance...")
        return fetch_stock_data()
    return pd.read_csv(path, index_col="Date", parse_dates=True)


if __name__ == "__main__":
    print("=== Downloading FAANG Data ===")
    df = fetch_stock_data()
    print(df.tail())
