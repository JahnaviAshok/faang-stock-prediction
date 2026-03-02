"""
lstm_model.py
-------------
Trains a PyTorch LSTM to predict next-day stock close price.
  - Sliding window sequences (default: 30 days)
  - 2-layer LSTM with dropout
  - Adam optimizer + MSE loss
  - Evaluation: RMSE, MAE, R²
  - Actual vs Predicted plot
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from feature_engineering import prepare_lstm_sequences

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model Definition ──────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])          # last time step


# ── Training ──────────────────────────────────────────────────────────────────

def train_lstm(price_series: pd.Series, ticker: str = "AAPL",
               seq_len: int = 30, epochs: int = 50, batch_size: int = 32,
               hidden_size: int = 64, lr: float = 1e-3):

    print(f"\n=== LSTM Model — {ticker} ===")

    # Scale
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(price_series.values.reshape(-1, 1)).ravel()

    # Sequences
    X, y = prepare_lstm_sequences(scaled, seq_len)
    split = int(len(X) * 0.8)

    X_train = torch.tensor(X[:split],  dtype=torch.float32)
    y_train = torch.tensor(y[:split],  dtype=torch.float32).unsqueeze(1)
    X_test  = torch.tensor(X[split:],  dtype=torch.float32)
    y_test  = torch.tensor(y[split:],  dtype=torch.float32).unsqueeze(1)

    loader = DataLoader(TensorDataset(X_train, y_train),
                        batch_size=batch_size, shuffle=True)

    model     = LSTMModel(hidden_size=hidden_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Train loop
    train_losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(loader)
        train_losses.append(avg)
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:03d}/{epochs}  Loss: {avg:.6f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        pred_s = model(X_test.to(DEVICE)).cpu().numpy()
        true_s = y_test.numpy()

    pred = scaler.inverse_transform(pred_s)
    true = scaler.inverse_transform(true_s)

    rmse = np.sqrt(mean_squared_error(true, pred))
    mae  = mean_absolute_error(true, pred)
    r2   = r2_score(true, pred)
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

    # Date index for test set
    test_index = price_series.index[split + seq_len : split + seq_len + len(pred)]

    # Plot: Actual vs Predicted
    plt.figure(figsize=(12, 4))
    plt.plot(test_index, true, label="Actual",    color="steelblue")
    plt.plot(test_index, pred, label="Predicted", color="tomato", linestyle="--")
    plt.title(f"LSTM — {ticker} Actual vs Predicted Close Price",
              fontsize=13, fontweight="bold")
    plt.xlabel("Date"); plt.ylabel("Price (USD)")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/lstm_pred_{ticker}.png", dpi=150)
    print(f"  Saved → {RESULTS_DIR}/lstm_pred_{ticker}.png")
    plt.show()

    # Plot: Training Loss
    plt.figure(figsize=(8, 3))
    plt.plot(train_losses, color="darkorange")
    plt.title(f"LSTM Training Loss — {ticker}", fontsize=12)
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/lstm_loss_{ticker}.png", dpi=150)
    plt.show()

    return model, {"rmse": rmse, "mae": mae, "r2": r2}


if __name__ == "__main__":
    from data_loader import load_combined_data

    combined    = load_combined_data()
    all_metrics = {}

    for ticker in ["AAPL", "GOOGL", "AMZN", "META", "NFLX"]:
        _, metrics = train_lstm(combined[ticker], ticker)
        all_metrics[ticker] = metrics

    print("\n=== LSTM Summary ===")
    print(pd.DataFrame(all_metrics).T.round(4))
