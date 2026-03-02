"""
xgboost_model.py
----------------
Trains an XGBoost regressor to predict next-day stock closing price.
  - Train/test split (80/20)
  - Hyperparameter tuning via GridSearchCV
  - Evaluation: RMSE, MAE, R²
  - Feature importance plot
  - Actual vs Predicted plot
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def train_xgboost(feature_df: pd.DataFrame, ticker: str = "AAPL"):
    print(f"\n=== XGBoost Model — {ticker} ===")

    # ── Split features / target ──────────────────────────────────────────────
    X = feature_df.drop(columns=["target"])
    y = feature_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # ── Scale ────────────────────────────────────────────────────────────────
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s  = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    # ── Grid Search ──────────────────────────────────────────────────────────
    param_grid = {
        "n_estimators":     [100, 200],
        "max_depth":        [3, 5],
        "learning_rate":    [0.05, 0.1],
        "subsample":        [0.8, 1.0],
    }
    base_model = xgb.XGBRegressor(objective="reg:squarederror",
                                   random_state=42, verbosity=0)
    grid = GridSearchCV(base_model, param_grid, cv=3,
                        scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_train_s, y_train_s)
    print(f"  Best params: {grid.best_params_}")

    # ── Predict ──────────────────────────────────────────────────────────────
    best_model = grid.best_estimator_
    y_pred_s   = best_model.predict(X_test_s)
    y_pred     = scaler_y.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
    y_true     = y_test.values

    # ── Metrics ──────────────────────────────────────────────────────────────
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

    # ── Actual vs Predicted ──────────────────────────────────────────────────
    plt.figure(figsize=(12, 4))
    plt.plot(y_test.index, y_true, label="Actual",    color="steelblue")
    plt.plot(y_test.index, y_pred, label="Predicted", color="tomato", linestyle="--")
    plt.title(f"XGBoost — {ticker} Actual vs Predicted Close Price",
              fontsize=13, fontweight="bold")
    plt.xlabel("Date"); plt.ylabel("Price (USD)")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/xgb_pred_{ticker}.png", dpi=150)
    print(f"  Saved → {RESULTS_DIR}/xgb_pred_{ticker}.png")
    plt.show()

    # ── Feature Importance ───────────────────────────────────────────────────
    importance = pd.Series(best_model.feature_importances_,
                            index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    importance.head(15).plot(kind="bar", color="steelblue", edgecolor="white")
    plt.title(f"XGBoost Feature Importance — {ticker}", fontsize=13, fontweight="bold")
    plt.ylabel("Importance Score"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/xgb_importance_{ticker}.png", dpi=150)
    print(f"  Saved → {RESULTS_DIR}/xgb_importance_{ticker}.png")
    plt.show()

    return best_model, {"rmse": rmse, "mae": mae, "r2": r2}


if __name__ == "__main__":
    from data_loader import load_combined_data
    from feature_engineering import build_features_all

    combined  = load_combined_data()
    features  = build_features_all(combined)

    all_metrics = {}
    for ticker in ["AAPL", "GOOGL", "AMZN", "META", "NFLX"]:
        _, metrics = train_xgboost(features[ticker], ticker)
        all_metrics[ticker] = metrics

    print("\n=== Summary ===")
    print(pd.DataFrame(all_metrics).T.round(4))
