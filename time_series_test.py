"""
Sample time series analysis for stock price prediction.

Usage:
  python time_series_test.py --csv path/to/prices.csv --plot

The CSV should include at least: Date, Close
"""

from __future__ import annotations

import argparse
import os
import sys


def _require_packages() -> tuple[object, object, object]:
    try:
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import Ridge
    except Exception as exc:  # pragma: no cover - environment specific
        print("Missing dependency:", exc)
        print("Install with: pip install numpy pandas scikit-learn")
        sys.exit(1)
    return np, pd, Ridge


def load_prices(np, pd, csv_path: str | None) -> "pd.DataFrame":
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "Date" not in df.columns or "Close" not in df.columns:
            raise ValueError("CSV must include Date and Close columns")
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        return df[["Date", "Close"]]

    # Synthetic geometric Brownian motion data for a reproducible demo
    rng = np.random.default_rng(7)
    n = 1000
    mu = 0.0005
    sigma = 0.012
    returns = rng.normal(loc=mu, scale=sigma, size=n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n, freq="B")
    return pd.DataFrame({"Date": dates, "Close": prices})


def build_features(np, pd, df: "pd.DataFrame") -> "pd.DataFrame":
    df = df.copy()
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["return_1"] = df["log_return"].shift(1)
    df["return_2"] = df["log_return"].shift(2)
    df["return_3"] = df["log_return"].shift(3)
    df["return_5"] = df["log_return"].shift(5)
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["vol_10"] = df["log_return"].rolling(10).std()
    df["mom_5"] = df["Close"].pct_change(5)
    df["target_close"] = df["Close"].shift(-1)
    df = df.dropna().reset_index(drop=True)
    return df


def time_split(df: "pd.DataFrame", ratio: float = 0.8) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    split_idx = int(len(df) * ratio)
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train_model(np, Ridge, X_train, y_train):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=1.0, random_state=None)),
        ]
    )
    model.fit(X_train, y_train)
    return model


def evaluate(np, y_true, y_pred, current_close, label: str) -> None:
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    pred_return = (y_pred - current_close) / current_close
    true_return = (y_true - current_close) / current_close
    direction = np.mean(np.sign(pred_return) == np.sign(true_return))
    print(f"{label} MAE:  {mae:.4f}")
    print(f"{label} RMSE: {rmse:.4f}")
    print(f"{label} Directional accuracy: {direction:.3f}")


def maybe_plot(df, y_true, y_pred, enabled: bool) -> None:
    if not enabled:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional
        print("Plot skipped, matplotlib not available:", exc)
        return

    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], y_true, label="Actual")
    plt.plot(df["Date"], y_pred, label="Predicted")
    plt.title("Next-day Close Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Close")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample time series analysis for stock prices.")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV with Date, Close columns.")
    parser.add_argument("--plot", action="store_true", help="Plot actual vs predicted close prices.")
    args = parser.parse_args()

    np, pd, Ridge = _require_packages()
    df = load_prices(np, pd, args.csv)
    df = build_features(np, pd, df)

    feature_cols = [
        "return_1",
        "return_2",
        "return_3",
        "return_5",
        "ma_5",
        "ma_20",
        "vol_10",
        "mom_5",
    ]
    train_df, test_df = time_split(df)
    X_train = train_df[feature_cols]
    y_train = train_df["target_close"]
    X_test = test_df[feature_cols]
    y_test = test_df["target_close"]

    model = train_model(np, Ridge, X_train, y_train)
    y_pred = model.predict(X_test)

    # Baseline: predict next close as today's close (random walk)
    baseline_pred = test_df["Close"].values
    print("Model evaluation")
    evaluate(np, y_test.values, y_pred, test_df["Close"].values, "Model")
    print("\nBaseline evaluation")
    evaluate(np, y_test.values, baseline_pred, test_df["Close"].values, "Baseline")

    maybe_plot(test_df, y_test.values, y_pred, args.plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
