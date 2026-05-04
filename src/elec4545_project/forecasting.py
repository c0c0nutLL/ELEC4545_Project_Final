from __future__ import annotations

from pathlib import Path

from elec4545_project.diagnostics import build_return_features, feature_columns, save_symbol_features
from elec4545_project.market_data import processed_data_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _project_relative_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _load_or_build_features(symbol: str):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = processed_data_path(symbol)
    if path.exists():
        df = pd.read_csv(path)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        return df

    save_symbol_features(symbol)
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    return df


def train_test_split_time(df, train_ratio: float = 0.8):
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def run_forecast_pipeline(symbol: str, train_ratio: float = 0.8) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")
    metrics = __import__("sklearn.metrics", fromlist=["mean_absolute_error", "mean_squared_error"])
    pipeline_mod = __import__("sklearn.pipeline", fromlist=["Pipeline"])
    preprocessing_mod = __import__("sklearn.preprocessing", fromlist=["StandardScaler"])
    linear_mod = __import__("sklearn.linear_model", fromlist=["Ridge"])

    df = _load_or_build_features(symbol)
    cols = feature_columns()
    required = cols + ["Date", "price", "log_return", "target_log_return"]
    missing_cols = [column for column in required if column not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns for {symbol}: {missing_cols}")

    clean = df.dropna(subset=required).reset_index(drop=True)
    if len(clean) < 50:
        raise ValueError(f"Not enough rows to train/test split {symbol}. Found only {len(clean)} rows.")

    train_df, test_df = train_test_split_time(clean, train_ratio=train_ratio)
    if test_df.empty:
        raise ValueError(f"Test split is empty for {symbol}.")

    X_train = train_df[cols]
    y_train = train_df["target_log_return"]
    X_test = test_df[cols]
    y_test = test_df["target_log_return"]

    model = pipeline_mod.Pipeline(
        [
            ("scale", preprocessing_mod.StandardScaler()),
            ("ridge", linear_mod.Ridge(alpha=1.0)),
        ]
    )
    model.fit(X_train, y_train)
    pred_return = model.predict(X_test)
    naive_pred_return = np.zeros(len(test_df))

    actual_simple_return = np.expm1(y_test.to_numpy())
    strategy_signal = (pred_return > 0).astype(float)
    strategy_simple_return = strategy_signal * actual_simple_return
    buy_hold_simple_return = actual_simple_return

    forecast_mae = metrics.mean_absolute_error(y_test, pred_return)
    forecast_mse = metrics.mean_squared_error(y_test, pred_return)
    forecast_rmse = float(np.sqrt(forecast_mse))
    naive_mae = metrics.mean_absolute_error(y_test, naive_pred_return)
    naive_mse = metrics.mean_squared_error(y_test, naive_pred_return)
    naive_rmse = float(np.sqrt(naive_mse))
    directional_accuracy = float(np.mean(np.sign(pred_return) == np.sign(y_test)))

    strategy_total_return = float(np.prod(1.0 + strategy_simple_return) - 1.0)
    buy_hold_total_return = float(np.prod(1.0 + buy_hold_simple_return) - 1.0)
    active_mask = strategy_signal > 0
    if np.any(active_mask):
        strategy_hit_rate = float(np.mean(actual_simple_return[active_mask] > 0))
    else:
        strategy_hit_rate = 0.0

    evaluation = test_df[["Date", "price", "target_log_return"]].copy()
    evaluation["predicted_log_return"] = pred_return
    evaluation["naive_predicted_log_return"] = naive_pred_return
    evaluation["strategy_signal"] = strategy_signal
    evaluation["actual_simple_return"] = actual_simple_return
    evaluation["strategy_simple_return"] = strategy_simple_return
    evaluation["buy_hold_simple_return"] = buy_hold_simple_return

    output_path = PROJECT_ROOT / "data" / "processed" / f"{symbol.replace('.', '_')}_forecast_eval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(output_path, index=False)

    return {
        "symbol": symbol,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_columns": cols,
        "forecast_mae": float(forecast_mae),
        "forecast_rmse": forecast_rmse,
        "naive_mae": float(naive_mae),
        "naive_rmse": naive_rmse,
        "directional_accuracy": directional_accuracy,
        "strategy_total_return": strategy_total_return,
        "buy_hold_total_return": buy_hold_total_return,
        "strategy_hit_rate": strategy_hit_rate,
        "evaluation_path": _project_relative_path(output_path),
    }


def format_forecast_summary(summary: dict) -> str:
    lines = [
        f"Forecast summary for {summary['symbol']}",
        "-" * (21 + len(summary["symbol"])),
        f"Train rows: {summary['train_rows']}",
        f"Test rows: {summary['test_rows']}",
        f"Model MAE: {summary['forecast_mae']:.6f}",
        f"Model RMSE: {summary['forecast_rmse']:.6f}",
        f"Naive MAE: {summary['naive_mae']:.6f}",
        f"Naive RMSE: {summary['naive_rmse']:.6f}",
        f"Directional accuracy: {summary['directional_accuracy']:.6f}",
        f"Strategy total return: {summary['strategy_total_return']:.6%}",
        f"Buy-and-hold total return: {summary['buy_hold_total_return']:.6%}",
        f"Strategy hit rate: {summary['strategy_hit_rate']:.6f}",
        f"Saved evaluation CSV: {summary['evaluation_path']}",
    ]
    return "\n".join(lines)


def write_symbol_reports(summary: dict) -> tuple[Path, Path]:
    symbol_key = summary["symbol"].replace(".", "_")
    forecast_report = PROJECT_ROOT / "reports" / f"forecast_metrics_{symbol_key}.md"
    backtest_report = PROJECT_ROOT / "reports" / f"phase2_backtest_preview_{symbol_key}.md"

    forecast_report.write_text(
        "\n".join(
            [
                f"# Forecast Metrics: {summary['symbol']}",
                "",
                f"- Train rows: `{summary['train_rows']}`",
                f"- Test rows: `{summary['test_rows']}`",
                f"- Model MAE: `{summary['forecast_mae']:.6f}`",
                f"- Model RMSE: `{summary['forecast_rmse']:.6f}`",
                f"- Naive MAE: `{summary['naive_mae']:.6f}`",
                f"- Naive RMSE: `{summary['naive_rmse']:.6f}`",
                f"- Directional accuracy: `{summary['directional_accuracy']:.6f}`",
                f"- Evaluation CSV: `{_project_relative_path(summary['evaluation_path'])}`",
            ]
        ),
        encoding="utf-8",
    )

    backtest_report.write_text(
        "\n".join(
            [
                f"# Backtest Results: {summary['symbol']}",
                "",
                f"- Strategy total return: `{summary['strategy_total_return']:.6%}`",
                f"- Buy-and-hold total return: `{summary['buy_hold_total_return']:.6%}`",
                f"- Strategy hit rate: `{summary['strategy_hit_rate']:.6f}`",
                f"- Evaluation CSV: `{_project_relative_path(summary['evaluation_path'])}`",
            ]
        ),
        encoding="utf-8",
    )

    return forecast_report, backtest_report
