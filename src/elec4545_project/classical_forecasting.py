from __future__ import annotations

import math
import warnings
from collections import Counter
from pathlib import Path

from elec4545_project.diagnostics import build_return_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _symbol_key(symbol: str) -> str:
    return symbol.replace(".", "_")


def _project_relative_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _model_label(order: tuple[int, int, int]) -> str:
    p, d, q = order
    if d == 0 and p > 0 and q == 0:
        return f"AR({p})"
    if d == 0 and p == 0 and q > 0:
        return f"MA({q})"
    if d == 0 and p > 0 and q > 0:
        return f"ARMA({p},{q})"
    if d == 0 and p == 0 and q == 0:
        return "Mean return"
    return f"ARIMA({p},{d},{q})"


def _criterion_value(result, criterion: str, sample_size: int) -> float | None:
    criterion = criterion.lower()
    if criterion == "aic":
        return float(result.aic)
    if criterion == "bic":
        return float(result.bic)
    if criterion == "aicc":
        value = getattr(result, "aicc", None)
        if value is not None:
            return float(value)
        parameter_count = len(getattr(result, "params", []))
        denominator = sample_size - parameter_count - 1
        if denominator <= 0:
            return None
        return float(result.aic + (2 * parameter_count * (parameter_count + 1)) / denominator)
    raise ValueError("criterion must be one of: aic, bic, aicc.")


def _adf_pvalue(values, tsa) -> float | None:
    if len(values) < 20:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(tsa.adfuller(values, autolag="AIC")[1])
    except Exception:
        return None


def _candidate_orders(
    adf_pvalue: float | None,
    max_ar_order: int,
    max_ma_order: int,
    allow_differencing: bool,
) -> list[tuple[int, int, int]]:
    d_values = [0]
    if allow_differencing and adf_pvalue is not None and adf_pvalue > 0.05:
        d_values = [0, 1]

    orders: list[tuple[int, int, int]] = []
    for d_value in d_values:
        for p_order in range(max_ar_order + 1):
            for q_order in range(max_ma_order + 1):
                orders.append((p_order, d_value, q_order))
    return orders


def select_arima_order(
    train_series,
    max_ar_order: int = 2,
    max_ma_order: int = 2,
    criterion: str = "bic",
    allow_differencing: bool = True,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    tsa = __import__("statsmodels.tsa.stattools", fromlist=["adfuller"])
    arima_mod = __import__("statsmodels.tsa.arima.model", fromlist=["ARIMA"])

    if max_ar_order < 0 or max_ma_order < 0:
        raise ValueError("max_ar_order and max_ma_order must be non-negative.")
    criterion = criterion.lower()
    if criterion not in {"aic", "bic", "aicc"}:
        raise ValueError("criterion must be one of: aic, bic, aicc.")

    values = np.asarray(train_series, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 10:
        return {
            "order": (0, 0, 0),
            "model_label": "Naive zero return",
            "criterion": criterion,
            "criterion_value": None,
            "adf_pvalue": None,
            "result": None,
            "fallback_used": True,
            "failed_candidates": 0,
        }

    adf_pvalue = _adf_pvalue(values, tsa)
    best_result = None
    best_order = None
    best_value = None
    failed_candidates = 0

    for order in _candidate_orders(
        adf_pvalue=adf_pvalue,
        max_ar_order=max_ar_order,
        max_ma_order=max_ma_order,
        allow_differencing=allow_differencing,
    ):
        trend = "c" if order[1] == 0 else "n"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = arima_mod.ARIMA(
                    values,
                    order=order,
                    trend=trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit()
            mle_retvals = getattr(result, "mle_retvals", None)
            if isinstance(mle_retvals, dict) and mle_retvals.get("converged") is False:
                failed_candidates += 1
                continue
            value = _criterion_value(result, criterion=criterion, sample_size=len(values))
            if value is None or math.isnan(value):
                failed_candidates += 1
                continue
        except Exception:
            failed_candidates += 1
            continue

        if best_value is None or value < best_value:
            best_result = result
            best_order = order
            best_value = value

    if best_result is None or best_order is None:
        return {
            "order": (0, 0, 0),
            "model_label": "Naive zero return",
            "criterion": criterion,
            "criterion_value": None,
            "adf_pvalue": adf_pvalue,
            "result": None,
            "fallback_used": True,
            "failed_candidates": failed_candidates,
        }

    return {
        "order": best_order,
        "model_label": _model_label(best_order),
        "criterion": criterion,
        "criterion_value": float(best_value),
        "adf_pvalue": adf_pvalue,
        "result": best_result,
        "fallback_used": False,
        "failed_candidates": failed_candidates,
    }


def _forecast_from_fit(selection: dict, steps: int, np):
    result = selection.get("result")
    if result is None:
        return np.zeros(steps)
    try:
        return np.asarray(result.forecast(steps=steps), dtype=float)
    except Exception:
        return np.zeros(steps)


def _fit_specific_order(series, order: tuple[int, int, int]):
    arima_mod = __import__("statsmodels.tsa.arima.model", fromlist=["ARIMA"])
    trend = "c" if order[1] == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return arima_mod.ARIMA(
            series,
            order=order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()


def _load_classical_input(symbol: str):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    features = build_return_features(symbol)
    required = ["Date", "price", "log_return", "target_log_return"]
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Missing required columns for classical forecast {symbol}: {missing}")
    clean = features.dropna(subset=required).sort_values("Date").reset_index(drop=True)
    if len(clean) < 50:
        raise ValueError(f"Not enough rows to train/test split {symbol}. Found only {len(clean)} rows.")
    clean["Date"] = pd.to_datetime(clean["Date"])
    return clean


def _train_test_split_time(df, train_ratio: float):
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    split_idx = int(len(df) * train_ratio)
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError(f"Invalid train_ratio={train_ratio}; one side of the split is empty.")
    return split_idx, df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def _static_predictions(train_df, test_df, max_ar_order, max_ma_order, criterion, allow_differencing, np):
    selection = select_arima_order(
        train_df["log_return"].to_numpy(),
        max_ar_order=max_ar_order,
        max_ma_order=max_ma_order,
        criterion=criterion,
        allow_differencing=allow_differencing,
    )
    forecasts = _forecast_from_fit(selection, steps=len(test_df) + 1, np=np)
    predictions = forecasts[1:] if len(forecasts) > len(test_df) else forecasts
    if len(predictions) != len(test_df):
        predictions = np.resize(predictions, len(test_df))
    return predictions, [selection] * len(test_df), selection


def _rolling_predictions(clean, split_idx, test_df, max_ar_order, max_ma_order, criterion, allow_differencing, np):
    predictions = []
    selections = []
    for row_position in range(split_idx, len(clean)):
        historical = clean.iloc[: row_position + 1]["log_return"].to_numpy()
        selection = select_arima_order(
            historical,
            max_ar_order=max_ar_order,
            max_ma_order=max_ma_order,
            criterion=criterion,
            allow_differencing=allow_differencing,
        )
        forecasts = _forecast_from_fit(selection, steps=1, np=np)
        predictions.append(float(forecasts[0]) if len(forecasts) else 0.0)
        selections.append(selection)
    return np.asarray(predictions, dtype=float), selections, _representative_selection(selections)


def _representative_selection(selections: list[dict]) -> dict:
    if not selections:
        return {
            "order": (0, 0, 0),
            "model_label": "Naive zero return",
            "criterion": "bic",
            "criterion_value": None,
            "adf_pvalue": None,
            "fallback_used": True,
            "failed_candidates": 0,
        }
    order_counts = Counter(selection["order"] for selection in selections)
    most_common_order = order_counts.most_common(1)[0][0]
    for selection in selections:
        if selection["order"] == most_common_order:
            representative = dict(selection)
            representative["model_label"] = f"{selection['model_label']} (most frequent rolling selection)"
            return representative
    return selections[0]


def run_classical_forecast_pipeline(
    symbol: str,
    train_ratio: float = 0.8,
    max_ar_order: int = 2,
    max_ma_order: int = 2,
    criterion: str = "bic",
    allow_differencing: bool = True,
    rolling_refit: bool = False,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    metrics = __import__("sklearn.metrics", fromlist=["mean_absolute_error", "mean_squared_error"])

    clean = _load_classical_input(symbol)
    split_idx, train_df, test_df = _train_test_split_time(clean, train_ratio=train_ratio)

    if rolling_refit:
        pred_return, selections, representative_selection = _rolling_predictions(
            clean=clean,
            split_idx=split_idx,
            test_df=test_df,
            max_ar_order=max_ar_order,
            max_ma_order=max_ma_order,
            criterion=criterion,
            allow_differencing=allow_differencing,
            np=np,
        )
        forecast_design = "expanding-window refit using returns known before each next-day prediction"
    else:
        pred_return, selections, representative_selection = _static_predictions(
            train_df=train_df,
            test_df=test_df,
            max_ar_order=max_ar_order,
            max_ma_order=max_ma_order,
            criterion=criterion,
            allow_differencing=allow_differencing,
            np=np,
        )
        forecast_design = "static train-only model; multi-step test forecasts do not use future test returns"

    y_test = test_df["target_log_return"].to_numpy()
    naive_pred_return = np.zeros(len(test_df))
    actual_simple_return = np.expm1(y_test)
    strategy_signal = (pred_return > 0.0).astype(float)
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
    positive_prediction_days = int((pred_return > 0.0).sum())
    total_prediction_days = int(len(pred_return))
    prediction_min = float(np.min(pred_return)) if total_prediction_days else 0.0
    prediction_median = float(np.median(pred_return)) if total_prediction_days else 0.0
    prediction_max = float(np.max(pred_return)) if total_prediction_days else 0.0

    output_rows = test_df[["Date", "price", "target_log_return"]].copy()
    output_rows["predicted_log_return_classical"] = pred_return
    output_rows["naive_predicted_log_return"] = naive_pred_return
    output_rows["actual_simple_return"] = actual_simple_return
    output_rows["classical_strategy_signal"] = strategy_signal
    output_rows["classical_strategy_simple_return"] = strategy_simple_return
    output_rows["buy_hold_simple_return"] = buy_hold_simple_return
    output_rows["selected_model_label"] = [selection["model_label"] for selection in selections]
    output_rows["selected_order_p"] = [int(selection["order"][0]) for selection in selections]
    output_rows["selected_order_d"] = [int(selection["order"][1]) for selection in selections]
    output_rows["selected_order_q"] = [int(selection["order"][2]) for selection in selections]
    output_rows["selection_criterion"] = criterion.lower()
    output_rows["criterion_value"] = [selection["criterion_value"] for selection in selections]
    output_rows["rolling_refit"] = bool(rolling_refit)

    output_path = PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}_classical_forecast_eval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_rows.to_csv(output_path, index=False)

    representative_order = representative_selection["order"]
    unique_order_count = len({selection["order"] for selection in selections})
    failed_candidates = int(sum(selection.get("failed_candidates", 0) for selection in selections))
    return {
        "symbol": symbol,
        "symbol_key": _symbol_key(symbol),
        "train_ratio": float(train_ratio),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "max_ar_order": int(max_ar_order),
        "max_ma_order": int(max_ma_order),
        "criterion": criterion.lower(),
        "allow_differencing": bool(allow_differencing),
        "rolling_refit": bool(rolling_refit),
        "forecast_design": forecast_design,
        "selected_order": tuple(int(item) for item in representative_order),
        "selected_model_label": representative_selection["model_label"],
        "criterion_value": representative_selection["criterion_value"],
        "adf_pvalue": representative_selection["adf_pvalue"],
        "fallback_used": bool(representative_selection.get("fallback_used", False)),
        "unique_selected_order_count": int(unique_order_count),
        "failed_candidate_fits": failed_candidates,
        "forecast_mae": float(forecast_mae),
        "forecast_rmse": forecast_rmse,
        "naive_mae": float(naive_mae),
        "naive_rmse": naive_rmse,
        "directional_accuracy": directional_accuracy,
        "positive_prediction_days": positive_prediction_days,
        "total_prediction_days": total_prediction_days,
        "prediction_min": prediction_min,
        "prediction_median": prediction_median,
        "prediction_max": prediction_max,
        "strategy_total_return": strategy_total_return,
        "buy_hold_total_return": buy_hold_total_return,
        "evaluation_path": _project_relative_path(output_path),
    }


def format_classical_forecast_summary(summary: dict) -> str:
    p_order, d_order, q_order = summary["selected_order"]
    criterion_value = summary["criterion_value"]
    adf_pvalue = summary["adf_pvalue"]
    lines = [
        f"Classical forecast summary for {summary['symbol']}",
        "-" * (31 + len(summary["symbol"])),
        f"Train rows: {summary['train_rows']}",
        f"Test rows: {summary['test_rows']}",
        f"Forecast design: {summary['forecast_design']}",
        f"Selected model: {summary['selected_model_label']}",
        f"Selected order: ({p_order}, {d_order}, {q_order})",
        f"Selection criterion: {summary['criterion']}",
        f"Criterion value: {criterion_value:.6f}" if criterion_value is not None else "Criterion value: unavailable",
        f"ADF p-value: {adf_pvalue:.6f}" if adf_pvalue is not None else "ADF p-value: unavailable",
        f"Rolling refit: {summary['rolling_refit']}",
        f"Model MAE: {summary['forecast_mae']:.6f}",
        f"Model RMSE: {summary['forecast_rmse']:.6f}",
        f"Naive MAE: {summary['naive_mae']:.6f}",
        f"Naive RMSE: {summary['naive_rmse']:.6f}",
        f"Directional accuracy: {summary['directional_accuracy']:.6f}",
        f"Positive prediction days: {summary['positive_prediction_days']}",
        f"Total prediction days: {summary['total_prediction_days']}",
        f"Prediction min: {summary['prediction_min']:.8f}",
        f"Prediction median: {summary['prediction_median']:.8f}",
        f"Prediction max: {summary['prediction_max']:.8f}",
        f"Classical preview strategy total return: {summary['strategy_total_return']:.6%}",
        f"Buy-and-hold total return: {summary['buy_hold_total_return']:.6%}",
        f"Saved evaluation CSV: {summary['evaluation_path']}",
    ]
    if summary["fallback_used"]:
        lines.append("Fallback: all ARIMA candidates failed or sample was too small; used zero-return forecast.")
    if summary["positive_prediction_days"] == 0:
        lines.append(
            "Note: The selected classical model produced no positive predicted returns in the test period, "
            "so the preview long/flat signal stayed in cash."
        )
    return "\n".join(lines)


def write_classical_forecast_report(summary: dict) -> Path:
    p_order, d_order, q_order = summary["selected_order"]
    criterion_value = summary["criterion_value"]
    adf_pvalue = summary["adf_pvalue"]
    report_path = PROJECT_ROOT / "reports" / f"classical_forecast_metrics_{summary['symbol_key']}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Classical Forecast Metrics: {summary['symbol']}",
        "",
        "## Model Selection",
        "",
        f"- Selected model: `{summary['selected_model_label']}`",
        f"- Selected order: `({p_order}, {d_order}, {q_order})`",
        f"- Selection criterion: `{summary['criterion']}`",
        f"- Criterion value: `{criterion_value:.6f}`" if criterion_value is not None else "- Criterion value: `unavailable`",
        f"- ADF p-value: `{adf_pvalue:.6f}`" if adf_pvalue is not None else "- ADF p-value: `unavailable`",
        f"- Allow differencing: `{summary['allow_differencing']}`",
        f"- Max AR order: `{summary['max_ar_order']}`",
        f"- Max MA order: `{summary['max_ma_order']}`",
        f"- Rolling refit: `{summary['rolling_refit']}`",
        f"- Forecast design: {summary['forecast_design']}.",
        "",
        "## Forecast Metrics",
        "",
        f"- Train rows: `{summary['train_rows']}`",
        f"- Test rows: `{summary['test_rows']}`",
        f"- Model MAE: `{summary['forecast_mae']:.6f}`",
        f"- Model RMSE: `{summary['forecast_rmse']:.6f}`",
        f"- Naive MAE: `{summary['naive_mae']:.6f}`",
        f"- Naive RMSE: `{summary['naive_rmse']:.6f}`",
        f"- Directional accuracy: `{summary['directional_accuracy']:.6f}`",
        f"- Positive prediction days: `{summary['positive_prediction_days']}`",
        f"- Total prediction days: `{summary['total_prediction_days']}`",
        f"- Prediction min: `{summary['prediction_min']:.8f}`",
        f"- Prediction median: `{summary['prediction_median']:.8f}`",
        f"- Prediction max: `{summary['prediction_max']:.8f}`",
        "",
        "## Preview Signal",
        "",
        f"- Classical long/flat preview total return: `{summary['strategy_total_return']:.6%}`",
        f"- Buy-and-hold total return: `{summary['buy_hold_total_return']:.6%}`",
        "- This is a forecast-stage preview signal without transaction costs, cash interest, or full backtest accounting.",
    ]
    if summary["positive_prediction_days"] == 0:
        lines.append(
            "- The selected classical model produced no positive predicted returns in the test period, "
            "so the preview long/flat signal stayed in cash."
        )
    lines.extend(
        [
            "",
            "## Saved Outputs",
            "",
            f"- Classical forecast evaluation CSV: `{_project_relative_path(summary['evaluation_path'])}`",
        ]
    )
    if summary["fallback_used"]:
        lines.extend(
            [
                "",
                "## Fallback",
                "",
                "- All ARIMA candidates failed or the usable training sample was too small, so the forecast used a zero-return fallback.",
            ]
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
