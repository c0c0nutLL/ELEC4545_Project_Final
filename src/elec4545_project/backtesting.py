from __future__ import annotations

from pathlib import Path

from elec4545_project.market_data import processed_data_path
from elec4545_project.transaction_costs import (
    TransactionCostCalculator,
    cost_model_label,
    cost_model_slug,
    fee_drag_convention,
    fee_model_limitations,
    normalize_cost_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRADING_DAYS_PER_YEAR = 252
# Default annualized cash yield assumption, referencing the current Futu HKD money-market fund yield.
DEFAULT_ANNUAL_RISK_FREE_RATE = 0.018


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def annual_to_daily_rate(annual_rate: float, trading_days: int = TRADING_DAYS_PER_YEAR) -> float:
    if trading_days <= 0:
        raise ValueError("trading_days must be positive.")
    if annual_rate <= -1.0:
        raise ValueError("annual_rate must be greater than -1.0.")
    return float((1.0 + float(annual_rate)) ** (1.0 / int(trading_days)) - 1.0)


def forecast_eval_path(symbol: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"{symbol.replace('.', '_')}_forecast_eval.csv"


def classical_forecast_eval_path(symbol: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"{symbol.replace('.', '_')}_classical_forecast_eval.csv"


def _symbol_key(symbol: str) -> str:
    return symbol.replace(".", "_")


def _slugify_number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    if not text:
        text = "0"
    return text.replace("-", "neg").replace(".", "p")


def _project_relative_path(path: Path | str | None) -> str | None:
    if path is None:
        return None
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _default_backtest_params() -> dict:
    return {
        "transaction_cost_bps": 0.0,
        "cost_model": "simple-bps",
        "annual_risk_free_rate": DEFAULT_ANNUAL_RISK_FREE_RATE,
        "signal_threshold_bps": 0.0,
        "volatility_target": None,
        "volatility_window": 20,
        "max_leverage": 1.0,
    }


def _scenario_tag(
    transaction_cost_bps: float,
    cost_model: str,
    annual_risk_free_rate: float,
    signal_threshold_bps: float,
    volatility_target: float | None,
    volatility_window: int,
    max_leverage: float,
) -> str | None:
    defaults = _default_backtest_params()
    normalized_cost_model = normalize_cost_model(cost_model)
    is_default = (
        float(transaction_cost_bps) == defaults["transaction_cost_bps"]
        and normalized_cost_model == defaults["cost_model"]
        and float(annual_risk_free_rate) == defaults["annual_risk_free_rate"]
        and float(signal_threshold_bps) == defaults["signal_threshold_bps"]
        and volatility_target == defaults["volatility_target"]
        and int(volatility_window) == defaults["volatility_window"]
        and float(max_leverage) == defaults["max_leverage"]
    )
    if is_default:
        return None

    if normalized_cost_model == "simple-bps":
        parts = [f"cost{_slugify_number(transaction_cost_bps)}bps"]
    else:
        parts = [f"cost{cost_model_slug(normalized_cost_model)}"]
    if float(signal_threshold_bps) != defaults["signal_threshold_bps"]:
        parts.append(f"thr{_slugify_number(signal_threshold_bps)}bps")
    if float(annual_risk_free_rate) != defaults["annual_risk_free_rate"]:
        parts.append(f"rf{_slugify_number(annual_risk_free_rate * 100)}pct")
    if volatility_target is not None and volatility_target > 0:
        parts.extend(
            [
                f"vol{_slugify_number(volatility_target * 100)}pct",
                f"win{volatility_window}",
                f"lev{_slugify_number(max_leverage)}",
            ]
        )
    return "_".join(parts)


def _phase4_default_output_tag(forecast_source: str, cost_model: str) -> str | None:
    forecast_source = _normalize_forecast_source(forecast_source)
    if forecast_source != "classical":
        return None
    return f"classical_{normalize_cost_model(cost_model).replace('-', '_')}"


def _normalize_forecast_source(forecast_source: str) -> str:
    normalized = str(forecast_source).strip().lower()
    if normalized not in {"ridge", "classical"}:
        raise ValueError("forecast_source must be either 'ridge' or 'classical'.")
    return normalized


def _forecast_source_label(forecast_source: str) -> str:
    forecast_source = _normalize_forecast_source(forecast_source)
    if forecast_source == "classical":
        return "classical AR/MA/ARMA/ARIMA"
    return "Ridge ML comparison"


def _load_forecast_eval(symbol: str, forecast_source: str = "classical"):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    forecast_source = _normalize_forecast_source(forecast_source)
    if forecast_source == "classical":
        path = classical_forecast_eval_path(symbol)
        prediction_column = "predicted_log_return_classical"
        generation_command = f"python run_classical_forecast.py --symbol {symbol} --write-report"
    else:
        path = forecast_eval_path(symbol)
        prediction_column = "predicted_log_return"
        generation_command = f"python run_forecast.py --symbol {symbol} --write-reports"
    if not path.exists():
        fallback_features = processed_data_path(symbol)
        raise FileNotFoundError(
            f"Forecast evaluation file not found for source '{forecast_source}': {path}. "
            f"Run {generation_command} first. Feature file available: {fallback_features.exists()}"
        )

    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
    if prediction_column not in df.columns:
        raise ValueError(f"Forecast evaluation file missing prediction column '{prediction_column}': {path}")
    work = df.copy()
    if prediction_column != "predicted_log_return":
        work["predicted_log_return"] = work[prediction_column]
    work["forecast_source"] = forecast_source
    work["forecast_prediction_column"] = prediction_column
    work["forecast_eval_path"] = _project_relative_path(path)
    return work, path


def _annualized_return(simple_returns, np) -> float:
    if len(simple_returns) == 0:
        return 0.0
    cumulative = np.prod(1.0 + simple_returns)
    periods = len(simple_returns)
    return float(cumulative ** (TRADING_DAYS_PER_YEAR / periods) - 1.0)


def _annualized_volatility(simple_returns, np) -> float:
    if len(simple_returns) <= 1:
        return 0.0
    return float(np.std(simple_returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def _max_drawdown(simple_returns, np) -> float:
    if len(simple_returns) == 0:
        return 0.0
    equity_curve = np.cumprod(1.0 + simple_returns)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = equity_curve / running_peak - 1.0
    return float(np.min(drawdowns))


def _historical_var(simple_returns, np, confidence: float) -> float:
    values = np.asarray(simple_returns, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return 0.0
    return float(np.quantile(values, 1.0 - confidence))


def _historical_cvar(simple_returns, np, confidence: float) -> float:
    values = np.asarray(simple_returns, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return 0.0
    var_value = _historical_var(values, np, confidence)
    tail = values[values <= var_value]
    if len(tail) == 0:
        return float(var_value)
    return float(np.mean(tail))


def _sharpe_ratio(simple_returns, np) -> float:
    if len(simple_returns) <= 1:
        return 0.0
    vol = np.std(simple_returns, ddof=1)
    if vol == 0:
        return 0.0
    return float((np.mean(simple_returns) / vol) * np.sqrt(TRADING_DAYS_PER_YEAR))


def _build_strategy_weights(
    df,
    np,
    signal_threshold_bps: float,
    volatility_target: float | None,
    volatility_window: int,
    max_leverage: float,
    use_full_sample_vol_fallback: bool = True,
):
    threshold_rate = signal_threshold_bps / 10000.0
    active_signal = (df["predicted_log_return"] > threshold_rate).astype(float)

    if volatility_target is None or volatility_target <= 0:
        realized_vol = df["actual_simple_return"] * np.nan
        strategy_weight = active_signal.copy()
    else:
        daily_target_vol = volatility_target / np.sqrt(TRADING_DAYS_PER_YEAR)
        min_periods = max(5, min(volatility_window, 10))
        realized_vol = (
            df["actual_simple_return"]
            .rolling(window=volatility_window, min_periods=min_periods)
            .std(ddof=1)
            .shift(1)
        )
        expanding_vol = df["actual_simple_return"].expanding(min_periods=2).std(ddof=1).shift(1)
        if use_full_sample_vol_fallback:
            fallback_vol = float(df["actual_simple_return"].std(ddof=1))
        else:
            fallback_vol = daily_target_vol
        if np.isnan(fallback_vol) or fallback_vol <= 0:
            fallback_vol = daily_target_vol
        realized_vol = realized_vol.fillna(expanding_vol).fillna(fallback_vol)
        scaling = daily_target_vol / realized_vol.replace(0.0, np.nan)
        scaling = scaling.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        strategy_weight = active_signal * scaling.clip(lower=0.0, upper=max_leverage)

    return active_signal, realized_vol, strategy_weight


def _prepare_forecast_eval_frame(df, symbol: str):
    required_columns = [
        "Date",
        "predicted_log_return",
        "actual_simple_return",
        "buy_hold_simple_return",
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Backtest input is missing required columns for {symbol}: {missing}")

    clean = df.copy()
    clean["Date"] = clean["Date"].astype("datetime64[ns]")
    clean = clean.dropna(subset=required_columns).sort_values("Date").reset_index(drop=True)
    if clean.empty:
        raise ValueError(f"No usable rows found in forecast evaluation file for {symbol}.")
    return clean


def split_forecast_eval_frame(df, symbol: str, validation_ratio: float = 0.5):
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    clean = _prepare_forecast_eval_frame(df, symbol=symbol)
    split_idx = int(len(clean) * validation_ratio)
    if split_idx <= 0 or split_idx >= len(clean):
        raise ValueError(
            f"Validation split for {symbol} is empty on one side. "
            f"Rows={len(clean)}, validation_ratio={validation_ratio}."
        )

    validation_df = clean.iloc[:split_idx].reset_index(drop=True)
    test_df = clean.iloc[split_idx:].reset_index(drop=True)
    return validation_df, test_df


def _evaluate_strategy_frame(
    df,
    symbol: str,
    transaction_cost_bps: float = 0.0,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    signal_threshold_bps: float = 0.0,
    volatility_target: float | None = None,
    volatility_window: int = 20,
    max_leverage: float = 1.0,
    period_label: str = "test",
    use_full_sample_vol_fallback: bool = True,
) -> tuple[dict, object]:
    np = _require_module("numpy", "pip install -r requirements.txt")
    cost_model = normalize_cost_model(cost_model)

    if volatility_window < 2:
        raise ValueError("volatility_window must be at least 2.")
    if max_leverage <= 0:
        raise ValueError("max_leverage must be positive.")

    work = _prepare_forecast_eval_frame(df, symbol=symbol)
    active_signal, realized_vol, strategy_weight = _build_strategy_weights(
        df=work,
        np=np,
        signal_threshold_bps=signal_threshold_bps,
        volatility_target=volatility_target,
        volatility_window=volatility_window,
        max_leverage=max_leverage,
        use_full_sample_vol_fallback=use_full_sample_vol_fallback,
    )

    work["active_signal"] = active_signal
    work["realized_volatility"] = realized_vol
    work["strategy_weight"] = strategy_weight
    weight_change = work["strategy_weight"].diff().fillna(work["strategy_weight"])
    work["position_change"] = weight_change.abs()
    work["trade_direction"] = np.where(weight_change > 0.0, "buy", np.where(weight_change < 0.0, "sell", "none"))
    work["trade_event"] = (work["position_change"] > 0.0).astype(float)
    if cost_model != "simple-bps" and "price" not in work.columns:
        raise ValueError(f"Realistic transaction cost model requires a price column for {symbol}.")

    calculator = TransactionCostCalculator(
        cost_model=cost_model,
        transaction_cost_bps=transaction_cost_bps,
        initial_capital=initial_capital,
    )
    fee_rows = []
    for row in work.itertuples(index=False):
        position_change = float(getattr(row, "position_change"))
        price = float(getattr(row, "price")) if hasattr(row, "price") else None
        estimate = calculator.estimate(
            symbol=symbol,
            date_value=getattr(row, "Date"),
            direction=getattr(row, "trade_direction"),
            trade_notional=position_change * initial_capital,
            price=price,
        )
        fee_row = {
            "transaction_cost_model": cost_model,
            "trade_notional": estimate.trade_notional,
            "estimated_fee_local": estimate.estimated_fee_local,
            "fee_drag": estimate.fee_drag,
            "fee_currency": estimate.currency,
        }
        for component, value in estimate.components.items():
            fee_row[f"fee_{component}"] = value
        fee_rows.append(fee_row)
    pd = _require_module("pandas", "pip install -r requirements.txt")
    fee_df = pd.DataFrame(fee_rows)
    work = pd.concat([work.reset_index(drop=True), fee_df.reset_index(drop=True)], axis=1)
    work["transaction_cost"] = work["fee_drag"]
    risk_free_daily_return = annual_to_daily_rate(annual_risk_free_rate)
    work["annual_risk_free_rate"] = float(annual_risk_free_rate)
    work["risk_free_daily_return"] = risk_free_daily_return
    work["cash_weight"] = (1.0 - work["strategy_weight"]).clip(lower=0.0)
    work["strategy_gross_return"] = (
        work["strategy_weight"] * work["actual_simple_return"]
        + work["cash_weight"] * risk_free_daily_return
    )
    work["strategy_net_return"] = work["strategy_gross_return"] - work["transaction_cost"]
    work["strategy_excess_return"] = work["strategy_net_return"] - risk_free_daily_return
    work["buy_hold_excess_return"] = work["buy_hold_simple_return"] - risk_free_daily_return
    work["strategy_equity"] = (1.0 + work["strategy_net_return"]).cumprod()
    work["strategy_gross_equity"] = (1.0 + work["strategy_gross_return"]).cumprod()
    work["buy_hold_equity"] = (1.0 + work["buy_hold_simple_return"]).cumprod()

    strategy_returns = work["strategy_net_return"].to_numpy()
    buy_hold_returns = work["buy_hold_simple_return"].to_numpy()
    strategy_excess_returns = work["strategy_excess_return"].to_numpy()
    buy_hold_excess_returns = work["buy_hold_excess_return"].to_numpy()
    summary = {
        "symbol": symbol,
        "symbol_key": _symbol_key(symbol),
        "period_label": period_label,
        "cost_model": cost_model,
        "cost_model_label": cost_model_label(cost_model),
        "transaction_cost_bps": float(transaction_cost_bps),
        "initial_capital": float(initial_capital),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "risk_free_daily_return": float(risk_free_daily_return),
        "fee_drag_convention": fee_drag_convention(cost_model),
        "signal_threshold_bps": float(signal_threshold_bps),
        "volatility_target": None if volatility_target is None else float(volatility_target),
        "volatility_window": int(volatility_window),
        "max_leverage": float(max_leverage),
        "test_rows": int(len(work)),
        "start_date": work["Date"].min().strftime("%Y-%m-%d"),
        "end_date": work["Date"].max().strftime("%Y-%m-%d"),
        "trade_count": int(work["trade_event"].sum()),
        "active_trading_days": int((work["strategy_weight"] > 0.0).sum()),
        "exposure_ratio": float(work["strategy_weight"].mean()),
        "average_cash_weight": float(work["cash_weight"].mean()),
        "average_active_weight": float(work.loc[work["active_signal"] > 0, "strategy_weight"].mean())
        if (work["active_signal"] > 0).any()
        else 0.0,
        "total_turnover": float(work["position_change"].sum()),
        "transaction_cost_paid": float(work["transaction_cost"].sum()),
        "total_estimated_fee_local": float(work["estimated_fee_local"].sum()),
        "average_estimated_fee_per_trade_local": float(work.loc[work["trade_event"] > 0, "estimated_fee_local"].mean())
        if (work["trade_event"] > 0).any()
        else 0.0,
        "fee_currency": str(work["fee_currency"].dropna().iloc[0]) if "fee_currency" in work and not work["fee_currency"].dropna().empty else "",
        "strategy_gross_total_return": float(work["strategy_gross_equity"].iloc[-1] - 1.0),
        "strategy_total_return": float(work["strategy_equity"].iloc[-1] - 1.0),
        "buy_hold_total_return": float(work["buy_hold_equity"].iloc[-1] - 1.0),
        "strategy_annual_return": _annualized_return(strategy_returns, np),
        "buy_hold_annual_return": _annualized_return(buy_hold_returns, np),
        "strategy_annual_volatility": _annualized_volatility(strategy_returns, np),
        "buy_hold_annual_volatility": _annualized_volatility(buy_hold_returns, np),
        "strategy_sharpe": _sharpe_ratio(strategy_excess_returns, np),
        "buy_hold_sharpe": _sharpe_ratio(buy_hold_excess_returns, np),
        "strategy_excess_annual_return": _annualized_return(strategy_excess_returns, np),
        "buy_hold_excess_annual_return": _annualized_return(buy_hold_excess_returns, np),
        "strategy_max_drawdown": _max_drawdown(strategy_returns, np),
        "buy_hold_max_drawdown": _max_drawdown(buy_hold_returns, np),
        "strategy_var_95": _historical_var(strategy_returns, np, 0.95),
        "strategy_cvar_95": _historical_cvar(strategy_returns, np, 0.95),
        "strategy_var_99": _historical_var(strategy_returns, np, 0.99),
        "strategy_cvar_99": _historical_cvar(strategy_returns, np, 0.99),
        "buy_hold_var_95": _historical_var(buy_hold_returns, np, 0.95),
        "buy_hold_cvar_95": _historical_cvar(buy_hold_returns, np, 0.95),
        "buy_hold_var_99": _historical_var(buy_hold_returns, np, 0.99),
        "buy_hold_cvar_99": _historical_cvar(buy_hold_returns, np, 0.99),
    }
    summary["strategy_vs_buy_hold_return_delta"] = (
        summary["strategy_total_return"] - summary["buy_hold_total_return"]
    )
    summary["strategy_vs_buy_hold_sharpe_delta"] = summary["strategy_sharpe"] - summary["buy_hold_sharpe"]
    summary["fee_model_limitations"] = fee_model_limitations(cost_model, mixed_markets=False)
    return summary, work


def run_backtest(
    symbol: str,
    forecast_source: str = "classical",
    transaction_cost_bps: float = 0.0,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    signal_threshold_bps: float = 0.0,
    volatility_target: float | None = None,
    volatility_window: int = 20,
    max_leverage: float = 1.0,
    persist_curve: bool = True,
    output_tag: str | None = None,
) -> dict:
    forecast_source = _normalize_forecast_source(forecast_source)
    df, source_path = _load_forecast_eval(symbol, forecast_source=forecast_source)
    cost_model = normalize_cost_model(cost_model)
    summary, curve_df = _evaluate_strategy_frame(
        df=df,
        symbol=symbol,
        transaction_cost_bps=transaction_cost_bps,
        cost_model=cost_model,
        initial_capital=initial_capital,
        annual_risk_free_rate=annual_risk_free_rate,
        signal_threshold_bps=signal_threshold_bps,
        volatility_target=volatility_target,
        volatility_window=volatility_window,
        max_leverage=max_leverage,
        period_label="test",
    )
    default_tag = _scenario_tag(
        transaction_cost_bps=summary["transaction_cost_bps"],
        cost_model=summary["cost_model"],
        annual_risk_free_rate=summary["annual_risk_free_rate"],
        signal_threshold_bps=summary["signal_threshold_bps"],
        volatility_target=summary["volatility_target"],
        volatility_window=summary["volatility_window"],
        max_leverage=summary["max_leverage"],
    )
    if output_tag:
        scenario_tag = output_tag
    elif forecast_source == "classical":
        cost_part = cost_model_slug(cost_model) if cost_model != "simple-bps" else f"{_slugify_number(transaction_cost_bps)}bps"
        base_classical_tag = f"classical_cost{cost_part}"
        cost_tag = f"cost{cost_part}"
        if not default_tag or default_tag == cost_tag:
            scenario_tag = base_classical_tag
        elif default_tag.startswith(f"{cost_tag}_"):
            scenario_tag = f"{base_classical_tag}_{default_tag[len(cost_tag) + 1:]}"
        else:
            scenario_tag = f"{base_classical_tag}_{default_tag}"
    else:
        scenario_tag = default_tag
    summary["scenario_tag"] = scenario_tag
    summary["forecast_source"] = forecast_source
    summary["forecast_source_label"] = _forecast_source_label(forecast_source)
    summary["forecast_prediction_column"] = "predicted_log_return_classical" if forecast_source == "classical" else "predicted_log_return"
    summary["forecast_eval_path"] = _project_relative_path(source_path)

    if persist_curve:
        suffix = f"_{summary['scenario_tag']}" if summary["scenario_tag"] else ""
        output_path = PROJECT_ROOT / "data" / "processed" / f"{summary['symbol_key']}{suffix}_backtest_curve.csv"
        curve_df.to_csv(output_path, index=False)
        summary["backtest_curve_path"] = _project_relative_path(output_path)
    else:
        summary["backtest_curve_path"] = None
    return summary


def format_backtest_summary(summary: dict) -> str:
    lines = [
        f"Backtest summary for {summary['symbol']}",
        "-" * (21 + len(summary["symbol"])),
        f"Rows: {summary['test_rows']}",
        f"Forecast source: {summary.get('forecast_source_label', summary.get('forecast_source', 'unknown'))}",
        f"Prediction column: {summary.get('forecast_prediction_column', 'predicted_log_return')}",
        f"Cost model: {summary['cost_model']} ({summary['cost_model_label']})",
        f"Transaction cost (bps): {summary['transaction_cost_bps']:.2f}",
        f"Initial capital assumption: {summary['initial_capital']:.2f} {summary['fee_currency']}",
        f"Annual risk-free rate: {summary['annual_risk_free_rate']:.6%}",
        f"Risk-free daily return: {summary['risk_free_daily_return']:.8%}",
        f"Signal threshold (bps): {summary['signal_threshold_bps']:.2f}",
        f"Volatility target: {summary['volatility_target']:.2%}" if summary["volatility_target"] else "Volatility target: disabled",
        f"Volatility window: {summary['volatility_window']}",
        f"Max leverage: {summary['max_leverage']:.2f}",
        f"Trade count: {summary['trade_count']}",
        f"Active trading days: {summary.get('active_trading_days', 0)}",
        f"Exposure ratio: {summary['exposure_ratio']:.6f}",
        f"Average cash weight: {summary['average_cash_weight']:.6f}",
        f"Average active weight: {summary['average_active_weight']:.6f}",
        f"Total turnover: {summary['total_turnover']:.6f}",
        f"Transaction cost paid: {summary['transaction_cost_paid']:.6%}",
        f"Estimated local fees paid: {summary['total_estimated_fee_local']:.6f} {summary['fee_currency']}",
        f"Average estimated fee per trade: {summary['average_estimated_fee_per_trade_local']:.6f} {summary['fee_currency']}",
        f"Fee drag convention: {summary['fee_drag_convention']}",
        f"Strategy gross total return: {summary['strategy_gross_total_return']:.6%}",
        f"Strategy total return: {summary['strategy_total_return']:.6%}",
        f"Buy-and-hold total return: {summary['buy_hold_total_return']:.6%}",
        f"Strategy annual return: {summary['strategy_annual_return']:.6%}",
        f"Buy-and-hold annual return: {summary['buy_hold_annual_return']:.6%}",
        f"Strategy excess annual return: {summary['strategy_excess_annual_return']:.6%}",
        f"Buy-and-hold excess annual return: {summary['buy_hold_excess_annual_return']:.6%}",
        f"Strategy annual volatility: {summary['strategy_annual_volatility']:.6%}",
        f"Buy-and-hold annual volatility: {summary['buy_hold_annual_volatility']:.6%}",
        f"Strategy excess-return Sharpe: {summary['strategy_sharpe']:.6f}",
        f"Buy-and-hold excess-return Sharpe: {summary['buy_hold_sharpe']:.6f}",
        f"Strategy max drawdown: {summary['strategy_max_drawdown']:.6%}",
        f"Buy-and-hold max drawdown: {summary['buy_hold_max_drawdown']:.6%}",
        f"Strategy VaR 95%: {summary['strategy_var_95']:.6%}",
        f"Strategy CVaR 95%: {summary['strategy_cvar_95']:.6%}",
        f"Strategy VaR 99%: {summary['strategy_var_99']:.6%}",
        f"Strategy CVaR 99%: {summary['strategy_cvar_99']:.6%}",
        f"Buy-and-hold VaR 95%: {summary['buy_hold_var_95']:.6%}",
        f"Buy-and-hold CVaR 95%: {summary['buy_hold_cvar_95']:.6%}",
        f"Return delta vs buy-and-hold: {summary['strategy_vs_buy_hold_return_delta']:.6%}",
        f"Sharpe delta vs buy-and-hold: {summary['strategy_vs_buy_hold_sharpe_delta']:.6f}",
    ]
    if summary["scenario_tag"]:
        lines.insert(2, f"Scenario tag: {summary['scenario_tag']}")
    if summary["backtest_curve_path"]:
        lines.append(f"Saved backtest curve CSV: {summary['backtest_curve_path']}")
    return "\n".join(lines)


def write_backtest_report(summary: dict) -> Path:
    suffix = f"_{summary['scenario_tag']}" if summary.get("scenario_tag") else ""
    report_path = PROJECT_ROOT / "reports" / f"backtest_results_{summary['symbol_key']}{suffix}.md"
    lines = [
        f"# Backtest Results: {summary['symbol']}",
        "",
        f"- Scenario tag: `{summary['scenario_tag']}`" if summary.get("scenario_tag") else "- Scenario tag: `baseline`",
        f"- Forecast source: `{summary.get('forecast_source_label', summary.get('forecast_source', 'unknown'))}`",
        f"- Forecast evaluation CSV: `{_project_relative_path(summary.get('forecast_eval_path'))}`",
        f"- Prediction column: `{summary.get('forecast_prediction_column', 'predicted_log_return')}`",
        f"- Rows: `{summary['test_rows']}`",
        f"- Cost model: `{summary['cost_model']}` ({summary['cost_model_label']})",
        f"- Transaction cost (bps): `{summary['transaction_cost_bps']:.2f}`",
        f"- Initial capital assumption: `{summary['initial_capital']:.2f}` `{summary['fee_currency']}`",
        f"- Annual risk-free rate: `{summary['annual_risk_free_rate']:.6%}`",
        f"- Risk-free daily return: `{summary['risk_free_daily_return']:.8%}`",
        f"- Signal threshold (bps): `{summary['signal_threshold_bps']:.2f}`",
        f"- Volatility target: `{summary['volatility_target']:.2%}`" if summary["volatility_target"] else "- Volatility target: `disabled`",
        f"- Volatility window: `{summary['volatility_window']}`",
        f"- Max leverage: `{summary['max_leverage']:.2f}`",
        f"- Trade count: `{summary['trade_count']}`",
        f"- Active trading days: `{summary.get('active_trading_days', 0)}`",
        f"- Exposure ratio: `{summary['exposure_ratio']:.6f}`",
        f"- Average cash weight: `{summary['average_cash_weight']:.6f}`",
        f"- Average active weight: `{summary['average_active_weight']:.6f}`",
        f"- Total turnover: `{summary['total_turnover']:.6f}`",
        f"- Transaction cost paid: `{summary['transaction_cost_paid']:.6%}`",
        f"- Estimated local fees paid: `{summary['total_estimated_fee_local']:.6f}` `{summary['fee_currency']}`",
        f"- Average estimated fee per trade: `{summary['average_estimated_fee_per_trade_local']:.6f}` `{summary['fee_currency']}`",
        f"- Fee drag convention: {summary['fee_drag_convention']}",
        f"- Strategy gross total return: `{summary['strategy_gross_total_return']:.6%}`",
        f"- Strategy total return: `{summary['strategy_total_return']:.6%}`",
        f"- Buy-and-hold total return: `{summary['buy_hold_total_return']:.6%}`",
        f"- Strategy annual return: `{summary['strategy_annual_return']:.6%}`",
        f"- Buy-and-hold annual return: `{summary['buy_hold_annual_return']:.6%}`",
        f"- Strategy excess annual return: `{summary['strategy_excess_annual_return']:.6%}`",
        f"- Buy-and-hold excess annual return: `{summary['buy_hold_excess_annual_return']:.6%}`",
        f"- Strategy annual volatility: `{summary['strategy_annual_volatility']:.6%}`",
        f"- Buy-and-hold annual volatility: `{summary['buy_hold_annual_volatility']:.6%}`",
        f"- Strategy excess-return Sharpe: `{summary['strategy_sharpe']:.6f}`",
        f"- Buy-and-hold excess-return Sharpe: `{summary['buy_hold_sharpe']:.6f}`",
        f"- Strategy max drawdown: `{summary['strategy_max_drawdown']:.6%}`",
        f"- Buy-and-hold max drawdown: `{summary['buy_hold_max_drawdown']:.6%}`",
        f"- Strategy VaR 95%: `{summary['strategy_var_95']:.6%}`",
        f"- Strategy CVaR 95%: `{summary['strategy_cvar_95']:.6%}`",
        f"- Strategy VaR 99%: `{summary['strategy_var_99']:.6%}`",
        f"- Strategy CVaR 99%: `{summary['strategy_cvar_99']:.6%}`",
        f"- Buy-and-hold VaR 95%: `{summary['buy_hold_var_95']:.6%}`",
        f"- Buy-and-hold CVaR 95%: `{summary['buy_hold_cvar_95']:.6%}`",
        f"- Buy-and-hold VaR 99%: `{summary['buy_hold_var_99']:.6%}`",
        f"- Buy-and-hold CVaR 99%: `{summary['buy_hold_cvar_99']:.6%}`",
        f"- Return delta vs buy-and-hold: `{summary['strategy_vs_buy_hold_return_delta']:.6%}`",
        f"- Sharpe delta vs buy-and-hold: `{summary['strategy_vs_buy_hold_sharpe_delta']:.6f}`",
    ]
    if summary["backtest_curve_path"]:
        lines.append(f"- Backtest curve CSV: `{_project_relative_path(summary['backtest_curve_path'])}`")
    forecast_source = str(summary.get("forecast_source", "")).lower()
    if forecast_source == "classical" and (
        int(summary["trade_count"]) == 0
        or int(summary.get("active_trading_days", 0)) == 0
        or float(summary["exposure_ratio"]) == 0.0
    ):
        lines.extend(
            [
                "",
                "## Stayed-In-Cash Note",
                "",
                "- The classical baseline generated no active long signal under the current threshold, so the backtest stayed in cash. Flat equity and zero drawdown are expected under a zero cash-return assumption.",
                f"- Active trading days: `{summary.get('active_trading_days', 0)}`",
            ]
        )
    lines.extend(["", "## Risk-Free Rate Notes", ""])
    lines.append(
        "- Cash earns the constant daily risk-free return implied by the configured annual risk-free rate."
    )
    lines.append("- Sharpe ratios are calculated from excess returns over the daily risk-free return.")
    if summary["max_leverage"] > 1.0:
        lines.append(
            "- Financing cost for leverage is out of scope; cash weight is floored at zero when strategy weight exceeds one."
        )
    lines.extend(["", "## Fee Model Notes", ""])
    if summary["cost_model"] == "futu-fixed":
        lines.append("- fixed: uses the fixed platform fee schedule from the Futu JSON fee tables.")
    elif summary["cost_model"] == "futu-tiered":
        lines.append("- tiered: estimates platform fees from monthly order-count or share-count tiers in the Futu JSON fee tables.")
    else:
        lines.append("- simple-bps: uses the legacy proportional turnover cost model.")
    for note in summary["fee_model_limitations"]:
        lines.append(f"- {note}")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_strategy_sweep(
    symbol: str,
    threshold_bps_values: list[float] | None = None,
    transaction_cost_bps_values: list[float] | None = None,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    volatility_target: float | None = None,
    volatility_window: int = 20,
    max_leverage: float = 1.0,
    output_tag: str | None = None,
    forecast_source: str = "classical",
) -> dict:
    pd = _require_module("pandas", "pip install -r requirements.txt")

    forecast_source = _normalize_forecast_source(forecast_source)
    thresholds = threshold_bps_values or [0.0, 5.0, 10.0, 20.0]
    cost_model = normalize_cost_model(cost_model)
    costs = transaction_cost_bps_values or [0.0, 5.0, 10.0]
    if cost_model != "simple-bps":
        costs = [float(costs[0]) if costs else 0.0]
    rows: list[dict] = []

    for threshold in thresholds:
        for cost in costs:
            summary = run_backtest(
                symbol=symbol,
                forecast_source=forecast_source,
                transaction_cost_bps=cost,
                cost_model=cost_model,
                initial_capital=initial_capital,
                annual_risk_free_rate=annual_risk_free_rate,
                signal_threshold_bps=threshold,
                volatility_target=volatility_target,
                volatility_window=volatility_window,
                max_leverage=max_leverage,
                persist_curve=False,
            )
            rows.append(summary)

    results = pd.DataFrame(rows)
    results = results.sort_values(
        by=["strategy_sharpe", "strategy_total_return", "strategy_max_drawdown"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    base_tag = output_tag or _phase4_default_output_tag(forecast_source, cost_model) or _scenario_tag(
        transaction_cost_bps=0.0,
        cost_model=cost_model,
        annual_risk_free_rate=annual_risk_free_rate,
        signal_threshold_bps=0.0,
        volatility_target=volatility_target,
        volatility_window=volatility_window,
        max_leverage=max_leverage,
    )
    suffix = f"_{base_tag}" if base_tag else ""
    output_path = PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}{suffix}_phase4_sweep.csv"
    results.to_csv(output_path, index=False)

    baseline_mask = (
        (results["transaction_cost_bps"] == 0.0)
        & (results["signal_threshold_bps"] == 0.0)
    )
    baseline_row = results.loc[baseline_mask].iloc[0].to_dict() if baseline_mask.any() else None
    best_row = results.iloc[0].to_dict() if not results.empty else None
    return {
        "symbol": symbol,
        "symbol_key": _symbol_key(symbol),
        "forecast_source": forecast_source,
        "forecast_source_label": _forecast_source_label(forecast_source),
        "threshold_bps_values": thresholds,
        "transaction_cost_bps_values": costs,
        "cost_model": cost_model,
        "cost_model_label": cost_model_label(cost_model),
        "initial_capital": float(initial_capital),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "risk_free_daily_return": annual_to_daily_rate(annual_risk_free_rate),
        "fee_drag_convention": fee_drag_convention(cost_model),
        "volatility_target": volatility_target,
        "volatility_window": volatility_window,
        "max_leverage": max_leverage,
        "results": results,
        "output_path": _project_relative_path(output_path),
        "output_tag": base_tag,
        "baseline": baseline_row,
        "best": best_row,
    }


def format_strategy_sweep_summary(sweep: dict) -> str:
    results = sweep["results"]
    best = sweep["best"]
    baseline = sweep.get("baseline")
    lines = [
        f"Phase 4 sweep for {sweep['symbol']}",
        "-" * (18 + len(sweep["symbol"])),
        f"Output tag: {sweep['output_tag']}" if sweep["output_tag"] else "Output tag: baseline",
        f"Forecast source: {sweep['forecast_source_label']}",
        f"Cost model: {sweep['cost_model']} ({sweep['cost_model_label']})",
        f"Annual risk-free rate: {sweep['annual_risk_free_rate']:.6%}",
        f"Risk-free daily return: {sweep['risk_free_daily_return']:.8%}",
        f"Threshold grid (bps): {', '.join(f'{item:.2f}' for item in sweep['threshold_bps_values'])}",
        f"Cost grid (bps): {', '.join(f'{item:.2f}' for item in sweep['transaction_cost_bps_values'])}",
        f"Initial capital assumption: {sweep['initial_capital']:.2f}",
        f"Fee drag convention: {sweep['fee_drag_convention']}",
        f"Volatility target: {sweep['volatility_target']:.2%}" if sweep["volatility_target"] else "Volatility target: disabled",
        f"Volatility window: {sweep['volatility_window']}",
        f"Max leverage: {sweep['max_leverage']:.2f}",
        f"Saved sweep CSV: {sweep['output_path']}",
    ]
    if best:
        lines.extend(
            [
                "",
                "Best configuration by strategy Sharpe:",
                f"- Threshold (bps): {best['signal_threshold_bps']:.2f}",
                f"- Cost (bps): {best['transaction_cost_bps']:.2f}",
                f"- Strategy total return: {best['strategy_total_return']:.6%}",
                f"- Strategy Sharpe: {best['strategy_sharpe']:.6f}",
                f"- Strategy max drawdown: {best['strategy_max_drawdown']:.6%}",
                f"- Strategy VaR 95%: {best['strategy_var_95']:.6%}",
                f"- Strategy CVaR 95%: {best['strategy_cvar_95']:.6%}",
                f"- Buy-and-hold total return: {best['buy_hold_total_return']:.6%}",
                f"- Buy-and-hold Sharpe: {best['buy_hold_sharpe']:.6f}",
                f"- Return delta vs buy-and-hold: {best['strategy_vs_buy_hold_return_delta']:.6%}",
                f"- Sharpe delta vs buy-and-hold: {best['strategy_vs_buy_hold_sharpe_delta']:.6f}",
                "",
                "Top 5 rows:",
            ]
        )
    if baseline:
        lines.extend(
            [
                "",
                "Baseline configuration:",
                f"- Threshold (bps): {baseline['signal_threshold_bps']:.2f}",
                f"- Cost (bps): {baseline['transaction_cost_bps']:.2f}",
                f"- Strategy total return: {baseline['strategy_total_return']:.6%}",
                f"- Strategy Sharpe: {baseline['strategy_sharpe']:.6f}",
                f"- Strategy VaR 95%: {baseline['strategy_var_95']:.6%}",
                f"- Strategy CVaR 95%: {baseline['strategy_cvar_95']:.6%}",
            ]
        )
    for idx, row in results.head(5).iterrows():
        lines.append(
            f"{idx + 1}. threshold={row['signal_threshold_bps']:.2f}bps, "
            f"cost={row['transaction_cost_bps']:.2f}bps, "
            f"return={row['strategy_total_return']:.6%}, "
            f"sharpe={row['strategy_sharpe']:.6f}, "
            f"drawdown={row['strategy_max_drawdown']:.6%}"
        )
    return "\n".join(lines)


def write_strategy_sweep_report(sweep: dict) -> Path:
    results = sweep["results"]
    best = sweep["best"]
    baseline = sweep.get("baseline")
    suffix = f"_{sweep['output_tag']}" if sweep["output_tag"] else ""
    report_path = PROJECT_ROOT / "reports" / f"phase4_sweep_{sweep['symbol_key']}{suffix}.md"

    lines = [
        f"# Phase 4 Sweep: {sweep['symbol']}",
        "",
        f"- Output tag: `{sweep['output_tag']}`" if sweep["output_tag"] else "- Output tag: `baseline`",
        f"- Forecast source: `{sweep['forecast_source_label']}`",
        f"- Cost model: `{sweep['cost_model']}` ({sweep['cost_model_label']})",
        f"- Annual risk-free rate: `{sweep['annual_risk_free_rate']:.6%}`",
        f"- Risk-free daily return: `{sweep['risk_free_daily_return']:.8%}`",
        f"- Threshold grid (bps): `{', '.join(f'{item:.2f}' for item in sweep['threshold_bps_values'])}`",
        f"- Cost grid (bps): `{', '.join(f'{item:.2f}' for item in sweep['transaction_cost_bps_values'])}`",
        f"- Initial capital assumption: `{sweep['initial_capital']:.2f}`",
        f"- Fee drag convention: {sweep['fee_drag_convention']}",
        f"- Volatility target: `{sweep['volatility_target']:.2%}`"
        if sweep["volatility_target"]
        else "- Volatility target: `disabled`",
        f"- Volatility window: `{sweep['volatility_window']}`",
        f"- Max leverage: `{sweep['max_leverage']:.2f}`",
        f"- Sweep CSV: `{_project_relative_path(sweep['output_path'])}`",
        "",
    ]

    if best:
        lines.extend(
            [
                "## Best Configuration",
                "",
                f"- Threshold (bps): `{best['signal_threshold_bps']:.2f}`",
                f"- Cost (bps): `{best['transaction_cost_bps']:.2f}`",
                f"- Strategy total return: `{best['strategy_total_return']:.6%}`",
                f"- Strategy Sharpe: `{best['strategy_sharpe']:.6f}`",
                f"- Strategy max drawdown: `{best['strategy_max_drawdown']:.6%}`",
                f"- Strategy VaR 95%: `{best['strategy_var_95']:.6%}`",
                f"- Strategy CVaR 95%: `{best['strategy_cvar_95']:.6%}`",
                f"- Strategy VaR 99%: `{best['strategy_var_99']:.6%}`",
                f"- Strategy CVaR 99%: `{best['strategy_cvar_99']:.6%}`",
                f"- Buy-and-hold total return: `{best['buy_hold_total_return']:.6%}`",
                f"- Buy-and-hold Sharpe: `{best['buy_hold_sharpe']:.6f}`",
                f"- Buy-and-hold VaR 95%: `{best['buy_hold_var_95']:.6%}`",
                f"- Buy-and-hold CVaR 95%: `{best['buy_hold_cvar_95']:.6%}`",
                f"- Return delta vs buy-and-hold: `{best['strategy_vs_buy_hold_return_delta']:.6%}`",
                f"- Sharpe delta vs buy-and-hold: `{best['strategy_vs_buy_hold_sharpe_delta']:.6f}`",
                "",
            ]
        )
    if baseline:
        lines.extend(
            [
                "## Baseline Configuration",
                "",
                f"- Threshold (bps): `{baseline['signal_threshold_bps']:.2f}`",
                f"- Cost (bps): `{baseline['transaction_cost_bps']:.2f}`",
                f"- Strategy total return: `{baseline['strategy_total_return']:.6%}`",
                f"- Strategy Sharpe: `{baseline['strategy_sharpe']:.6f}`",
                f"- Strategy VaR 95%: `{baseline['strategy_var_95']:.6%}`",
                f"- Strategy CVaR 95%: `{baseline['strategy_cvar_95']:.6%}`",
                "",
            ]
        )
    lines.extend(["## Top 5 Configurations", ""])
    if best:
        for idx, row in results.head(5).iterrows():
            lines.append(
                f"{idx + 1}. threshold `{row['signal_threshold_bps']:.2f}` bps, "
                f"cost `{row['transaction_cost_bps']:.2f}` bps, "
                f"return `{row['strategy_total_return']:.6%}`, "
                f"Sharpe `{row['strategy_sharpe']:.6f}`, "
                f"drawdown `{row['strategy_max_drawdown']:.6%}`"
            )
    lines.extend(["", "## Risk-Free Rate Notes", ""])
    lines.append("- Cash earns the configured constant daily risk-free return.")
    lines.append("- Strategy and buy-and-hold Sharpe ratios are excess-return Sharpe ratios.")
    lines.extend(["", "## Fee Model Notes", ""])
    for note in fee_model_limitations(sweep["cost_model"], mixed_markets=False):
        lines.append(f"- {note}")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _validation_output_tag(output_tag: str | None, forecast_source: str = "classical", cost_model: str = "futu-fixed") -> str:
    if output_tag:
        return output_tag if "val" in output_tag.lower() else f"{output_tag}_valtest"
    default_tag = _phase4_default_output_tag(forecast_source, cost_model)
    if default_tag:
        return f"{default_tag}_valtest"
    return "valtest"


def _metric_row(summary: dict, prefix: str) -> dict:
    return {
        f"{prefix}_rows": summary["test_rows"],
        f"{prefix}_start_date": summary["start_date"],
        f"{prefix}_end_date": summary["end_date"],
        f"{prefix}_trade_count": summary["trade_count"],
        f"{prefix}_cost_model": summary["cost_model"],
        f"{prefix}_annual_risk_free_rate": summary["annual_risk_free_rate"],
        f"{prefix}_risk_free_daily_return": summary["risk_free_daily_return"],
        f"{prefix}_exposure_ratio": summary["exposure_ratio"],
        f"{prefix}_average_cash_weight": summary["average_cash_weight"],
        f"{prefix}_total_turnover": summary["total_turnover"],
        f"{prefix}_transaction_cost_paid": summary["transaction_cost_paid"],
        f"{prefix}_strategy_total_return": summary["strategy_total_return"],
        f"{prefix}_strategy_annual_return": summary["strategy_annual_return"],
        f"{prefix}_strategy_annual_volatility": summary["strategy_annual_volatility"],
        f"{prefix}_strategy_sharpe": summary["strategy_sharpe"],
        f"{prefix}_strategy_max_drawdown": summary["strategy_max_drawdown"],
        f"{prefix}_strategy_var_95": summary["strategy_var_95"],
        f"{prefix}_strategy_cvar_95": summary["strategy_cvar_95"],
        f"{prefix}_strategy_var_99": summary["strategy_var_99"],
        f"{prefix}_strategy_cvar_99": summary["strategy_cvar_99"],
        f"{prefix}_buy_hold_total_return": summary["buy_hold_total_return"],
        f"{prefix}_buy_hold_annual_return": summary["buy_hold_annual_return"],
        f"{prefix}_buy_hold_annual_volatility": summary["buy_hold_annual_volatility"],
        f"{prefix}_buy_hold_sharpe": summary["buy_hold_sharpe"],
        f"{prefix}_buy_hold_max_drawdown": summary["buy_hold_max_drawdown"],
        f"{prefix}_buy_hold_var_95": summary["buy_hold_var_95"],
        f"{prefix}_buy_hold_cvar_95": summary["buy_hold_cvar_95"],
        f"{prefix}_buy_hold_var_99": summary["buy_hold_var_99"],
        f"{prefix}_buy_hold_cvar_99": summary["buy_hold_cvar_99"],
        f"{prefix}_return_delta_vs_buy_hold": summary["strategy_vs_buy_hold_return_delta"],
        f"{prefix}_sharpe_delta_vs_buy_hold": summary["strategy_vs_buy_hold_sharpe_delta"],
    }


def run_validation_strategy_sweep(
    symbol: str,
    threshold_bps_values: list[float] | None = None,
    transaction_cost_bps_values: list[float] | None = None,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    volatility_target: float | None = None,
    volatility_window: int = 20,
    max_leverage: float = 1.0,
    validation_ratio: float = 0.5,
    selection_metric: str = "sharpe",
    output_tag: str | None = None,
    forecast_source: str = "classical",
) -> dict:
    pd = _require_module("pandas", "pip install -r requirements.txt")

    if selection_metric != "sharpe":
        raise ValueError("Only selection_metric='sharpe' is currently supported.")

    forecast_source = _normalize_forecast_source(forecast_source)
    thresholds = threshold_bps_values or [0.0, 5.0, 10.0, 20.0]
    cost_model = normalize_cost_model(cost_model)
    costs = transaction_cost_bps_values or [0.0, 5.0, 10.0]
    if cost_model != "simple-bps":
        costs = [float(costs[0]) if costs else 0.0]
    source_df, source_path = _load_forecast_eval(symbol, forecast_source=forecast_source)
    validation_df, test_df = split_forecast_eval_frame(
        source_df,
        symbol=symbol,
        validation_ratio=validation_ratio,
    )

    rows: list[dict] = []
    validation_summaries: list[dict] = []
    for threshold in thresholds:
        for cost in costs:
            validation_summary, _ = _evaluate_strategy_frame(
                df=validation_df,
                symbol=symbol,
                transaction_cost_bps=cost,
                cost_model=cost_model,
                initial_capital=initial_capital,
                annual_risk_free_rate=annual_risk_free_rate,
                signal_threshold_bps=threshold,
                volatility_target=volatility_target,
                volatility_window=volatility_window,
                max_leverage=max_leverage,
                period_label="validation",
                use_full_sample_vol_fallback=False,
            )
            validation_summaries.append(validation_summary)
            rows.append(
                {
                    "symbol": symbol,
                    "forecast_source": forecast_source,
                    "forecast_source_label": _forecast_source_label(forecast_source),
                    "forecast_eval_path": _project_relative_path(source_path),
                    "selected": False,
                    "selection_metric": selection_metric,
                    "validation_ratio": float(validation_ratio),
                    "signal_threshold_bps": float(threshold),
                    "transaction_cost_bps": float(cost),
                    "cost_model": cost_model,
                    "initial_capital": float(initial_capital),
                    "annual_risk_free_rate": float(annual_risk_free_rate),
                    "risk_free_daily_return": annual_to_daily_rate(annual_risk_free_rate),
                    "volatility_target": None if volatility_target is None else float(volatility_target),
                    "volatility_window": int(volatility_window),
                    "max_leverage": float(max_leverage),
                    **_metric_row(validation_summary, "validation"),
                }
            )

    results = pd.DataFrame(rows)
    results = results.sort_values(
        by=[
            "validation_strategy_sharpe",
            "validation_strategy_total_return",
            "validation_strategy_max_drawdown",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    if results.empty:
        raise ValueError(f"No validation sweep rows were produced for {symbol}.")

    selected_row = results.iloc[0]
    selected_validation_summary = validation_summaries[
        next(
            idx
            for idx, item in enumerate(validation_summaries)
            if float(item["signal_threshold_bps"]) == float(selected_row["signal_threshold_bps"])
            and float(item["transaction_cost_bps"]) == float(selected_row["transaction_cost_bps"])
        )
    ]
    selected_test_summary, selected_test_curve = _evaluate_strategy_frame(
        df=test_df,
        symbol=symbol,
        transaction_cost_bps=float(selected_row["transaction_cost_bps"]),
        cost_model=cost_model,
        initial_capital=initial_capital,
        annual_risk_free_rate=annual_risk_free_rate,
        signal_threshold_bps=float(selected_row["signal_threshold_bps"]),
        volatility_target=volatility_target,
        volatility_window=volatility_window,
        max_leverage=max_leverage,
        period_label="held_out_test",
        use_full_sample_vol_fallback=False,
    )
    selected_validation_summary["forecast_source"] = forecast_source
    selected_validation_summary["forecast_source_label"] = _forecast_source_label(forecast_source)
    selected_validation_summary["forecast_eval_path"] = _project_relative_path(source_path)
    selected_test_summary["forecast_source"] = forecast_source
    selected_test_summary["forecast_source_label"] = _forecast_source_label(forecast_source)
    selected_test_summary["forecast_eval_path"] = _project_relative_path(source_path)

    final_metric_values = _metric_row(selected_test_summary, "test")
    for column, value in final_metric_values.items():
        results[column] = None
        results.loc[0, column] = value
    results.loc[0, "selected"] = True

    final_tag = _validation_output_tag(output_tag, forecast_source=forecast_source, cost_model=cost_model)
    output_path = PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}_{final_tag}_phase4_sweep.csv"
    results.to_csv(output_path, index=False)

    curve_path = PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}_{final_tag}_selected_test_curve.csv"
    selected_test_curve.to_csv(curve_path, index=False)

    return {
        "symbol": symbol,
        "symbol_key": _symbol_key(symbol),
        "forecast_source": forecast_source,
        "forecast_source_label": _forecast_source_label(forecast_source),
        "forecast_eval_path": _project_relative_path(source_path),
        "threshold_bps_values": thresholds,
        "transaction_cost_bps_values": costs,
        "cost_model": cost_model,
        "cost_model_label": cost_model_label(cost_model),
        "initial_capital": float(initial_capital),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "risk_free_daily_return": annual_to_daily_rate(annual_risk_free_rate),
        "fee_drag_convention": fee_drag_convention(cost_model),
        "volatility_target": volatility_target,
        "volatility_window": volatility_window,
        "max_leverage": max_leverage,
        "validation_ratio": float(validation_ratio),
        "selection_metric": selection_metric,
        "results": results,
        "output_path": _project_relative_path(output_path),
        "selected_test_curve_path": _project_relative_path(curve_path),
        "output_tag": final_tag,
        "selected_validation": selected_validation_summary,
        "selected_test": selected_test_summary,
    }


def format_validation_strategy_sweep_summary(sweep: dict) -> str:
    validation = sweep["selected_validation"]
    test = sweep["selected_test"]
    lines = [
        f"Validation-aware Phase 4 sweep for {sweep['symbol']}",
        "-" * (37 + len(sweep["symbol"])),
        f"Output tag: {sweep['output_tag']}",
        f"Forecast source: {sweep['forecast_source_label']}",
        f"Cost model: {sweep['cost_model']} ({sweep['cost_model_label']})",
        f"Annual risk-free rate: {sweep['annual_risk_free_rate']:.6%}",
        f"Risk-free daily return: {sweep['risk_free_daily_return']:.8%}",
        f"Validation ratio: {sweep['validation_ratio']:.2f}",
        f"Validation sample: {validation['start_date']} to {validation['end_date']} ({validation['test_rows']} rows)",
        f"Held-out test sample: {test['start_date']} to {test['end_date']} ({test['test_rows']} rows)",
        f"Selection rule: validation Sharpe, then validation total return, then validation max drawdown",
        f"Selected threshold (bps): {validation['signal_threshold_bps']:.2f}",
        f"Selected cost (bps): {validation['transaction_cost_bps']:.2f}",
        f"Initial capital assumption: {sweep['initial_capital']:.2f}",
        f"Fee drag convention: {sweep['fee_drag_convention']}",
        f"Selected volatility target: {validation['volatility_target']:.2%}"
        if validation["volatility_target"]
        else "Selected volatility target: disabled",
        f"Validation strategy total return: {validation['strategy_total_return']:.6%}",
        f"Validation strategy Sharpe: {validation['strategy_sharpe']:.6f}",
        f"Validation max drawdown: {validation['strategy_max_drawdown']:.6%}",
        f"Validation strategy VaR 95%: {validation['strategy_var_95']:.6%}",
        f"Validation strategy CVaR 95%: {validation['strategy_cvar_95']:.6%}",
        f"Held-out strategy total return: {test['strategy_total_return']:.6%}",
        f"Held-out buy-hold total return: {test['buy_hold_total_return']:.6%}",
        f"Held-out strategy Sharpe: {test['strategy_sharpe']:.6f}",
        f"Held-out buy-hold Sharpe: {test['buy_hold_sharpe']:.6f}",
        f"Held-out strategy VaR 95%: {test['strategy_var_95']:.6%}",
        f"Held-out strategy CVaR 95%: {test['strategy_cvar_95']:.6%}",
        f"Held-out buy-hold VaR 95%: {test['buy_hold_var_95']:.6%}",
        f"Held-out buy-hold CVaR 95%: {test['buy_hold_cvar_95']:.6%}",
        f"Held-out return delta vs buy-hold: {test['strategy_vs_buy_hold_return_delta']:.6%}",
        f"Held-out Sharpe delta vs buy-hold: {test['strategy_vs_buy_hold_sharpe_delta']:.6f}",
        f"Saved validation sweep CSV: {sweep['output_path']}",
        f"Saved selected test curve CSV: {sweep['selected_test_curve_path']}",
    ]
    if test["strategy_total_return"] < test["buy_hold_total_return"]:
        lines.append("Interpretation: selected strategy underperformed same-period buy-and-hold on total return.")
    return "\n".join(lines)


def write_validation_strategy_sweep_report(sweep: dict) -> Path:
    validation = sweep["selected_validation"]
    test = sweep["selected_test"]
    report_path = PROJECT_ROOT / "reports" / f"phase4_validation_sweep_{sweep['symbol_key']}_{sweep['output_tag']}.md"

    lines = [
        f"# Validation-Aware Phase 4 Sweep: {sweep['symbol']}",
        "",
        "## Design",
        "",
        f"- Output tag: `{sweep['output_tag']}`",
        f"- Forecast source: `{sweep['forecast_source_label']}`",
        f"- Forecast evaluation CSV: `{sweep['forecast_eval_path']}`",
        f"- Cost model: `{sweep['cost_model']}` ({sweep['cost_model_label']})",
        f"- Annual risk-free rate: `{sweep['annual_risk_free_rate']:.6%}`",
        f"- Risk-free daily return: `{sweep['risk_free_daily_return']:.8%}`",
        f"- Initial capital assumption: `{sweep['initial_capital']:.2f}`",
        f"- Fee drag convention: {sweep['fee_drag_convention']}",
        f"- Validation ratio: `{sweep['validation_ratio']:.2f}`",
        f"- Selection rule: validation Sharpe, then validation total return, then validation max drawdown.",
        f"- Validation sample: `{validation['start_date']}` to `{validation['end_date']}` (`{validation['test_rows']}` rows)",
        f"- Held-out test sample: `{test['start_date']}` to `{test['end_date']}` (`{test['test_rows']}` rows)",
        f"- Sweep CSV: `{_project_relative_path(sweep['output_path'])}`",
        f"- Selected test curve CSV: `{_project_relative_path(sweep['selected_test_curve_path'])}`",
        "",
        "## Selected Configuration",
        "",
        f"- Signal threshold (bps): `{validation['signal_threshold_bps']:.2f}`",
        f"- Transaction cost (bps): `{validation['transaction_cost_bps']:.2f}`",
        f"- Volatility target: `{validation['volatility_target']:.2%}`"
        if validation["volatility_target"]
        else "- Volatility target: `disabled`",
        f"- Volatility window: `{validation['volatility_window']}`",
        f"- Max leverage: `{validation['max_leverage']:.2f}`",
        "",
        "## Validation Metrics",
        "",
        f"- Strategy total return: `{validation['strategy_total_return']:.6%}`",
        f"- Strategy annual return: `{validation['strategy_annual_return']:.6%}`",
        f"- Strategy annual volatility: `{validation['strategy_annual_volatility']:.6%}`",
        f"- Strategy Sharpe: `{validation['strategy_sharpe']:.6f}`",
        f"- Strategy max drawdown: `{validation['strategy_max_drawdown']:.6%}`",
        f"- Strategy VaR 95%: `{validation['strategy_var_95']:.6%}`",
        f"- Strategy CVaR 95%: `{validation['strategy_cvar_95']:.6%}`",
        f"- Strategy VaR 99%: `{validation['strategy_var_99']:.6%}`",
        f"- Strategy CVaR 99%: `{validation['strategy_cvar_99']:.6%}`",
        f"- Buy-and-hold total return: `{validation['buy_hold_total_return']:.6%}`",
        f"- Buy-and-hold Sharpe: `{validation['buy_hold_sharpe']:.6f}`",
        f"- Buy-and-hold VaR 95%: `{validation['buy_hold_var_95']:.6%}`",
        f"- Buy-and-hold CVaR 95%: `{validation['buy_hold_cvar_95']:.6%}`",
        "",
        "## Held-Out Test Metrics",
        "",
        f"- Strategy total return: `{test['strategy_total_return']:.6%}`",
        f"- Strategy annual return: `{test['strategy_annual_return']:.6%}`",
        f"- Strategy annual volatility: `{test['strategy_annual_volatility']:.6%}`",
        f"- Strategy Sharpe: `{test['strategy_sharpe']:.6f}`",
        f"- Strategy max drawdown: `{test['strategy_max_drawdown']:.6%}`",
        f"- Strategy VaR 95%: `{test['strategy_var_95']:.6%}`",
        f"- Strategy CVaR 95%: `{test['strategy_cvar_95']:.6%}`",
        f"- Strategy VaR 99%: `{test['strategy_var_99']:.6%}`",
        f"- Strategy CVaR 99%: `{test['strategy_cvar_99']:.6%}`",
        f"- Buy-and-hold total return: `{test['buy_hold_total_return']:.6%}`",
        f"- Buy-and-hold annual return: `{test['buy_hold_annual_return']:.6%}`",
        f"- Buy-and-hold annual volatility: `{test['buy_hold_annual_volatility']:.6%}`",
        f"- Buy-and-hold Sharpe: `{test['buy_hold_sharpe']:.6f}`",
        f"- Buy-and-hold max drawdown: `{test['buy_hold_max_drawdown']:.6%}`",
        f"- Buy-and-hold VaR 95%: `{test['buy_hold_var_95']:.6%}`",
        f"- Buy-and-hold CVaR 95%: `{test['buy_hold_cvar_95']:.6%}`",
        f"- Buy-and-hold VaR 99%: `{test['buy_hold_var_99']:.6%}`",
        f"- Buy-and-hold CVaR 99%: `{test['buy_hold_cvar_99']:.6%}`",
        f"- Return delta vs buy-and-hold: `{test['strategy_vs_buy_hold_return_delta']:.6%}`",
        f"- Sharpe delta vs buy-and-hold: `{test['strategy_vs_buy_hold_sharpe_delta']:.6f}`",
        "",
        "## Interpretation",
        "",
    ]
    if test["strategy_total_return"] < test["buy_hold_total_return"]:
        lines.append("- The selected strategy underperformed same-period buy-and-hold on held-out total return.")
    else:
        lines.append("- The selected strategy outperformed same-period buy-and-hold on held-out total return.")
    lines.extend(["", "## Risk-Free Rate Notes", ""])
    lines.append("- Cash earns the configured constant daily risk-free return.")
    lines.append("- Strategy and buy-and-hold Sharpe ratios are excess-return Sharpe ratios.")
    lines.extend(["", "## Fee Model Notes", ""])
    for note in fee_model_limitations(sweep["cost_model"], mixed_markets=False):
        lines.append(f"- {note}")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
