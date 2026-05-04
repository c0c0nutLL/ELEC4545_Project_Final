from __future__ import annotations

import warnings
from pathlib import Path

from elec4545_project.backtesting import DEFAULT_ANNUAL_RISK_FREE_RATE, annual_to_daily_rate
from elec4545_project.diagnostics import build_return_features, feature_columns
from elec4545_project.market_data import load_market_csv, primary_symbol, resolve_price_column, scope_symbols
from elec4545_project.transaction_costs import (
    TransactionCostCalculator,
    cost_model_label,
    cost_model_slug,
    fee_drag_convention,
    fee_model_limitations,
    market_for_symbol,
    normalize_cost_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRADING_DAYS_PER_YEAR = 252
DEFAULT_FACTOR_MEAN_MODEL = "auto-arima-family"
DEFAULT_FACTOR_VOL_MODEL = "auto-arch-family"
DEFAULT_ALLOCATION_MODE = "risk-adjusted"
DEFAULT_SELECTION_CRITERION = "bic"
DEFAULT_MAX_AR_ORDER = 1
DEFAULT_MAX_MA_ORDER = 1


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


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


def _symbol_key(symbol: str) -> str:
    return symbol.replace(".", "_")


def _tag_slug(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    if not text:
        text = "0"
    return text.replace("-", "neg").replace(".", "p")


def _project_relative_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _model_slug(value: str) -> str:
    mapping = {
        "ar1": "ar1",
        "auto-arima-family": "arimafam",
        "none": "none",
        "arch": "arch",
        "garch": "garch",
        "auto-arch-family": "archfam",
        "positive": "positive",
        "risk-adjusted": "riskadj",
        "aic": "aic",
        "bic": "bic",
        "aicc": "aicc",
    }
    return mapping.get(value, value.replace("-", ""))


def _mean_model_label(order: tuple[int, int, int]) -> str:
    p, d, q = order
    if d == 0 and q == 0 and p > 0:
        return f"AR({p})"
    if d == 0 and p == 0 and q > 0:
        return f"MA({q})"
    if d == 0 and p > 0 and q > 0:
        return f"ARMA({p},{q})"
    return f"ARIMA({p},{d},{q})"


def _criterion_value(result, selection_criterion: str) -> float | None:
    value = getattr(result, selection_criterion, None)
    if value is None and selection_criterion == "aicc":
        value = getattr(result, "aic", None)
    if value is None:
        return None
    return float(value)


def default_portfolio_symbols() -> list[str]:
    return [item["symbol"] for item in scope_symbols()]


def default_output_tag(
    symbols: list[str],
    n_factors: int,
    train_window: int,
    transaction_cost_bps: float,
    slippage_bps: float,
    cost_model: str = "futu-fixed",
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    factor_mean_model: str = DEFAULT_FACTOR_MEAN_MODEL,
    factor_vol_model: str = DEFAULT_FACTOR_VOL_MODEL,
    allocation_mode: str = DEFAULT_ALLOCATION_MODE,
    max_ar_order: int = DEFAULT_MAX_AR_ORDER,
    max_ma_order: int = DEFAULT_MAX_MA_ORDER,
) -> str:
    normalized_cost_model = normalize_cost_model(cost_model)
    cost_part = (
        f"tc{_tag_slug(transaction_cost_bps)}"
        if normalized_cost_model == "simple-bps"
        else f"cost{cost_model_slug(normalized_cost_model)}"
    )
    tag = (
        f"{len(symbols)}assets_"
        f"pca{n_factors}_"
        f"win{train_window}_"
        f"{cost_part}_"
        f"slip{_tag_slug(slippage_bps)}_"
        f"mean{_model_slug(factor_mean_model)}p{max_ar_order}q{max_ma_order}_"
        f"vol{_model_slug(factor_vol_model)}_"
        f"alloc{_model_slug(allocation_mode)}"
    )
    if float(annual_risk_free_rate) != DEFAULT_ANNUAL_RISK_FREE_RATE:
        tag = f"{tag}_rf{_tag_slug(float(annual_risk_free_rate) * 100)}pct"
    return tag


def _output_path(stem: str, output_tag: str, suffix: str = ".csv") -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"{stem}_{output_tag}{suffix}"


def _report_path(stem: str, output_tag: str) -> Path:
    return PROJECT_ROOT / "reports" / f"{stem}_{output_tag}.md"


def build_aligned_return_panel(symbols: list[str]):
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")

    frames = []
    price_columns: dict[str, str] = {}
    for symbol in symbols:
        raw = load_market_csv(symbol)
        price_column = resolve_price_column(raw)
        price_columns[symbol] = price_column
        work = raw[["Date", price_column]].copy()
        work = work.rename(columns={price_column: symbol})
        work[symbol] = pd.to_numeric(work[symbol], errors="coerce")
        work[f"{symbol}_log_return"] = np.log(work[symbol] / work[symbol].shift(1))
        frames.append(work[["Date", f"{symbol}_log_return"]])

    panel = frames[0]
    for frame in frames[1:]:
        panel = panel.merge(frame, on="Date", how="inner")

    rename_map = {f"{symbol}_log_return": symbol for symbol in symbols}
    panel = panel.rename(columns=rename_map).dropna().sort_values("Date").reset_index(drop=True)
    return panel, price_columns


def build_aligned_price_panel(symbols: list[str], price_columns: dict[str, str] | None = None):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    frames = []
    for symbol in symbols:
        raw = load_market_csv(symbol)
        price_column = price_columns.get(symbol) if price_columns else resolve_price_column(raw)
        work = raw[["Date", price_column]].copy()
        work = work.rename(columns={price_column: symbol})
        work[symbol] = pd.to_numeric(work[symbol], errors="coerce")
        frames.append(work)

    panel = frames[0]
    for frame in frames[1:]:
        panel = panel.merge(frame, on="Date", how="inner")
    return panel.dropna().sort_values("Date").reset_index(drop=True)


def _build_aligned_primary_baseline(
    symbol: str,
    portfolio_test_dates,
    transaction_cost_bps: float,
    slippage_bps: float,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")
    pipeline_mod = __import__("sklearn.pipeline", fromlist=["Pipeline"])
    preprocessing_mod = __import__("sklearn.preprocessing", fromlist=["StandardScaler"])
    linear_mod = __import__("sklearn.linear_model", fromlist=["Ridge"])

    aligned_dates = pd.DatetimeIndex(pd.to_datetime(portfolio_test_dates), name="realized_date").sort_values().unique()
    if aligned_dates.empty:
        raise ValueError("Portfolio test dates are empty; cannot align the primary baseline.")

    feature_frame = build_return_features(symbol).copy()
    feature_frame["realized_date"] = feature_frame["Date"].shift(-1)
    predictor_columns = feature_columns()
    required_columns = predictor_columns + ["Date", "realized_date", "target_log_return"]
    clean = feature_frame.dropna(subset=required_columns).reset_index(drop=True)
    if clean.empty:
        raise ValueError(f"No usable feature rows found for primary baseline {symbol}.")

    train_df = clean.loc[clean["realized_date"] < aligned_dates.min()].copy()
    if len(train_df) < 50:
        raise ValueError(
            f"Not enough pre-test rows to align the primary baseline {symbol} to the portfolio sample. "
            f"Found only {len(train_df)} training rows before {aligned_dates.min().strftime('%Y-%m-%d')}."
        )

    indexed = (
        clean.drop_duplicates(subset=["realized_date"], keep="last")
        .set_index("realized_date")
        .sort_index()
    )
    test_df = indexed.reindex(aligned_dates)
    test_df.index.name = "realized_date"
    test_df = test_df.reset_index()
    missing_dates = test_df.loc[test_df["Date"].isna(), "realized_date"].dt.strftime("%Y-%m-%d").tolist()
    if missing_dates:
        preview = ", ".join(missing_dates[:5])
        if len(missing_dates) > 5:
            preview += ", ..."
        raise ValueError(
            f"Primary baseline {symbol} is missing {len(missing_dates)} portfolio test dates: {preview}"
        )

    model = pipeline_mod.Pipeline(
        [
            ("scale", preprocessing_mod.StandardScaler()),
            ("ridge", linear_mod.Ridge(alpha=1.0)),
        ]
    )
    model.fit(train_df[predictor_columns], train_df["target_log_return"])

    predicted_log_return = model.predict(test_df[predictor_columns])
    actual_simple_return = np.expm1(test_df["target_log_return"].to_numpy())
    strategy_weight = (predicted_log_return > 0.0).astype(float)
    risk_free_daily_return = annual_to_daily_rate(annual_risk_free_rate)
    cash_weight = np.maximum(0.0, 1.0 - strategy_weight)
    weight_change = np.diff(strategy_weight, prepend=0.0)
    position_change = np.abs(weight_change)
    calculator = TransactionCostCalculator(
        cost_model=cost_model,
        transaction_cost_bps=transaction_cost_bps,
        initial_capital=initial_capital,
    )
    transaction_cost_rows = []
    for row_idx, position_delta in enumerate(weight_change):
        direction = "buy" if position_delta > 0.0 else "sell" if position_delta < 0.0 else "none"
        estimate = calculator.estimate(
            symbol=symbol,
            date_value=test_df.iloc[row_idx]["realized_date"],
            direction=direction,
            trade_notional=abs(float(position_delta)) * initial_capital,
            price=float(test_df.iloc[row_idx]["price"]),
        )
        transaction_cost_rows.append(estimate.fee_drag)
    transaction_cost = np.asarray(transaction_cost_rows, dtype=float)
    slippage_cost = position_change * (slippage_bps / 10000.0)
    strategy_gross_return = strategy_weight * actual_simple_return + cash_weight * risk_free_daily_return
    strategy_net_return = strategy_gross_return - transaction_cost - slippage_cost
    strategy_excess_return = strategy_net_return - risk_free_daily_return
    buy_hold_excess_return = actual_simple_return - risk_free_daily_return
    strategy_equity = np.cumprod(1.0 + strategy_net_return)
    buy_hold_equity = np.cumprod(1.0 + actual_simple_return)

    return {
        "symbol": symbol,
        "test_rows": int(len(test_df)),
        "test_start_date": test_df["realized_date"].min().strftime("%Y-%m-%d"),
        "test_end_date": test_df["realized_date"].max().strftime("%Y-%m-%d"),
        "aligned_to_portfolio_test_dates": True,
        "cost_model": cost_model,
        "transaction_cost_bps": float(transaction_cost_bps),
        "slippage_bps": float(slippage_bps),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "risk_free_daily_return": float(risk_free_daily_return),
        "trade_count": int(position_change.sum()),
        "exposure_ratio": float(strategy_weight.mean()),
        "average_cash_weight": float(cash_weight.mean()),
        "total_turnover": float(position_change.sum()),
        "transaction_cost_paid": float(transaction_cost.sum()),
        "slippage_cost_paid": float(slippage_cost.sum()),
        "strategy_total_return": float(strategy_equity[-1] - 1.0),
        "strategy_annual_return": _annualized_return(strategy_net_return, np),
        "strategy_annual_volatility": _annualized_volatility(strategy_net_return, np),
        "strategy_sharpe": _sharpe_ratio(strategy_excess_return, np),
        "strategy_max_drawdown": _max_drawdown(strategy_net_return, np),
        "strategy_var_95": _historical_var(strategy_net_return, np, 0.95),
        "strategy_cvar_95": _historical_cvar(strategy_net_return, np, 0.95),
        "strategy_var_99": _historical_var(strategy_net_return, np, 0.99),
        "strategy_cvar_99": _historical_cvar(strategy_net_return, np, 0.99),
        "buy_hold_total_return": float(buy_hold_equity[-1] - 1.0),
        "buy_hold_annual_return": _annualized_return(actual_simple_return, np),
        "buy_hold_annual_volatility": _annualized_volatility(actual_simple_return, np),
        "buy_hold_sharpe": _sharpe_ratio(buy_hold_excess_return, np),
        "buy_hold_max_drawdown": _max_drawdown(actual_simple_return, np),
        "buy_hold_var_95": _historical_var(actual_simple_return, np, 0.95),
        "buy_hold_cvar_95": _historical_cvar(actual_simple_return, np, 0.95),
        "buy_hold_var_99": _historical_var(actual_simple_return, np, 0.99),
        "buy_hold_cvar_99": _historical_cvar(actual_simple_return, np, 0.99),
    }


def _fit_ar1_forecast(series, np) -> tuple[float, float, float]:
    values = np.asarray(series, dtype=float)
    if len(values) < 3:
        fallback = float(values[-1]) if len(values) else 0.0
        return fallback, 0.0, 1.0

    x = values[:-1]
    y = values[1:]
    design = np.column_stack([np.ones(len(x)), x])
    coeffs, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    intercept = float(coeffs[0])
    phi = float(coeffs[1])
    forecast = float(intercept + phi * values[-1])
    return forecast, intercept, phi


def _adf_pvalue(series, tsa) -> float | None:
    values = [float(item) for item in series]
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
    allow_differencing: bool,
    max_ar_order: int,
    max_ma_order: int,
) -> list[tuple[int, int, int]]:
    d_values = [0]
    if allow_differencing and adf_pvalue is not None and adf_pvalue > 0.05:
        d_values = [1]

    orders: list[tuple[int, int, int]] = []
    for d_value in d_values:
        for p_order in range(0, max_ar_order + 1):
            for q_order in range(0, max_ma_order + 1):
                orders.append((p_order, d_value, q_order))
    return list(dict.fromkeys(orders))


def _fit_factor_mean_forecast(
    series,
    np,
    tsa,
    arima_mod,
    factor_mean_model: str,
    selection_criterion: str,
    allow_differencing: bool,
    max_ar_order: int,
    max_ma_order: int,
) -> dict:
    values = np.asarray(series, dtype=float)
    fallback_forecast = float(values[-1]) if len(values) else 0.0
    fallback_residuals = values - np.mean(values) if len(values) else np.asarray([0.0], dtype=float)

    if factor_mean_model == "ar1":
        forecast, intercept, phi = _fit_ar1_forecast(values, np)
        residuals = values[1:] - (intercept + phi * values[:-1]) if len(values) > 1 else np.asarray([0.0])
        return {
            "forecast": float(forecast),
            "model_label": "AR(1)",
            "order": (1, 0, 0),
            "criterion_value": None,
            "adf_pvalue": _adf_pvalue(values, tsa),
            "residuals": np.asarray(residuals, dtype=float),
        }

    adf_pvalue = _adf_pvalue(values, tsa)
    best_model = None
    best_metric = None
    best_result = None

    for order in _candidate_orders(
        adf_pvalue=adf_pvalue,
        allow_differencing=allow_differencing,
        max_ar_order=max_ar_order,
        max_ma_order=max_ma_order,
    ):
        trend = "n" if order[1] > 0 else "c"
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
        except Exception:
            continue

        metric = _criterion_value(result, selection_criterion)
        if metric is None:
            continue
        if best_metric is None or metric < best_metric:
            best_metric = metric
            best_model = order
            best_result = result

    if best_result is None or best_model is None:
        return {
            "forecast": fallback_forecast,
            "model_label": "naive_last_value",
            "order": (0, 0, 0),
            "criterion_value": None,
            "adf_pvalue": adf_pvalue,
            "residuals": np.asarray(fallback_residuals, dtype=float),
        }

    forecast = float(np.asarray(best_result.forecast(steps=1), dtype=float).reshape(-1)[0])
    residuals = np.asarray(best_result.resid, dtype=float)
    residuals = residuals[~np.isnan(residuals)]
    if len(residuals) == 0:
        residuals = np.asarray(fallback_residuals, dtype=float)

    return {
        "forecast": forecast,
        "model_label": _mean_model_label(best_model),
        "order": best_model,
        "criterion_value": float(best_metric),
        "adf_pvalue": adf_pvalue,
        "residuals": residuals,
    }


def _fit_factor_volatility_forecast(
    residuals,
    np,
    factor_vol_model: str,
    selection_criterion: str,
) -> dict:
    residuals_array = np.asarray(residuals, dtype=float)
    residuals_array = residuals_array[~np.isnan(residuals_array)]
    fallback_variance = float(np.var(residuals_array, ddof=1)) if len(residuals_array) > 1 else 0.0

    if factor_vol_model == "none":
        return {
            "variance_forecast": fallback_variance,
            "model_label": "none",
            "criterion_value": None,
        }

    if len(residuals_array) < 20 or np.allclose(residuals_array, residuals_array[0]):
        return {
            "variance_forecast": fallback_variance,
            "model_label": "fallback_sample_variance",
            "criterion_value": None,
        }

    arch_mod = _require_module("arch", "pip install -r requirements.txt")
    scaled_residuals = residuals_array * 100.0
    criterion_name = "aic" if selection_criterion == "aicc" else selection_criterion

    if factor_vol_model == "arch":
        candidates = [("ARCH(1)", "ARCH", 1, 0)]
    elif factor_vol_model == "garch":
        candidates = [("GARCH(1,1)", "GARCH", 1, 1)]
    else:
        candidates = [
            ("ARCH(1)", "ARCH", 1, 0),
            ("GARCH(1,1)", "GARCH", 1, 1),
        ]

    best_result = None
    best_metric = None
    best_label = None

    for label, vol_name, p_order, q_order in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = arch_mod.arch_model(
                    scaled_residuals,
                    mean="Zero",
                    vol=vol_name,
                    p=p_order,
                    q=q_order,
                    rescale=False,
                )
                result = model.fit(disp="off")
        except Exception:
            continue

        metric = getattr(result, criterion_name, None)
        if metric is None:
            continue
        metric = float(metric)
        if best_metric is None or metric < best_metric:
            best_metric = metric
            best_result = result
            best_label = label

    if best_result is None or best_label is None:
        return {
            "variance_forecast": fallback_variance,
            "model_label": "fallback_sample_variance",
            "criterion_value": None,
        }

    variance_forecast = float(best_result.forecast(horizon=1, reindex=False).variance.values[-1, 0]) / (100.0 ** 2)
    return {
        "variance_forecast": variance_forecast,
        "model_label": best_label,
        "criterion_value": float(best_metric),
    }


def _project_asset_volatility(
    pca,
    standardized_train,
    factor_scores,
    factor_variance_forecasts,
    train_std,
    np,
):
    factor_variance_array = np.asarray(factor_variance_forecasts, dtype=float)
    if len(factor_variance_array) == 0:
        return np.asarray(train_std, dtype=float)

    reconstructed = pca.inverse_transform(factor_scores)
    residual_matrix = standardized_train - reconstructed
    if residual_matrix.shape[0] > 1:
        residual_var = residual_matrix.var(axis=0, ddof=1)
    else:
        residual_var = np.zeros(standardized_train.shape[1], dtype=float)

    systematic_var = (pca.components_[: len(factor_variance_array)] ** 2).T @ factor_variance_array
    standardized_asset_var = np.maximum(systematic_var + residual_var, 1e-12)
    asset_var = standardized_asset_var * np.asarray(train_std, dtype=float) ** 2
    return np.sqrt(np.maximum(asset_var, 1e-12))


def _build_long_only_weights(expected_returns, np, allocation_mode: str, asset_volatility=None):
    scores = np.where(expected_returns > 0.0, expected_returns, 0.0)
    if allocation_mode == "risk-adjusted" and asset_volatility is not None:
        safe_vol = np.where(np.asarray(asset_volatility, dtype=float) > 1e-12, asset_volatility, np.nan)
        scores = np.where(expected_returns > 0.0, expected_returns / safe_vol, 0.0)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    score_sum = float(np.sum(scores))
    if score_sum <= 0:
        return np.zeros_like(scores)
    return scores / score_sum


def run_multi_asset_factor_backtest(
    symbols: list[str] | None = None,
    n_factors: int = 3,
    train_window: int = 252,
    transaction_cost_bps: float = 5.0,
    cost_model: str = "futu-fixed",
    initial_capital: float = 1_000_000.0,
    annual_risk_free_rate: float = DEFAULT_ANNUAL_RISK_FREE_RATE,
    slippage_bps: float = 0.0,
    primary_baseline: str | None = None,
    output_tag: str | None = None,
    factor_mean_model: str = DEFAULT_FACTOR_MEAN_MODEL,
    factor_vol_model: str = DEFAULT_FACTOR_VOL_MODEL,
    allocation_mode: str = DEFAULT_ALLOCATION_MODE,
    selection_criterion: str = DEFAULT_SELECTION_CRITERION,
    allow_differencing: bool = True,
    max_ar_order: int = DEFAULT_MAX_AR_ORDER,
    max_ma_order: int = DEFAULT_MAX_MA_ORDER,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")
    decomposition = __import__("sklearn.decomposition", fromlist=["PCA"])
    tsa = __import__("statsmodels.tsa.stattools", fromlist=["adfuller"])
    arima_mod = __import__("statsmodels.tsa.arima.model", fromlist=["ARIMA"])

    symbols = symbols or default_portfolio_symbols()
    if len(symbols) < 2:
        raise ValueError("Multi-asset factor model needs at least two symbols.")
    if train_window < 30:
        raise ValueError("train_window must be at least 30.")
    if n_factors < 1:
        raise ValueError("n_factors must be positive.")
    if max_ar_order < 0 or max_ma_order < 0:
        raise ValueError("max_ar_order and max_ma_order must be non-negative.")
    if factor_mean_model not in {"ar1", "auto-arima-family"}:
        raise ValueError("factor_mean_model must be one of: ar1, auto-arima-family.")
    if factor_vol_model not in {"none", "arch", "garch", "auto-arch-family"}:
        raise ValueError("factor_vol_model must be one of: none, arch, garch, auto-arch-family.")
    if allocation_mode not in {"positive", "risk-adjusted"}:
        raise ValueError("allocation_mode must be one of: positive, risk-adjusted.")
    if selection_criterion not in {"aic", "bic", "aicc"}:
        raise ValueError("selection_criterion must be one of: aic, bic, aicc.")
    cost_model = normalize_cost_model(cost_model)
    risk_free_daily_return = annual_to_daily_rate(annual_risk_free_rate)

    aligned_panel, price_columns = build_aligned_return_panel(symbols)
    if len(aligned_panel) <= train_window:
        raise ValueError(
            f"Aligned panel is too short for train_window={train_window}. "
            f"Only {len(aligned_panel)} common rows were found."
        )

    output_tag = output_tag or default_output_tag(
        symbols=symbols,
        n_factors=min(n_factors, len(symbols)),
        train_window=train_window,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        cost_model=cost_model,
        annual_risk_free_rate=annual_risk_free_rate,
        factor_mean_model=factor_mean_model,
        factor_vol_model=factor_vol_model,
        allocation_mode=allocation_mode,
        max_ar_order=max_ar_order,
        max_ma_order=max_ma_order,
    )
    primary_baseline = primary_baseline or primary_symbol()

    returns_panel = aligned_panel.copy()
    price_panel = build_aligned_price_panel(symbols, price_columns=price_columns)
    price_panel = (
        price_panel.set_index("Date")
        .reindex(returns_panel["Date"])
        .reset_index()
        .rename(columns={"index": "Date"})
    )
    if price_panel[symbols].isna().any().any():
        raise ValueError("Aligned price panel has missing prices on portfolio test dates.")
    asset_columns = symbols
    returns_array = returns_panel[asset_columns].to_numpy()
    price_array = price_panel[asset_columns].to_numpy()
    simple_return_array = np.expm1(returns_array)

    portfolio_rows: list[dict] = []
    weight_rows: list[dict] = []
    factor_rows: list[dict] = []
    factor_model_rows: list[dict] = []
    factor_risk_rows: list[dict] = []
    cost_audit_rows: list[dict] = []
    last_loadings_df = None
    last_variance_df = None
    previous_weights = np.zeros(len(asset_columns))
    fee_calculator = TransactionCostCalculator(
        cost_model=cost_model,
        transaction_cost_bps=transaction_cost_bps,
        initial_capital=initial_capital,
    )

    for idx in range(train_window, len(returns_panel)):
        train_slice = returns_panel.iloc[idx - train_window:idx]
        train_matrix = train_slice[asset_columns].to_numpy()
        train_mean = train_matrix.mean(axis=0)
        train_std = train_matrix.std(axis=0, ddof=1)
        train_std = np.where(train_std > 1e-12, train_std, 1.0)
        standardized_train = (train_matrix - train_mean) / train_std

        fitted_factors = min(n_factors, standardized_train.shape[1], standardized_train.shape[0] - 1)
        if fitted_factors < 1:
            raise ValueError("Unable to fit PCA factors with the current train window.")

        pca = decomposition.PCA(n_components=fitted_factors)
        factor_scores = pca.fit_transform(standardized_train)

        factor_forecasts = []
        factor_variance_forecasts = []
        for factor_idx in range(fitted_factors):
            mean_fit = _fit_factor_mean_forecast(
                series=factor_scores[:, factor_idx],
                np=np,
                tsa=tsa,
                arima_mod=arima_mod,
                factor_mean_model=factor_mean_model,
                selection_criterion=selection_criterion,
                allow_differencing=allow_differencing,
                max_ar_order=max_ar_order,
                max_ma_order=max_ma_order,
            )
            vol_fit = _fit_factor_volatility_forecast(
                residuals=mean_fit["residuals"],
                np=np,
                factor_vol_model=factor_vol_model,
                selection_criterion=selection_criterion,
            )
            factor_forecasts.append(mean_fit["forecast"])
            factor_variance_forecasts.append(vol_fit["variance_forecast"])
            factor_number = factor_idx + 1
            factor_model_rows.append(
                {
                    "Date": returns_panel.iloc[idx]["Date"],
                    "factor": f"factor_{factor_number}",
                    "selected_mean_model": mean_fit["model_label"],
                    "order_p": int(mean_fit["order"][0]),
                    "diff_d": int(mean_fit["order"][1]),
                    "order_q": int(mean_fit["order"][2]),
                    "selection_criterion": selection_criterion,
                    "criterion_value": mean_fit["criterion_value"],
                    "adf_pvalue": mean_fit["adf_pvalue"],
                    "mean_forecast": float(mean_fit["forecast"]),
                }
            )
            factor_risk_rows.append(
                {
                    "Date": returns_panel.iloc[idx]["Date"],
                    "factor": f"factor_{factor_number}",
                    "selected_vol_model": vol_fit["model_label"],
                    "selection_criterion": selection_criterion,
                    "criterion_value": vol_fit["criterion_value"],
                    "variance_forecast": float(vol_fit["variance_forecast"]),
                    "volatility_forecast": float(np.sqrt(max(vol_fit["variance_forecast"], 0.0))),
                }
            )

        factor_forecasts_array = np.asarray(factor_forecasts, dtype=float)
        expected_standardized = pca.inverse_transform(factor_forecasts_array.reshape(1, -1))[0]
        expected_log_returns = train_mean + expected_standardized * train_std
        asset_volatility_forecast = _project_asset_volatility(
            pca=pca,
            standardized_train=standardized_train,
            factor_scores=factor_scores,
            factor_variance_forecasts=factor_variance_forecasts,
            train_std=train_std,
            np=np,
        )
        target_weights = _build_long_only_weights(
            expected_returns=expected_log_returns,
            np=np,
            allocation_mode=allocation_mode,
            asset_volatility=asset_volatility_forecast,
        )
        max_asset_weight = float(np.max(target_weights)) if len(target_weights) else 0.0
        positive_asset_count = int((target_weights > 0).sum())
        cash_weight = float(max(0.0, 1.0 - target_weights.sum()))

        date_value = returns_panel.iloc[idx]["Date"]
        realized_log_returns = returns_array[idx]
        realized_simple_returns = simple_return_array[idx]
        current_prices = price_array[idx]
        weight_changes = target_weights - previous_weights
        turnover = float(np.abs(weight_changes).sum())
        transaction_cost = 0.0
        estimated_fee_local = 0.0
        trade_order_count = 0
        cost_audit_row = {
            "Date": date_value,
            "cost_model": cost_model,
            "total_transaction_cost": 0.0,
            "total_fee_drag": 0.0,
            "total_estimated_fee_local": 0.0,
            "trade_order_count": 0,
        }
        for asset_idx, symbol in enumerate(asset_columns):
            weight_delta = float(weight_changes[asset_idx])
            direction = "buy" if weight_delta > 0.0 else "sell" if weight_delta < 0.0 else "none"
            trade_notional = abs(weight_delta) * initial_capital
            estimate = fee_calculator.estimate(
                symbol=symbol,
                date_value=date_value,
                direction=direction,
                trade_notional=trade_notional,
                price=float(current_prices[asset_idx]),
            )
            transaction_cost += estimate.fee_drag
            estimated_fee_local += estimate.estimated_fee_local
            if estimate.trade_notional > 0.0:
                trade_order_count += 1
            cost_audit_row[f"direction_{symbol}"] = estimate.direction
            cost_audit_row[f"trade_notional_{symbol}"] = estimate.trade_notional
            cost_audit_row[f"estimated_fee_local_{symbol}"] = estimate.estimated_fee_local
            cost_audit_row[f"fee_drag_{symbol}"] = estimate.fee_drag
            cost_audit_row[f"shares_{symbol}"] = estimate.shares
            cost_audit_row[f"market_{symbol}"] = estimate.market
            cost_audit_row[f"currency_{symbol}"] = estimate.currency
        cost_audit_row["total_transaction_cost"] = float(transaction_cost)
        cost_audit_row["total_fee_drag"] = float(transaction_cost)
        cost_audit_row["total_estimated_fee_local"] = float(estimated_fee_local)
        cost_audit_row["trade_order_count"] = int(trade_order_count)
        cost_audit_rows.append(cost_audit_row)
        slippage_cost = turnover * (slippage_bps / 10000.0)
        portfolio_gross_return = float(
            np.dot(target_weights, realized_simple_returns) + cash_weight * risk_free_daily_return
        )
        portfolio_net_return = portfolio_gross_return - transaction_cost - slippage_cost
        portfolio_excess_return = portfolio_net_return - risk_free_daily_return
        equal_weight_rebalanced_return = float(realized_simple_returns.mean())

        portfolio_row = {
            "Date": date_value,
            "annual_risk_free_rate": float(annual_risk_free_rate),
            "risk_free_daily_return": float(risk_free_daily_return),
            "portfolio_gross_return": portfolio_gross_return,
            "portfolio_net_return": portfolio_net_return,
            "portfolio_excess_return": portfolio_excess_return,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "transaction_cost_model": cost_model,
            "estimated_fee_local": estimated_fee_local,
            "fee_drag": transaction_cost,
            "trade_order_count": trade_order_count,
            "slippage_cost": slippage_cost,
            "exposure": float(target_weights.sum()),
            "cash_weight": cash_weight,
            "positive_asset_count": positive_asset_count,
            "max_asset_weight": max_asset_weight,
            "equal_weight_rebalanced_return": equal_weight_rebalanced_return,
        }
        portfolio_rows.append(portfolio_row)

        weight_row = {
            "Date": date_value,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "estimated_fee_local": estimated_fee_local,
            "trade_order_count": trade_order_count,
            "exposure": float(target_weights.sum()),
            "cash_weight": cash_weight,
            "positive_asset_count": positive_asset_count,
            "max_asset_weight": max_asset_weight,
        }
        factor_row = {"Date": date_value}
        for asset_idx, symbol in enumerate(asset_columns):
            weight_row[f"weight_{symbol}"] = float(target_weights[asset_idx])
            weight_row[f"expected_log_return_{symbol}"] = float(expected_log_returns[asset_idx])
            weight_row[f"forecast_log_volatility_{symbol}"] = float(asset_volatility_forecast[asset_idx])
            weight_row[f"realized_simple_return_{symbol}"] = float(realized_simple_returns[asset_idx])
        weight_rows.append(weight_row)
        for factor_idx in range(fitted_factors):
            factor_number = factor_idx + 1
            factor_row[f"factor_{factor_number}_forecast"] = float(factor_forecasts[factor_idx])
            factor_row[f"factor_{factor_number}_mean_model"] = factor_model_rows[-fitted_factors + factor_idx][
                "selected_mean_model"
            ]
            factor_row[f"factor_{factor_number}_mean_order"] = (
                f"({factor_model_rows[-fitted_factors + factor_idx]['order_p']},"
                f"{factor_model_rows[-fitted_factors + factor_idx]['diff_d']},"
                f"{factor_model_rows[-fitted_factors + factor_idx]['order_q']})"
            )
            factor_row[f"factor_{factor_number}_adf_pvalue"] = factor_model_rows[-fitted_factors + factor_idx][
                "adf_pvalue"
            ]
            factor_row[f"factor_{factor_number}_mean_criterion_value"] = factor_model_rows[
                -fitted_factors + factor_idx
            ]["criterion_value"]
            factor_row[f"factor_{factor_number}_variance_forecast"] = float(factor_variance_forecasts[factor_idx])
            factor_row[f"factor_{factor_number}_vol_model"] = factor_risk_rows[-fitted_factors + factor_idx][
                "selected_vol_model"
            ]
            factor_row[f"factor_{factor_number}_vol_criterion_value"] = factor_risk_rows[
                -fitted_factors + factor_idx
            ]["criterion_value"]
            factor_row[f"factor_{factor_number}_variance_ratio"] = float(pca.explained_variance_ratio_[factor_idx])
        factor_rows.append(factor_row)

        loadings_data = {"symbol": asset_columns}
        for factor_idx in range(fitted_factors):
            loadings_data[f"factor_{factor_idx + 1}_loading"] = pca.components_[factor_idx]
        last_loadings_df = pd.DataFrame(loadings_data)
        last_variance_df = pd.DataFrame(
            {
                "factor": [f"factor_{idx + 1}" for idx in range(fitted_factors)],
                "explained_variance_ratio": pca.explained_variance_ratio_,
                "singular_value": pca.singular_values_,
            }
        )

        previous_weights = target_weights

    portfolio_df = pd.DataFrame(portfolio_rows)
    if portfolio_df.empty:
        raise ValueError("Portfolio backtest produced no test rows.")

    strategy_returns = portfolio_df["portfolio_net_return"].to_numpy()
    strategy_excess_returns = portfolio_df["portfolio_excess_return"].to_numpy()
    strategy_equity = (1.0 + strategy_returns).cumprod()
    portfolio_df["strategy_equity"] = strategy_equity

    test_simple_returns = simple_return_array[train_window:]
    asset_wealth = np.cumprod(1.0 + test_simple_returns, axis=0)
    equal_weight_buy_hold_equity = asset_wealth.mean(axis=1)
    previous_equity = np.concatenate(([1.0], equal_weight_buy_hold_equity[:-1]))
    equal_weight_buy_hold_returns = equal_weight_buy_hold_equity / previous_equity - 1.0
    equal_weight_buy_hold_excess_returns = equal_weight_buy_hold_returns - risk_free_daily_return
    portfolio_df["equal_weight_buy_hold_equity"] = equal_weight_buy_hold_equity
    portfolio_df["equal_weight_buy_hold_return"] = equal_weight_buy_hold_returns
    portfolio_df["equal_weight_buy_hold_excess_return"] = equal_weight_buy_hold_excess_returns
    portfolio_df["equal_weight_rebalanced_equity"] = (
        1.0 + portfolio_df["equal_weight_rebalanced_return"]
    ).cumprod()
    equal_weight_rebalanced_returns = portfolio_df["equal_weight_rebalanced_return"].to_numpy()
    equal_weight_rebalanced_excess_returns = equal_weight_rebalanced_returns - risk_free_daily_return
    portfolio_df["equal_weight_rebalanced_excess_return"] = equal_weight_rebalanced_excess_returns

    aligned_output = returns_panel.iloc[train_window:].copy()
    aligned_output = aligned_output.rename(columns={symbol: f"log_return_{symbol}" for symbol in asset_columns})
    panel_path = _output_path("multi_asset_return_panel", output_tag)
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    aligned_output.to_csv(panel_path, index=False)

    weight_df = pd.DataFrame(weight_rows)
    weight_path = _output_path("multi_asset_portfolio_weights", output_tag)
    weight_df.to_csv(weight_path, index=False)
    average_max_asset_weight = float(weight_df["max_asset_weight"].mean()) if "max_asset_weight" in weight_df else 0.0
    maximum_observed_max_asset_weight = (
        float(weight_df["max_asset_weight"].max()) if "max_asset_weight" in weight_df else 0.0
    )
    average_positive_asset_count = (
        float(weight_df["positive_asset_count"].mean()) if "positive_asset_count" in weight_df else 0.0
    )
    average_cash_weight = float(weight_df["cash_weight"].mean()) if "cash_weight" in weight_df else 0.0

    factor_df = pd.DataFrame(factor_rows)
    factor_path = _output_path("multi_asset_factor_history", output_tag)
    factor_df.to_csv(factor_path, index=False)

    factor_model_df = pd.DataFrame(factor_model_rows)
    factor_model_path = _output_path("multi_asset_factor_model_selection", output_tag)
    factor_model_df.to_csv(factor_model_path, index=False)

    factor_risk_df = pd.DataFrame(factor_risk_rows)
    factor_risk_path = _output_path("multi_asset_factor_risk", output_tag)
    factor_risk_df.to_csv(factor_risk_path, index=False)

    curve_path = _output_path("multi_asset_portfolio_curve", output_tag)
    portfolio_df.to_csv(curve_path, index=False)

    cost_audit_df = pd.DataFrame(cost_audit_rows)
    cost_audit_path = _output_path("multi_asset_cost_audit", output_tag)
    cost_audit_df.to_csv(cost_audit_path, index=False)

    loadings_path = _output_path("multi_asset_factor_loadings", output_tag)
    variance_path = _output_path("multi_asset_factor_variance", output_tag)
    if last_loadings_df is not None:
        last_loadings_df.to_csv(loadings_path, index=False)
    if last_variance_df is not None:
        last_variance_df.to_csv(variance_path, index=False)

    benchmark_summary = None
    benchmark_error = None
    try:
        benchmark_summary = _build_aligned_primary_baseline(
            symbol=primary_baseline,
            portfolio_test_dates=portfolio_df["Date"],
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            cost_model=cost_model,
            initial_capital=initial_capital,
            annual_risk_free_rate=annual_risk_free_rate,
        )
    except Exception as exc:  # pragma: no cover - depends on existing outputs
        benchmark_error = str(exc)

    summary = {
        "output_tag": output_tag,
        "symbols": asset_columns,
        "price_columns": price_columns,
        "aligned_rows": int(len(returns_panel)),
        "train_window": int(train_window),
        "test_rows": int(len(portfolio_df)),
        "start_date": returns_panel["Date"].min().strftime("%Y-%m-%d"),
        "end_date": returns_panel["Date"].max().strftime("%Y-%m-%d"),
        "test_start_date": portfolio_df["Date"].min().strftime("%Y-%m-%d"),
        "test_end_date": portfolio_df["Date"].max().strftime("%Y-%m-%d"),
        "n_factors": int(min(n_factors, len(asset_columns))),
        "cost_model": cost_model,
        "cost_model_label": cost_model_label(cost_model),
        "initial_capital": float(initial_capital),
        "annual_risk_free_rate": float(annual_risk_free_rate),
        "risk_free_daily_return": float(risk_free_daily_return),
        "fee_drag_convention": fee_drag_convention(cost_model),
        "fee_model_limitations": fee_model_limitations(
            cost_model,
            mixed_markets=len({market_for_symbol(symbol) for symbol in asset_columns}) > 1,
        ),
        "transaction_cost_bps": float(transaction_cost_bps),
        "slippage_bps": float(slippage_bps),
        "factor_mean_model": factor_mean_model,
        "factor_vol_model": factor_vol_model,
        "allocation_mode": allocation_mode,
        "selection_criterion": selection_criterion,
        "allow_differencing": bool(allow_differencing),
        "max_ar_order": int(max_ar_order),
        "max_ma_order": int(max_ma_order),
        "portfolio_total_return": float(strategy_equity[-1] - 1.0),
        "portfolio_annual_return": _annualized_return(strategy_returns, np),
        "portfolio_annual_volatility": _annualized_volatility(strategy_returns, np),
        "portfolio_sharpe": _sharpe_ratio(strategy_excess_returns, np),
        "portfolio_max_drawdown": _max_drawdown(strategy_returns, np),
        "portfolio_var_95": _historical_var(strategy_returns, np, 0.95),
        "portfolio_cvar_95": _historical_cvar(strategy_returns, np, 0.95),
        "portfolio_var_99": _historical_var(strategy_returns, np, 0.99),
        "portfolio_cvar_99": _historical_cvar(strategy_returns, np, 0.99),
        "exposure_ratio": float(portfolio_df["exposure"].mean()),
        "average_cash_weight": average_cash_weight,
        "average_max_asset_weight": average_max_asset_weight,
        "maximum_observed_max_asset_weight": maximum_observed_max_asset_weight,
        "average_positive_asset_count": average_positive_asset_count,
        "average_turnover": float(portfolio_df["turnover"].mean()),
        "total_turnover": float(portfolio_df["turnover"].sum()),
        "trade_days": int((portfolio_df["turnover"] > 0).sum()),
        "total_trade_orders": int(portfolio_df["trade_order_count"].sum()),
        "transaction_cost_paid": float(portfolio_df["transaction_cost"].sum()),
        "average_daily_transaction_cost": float(portfolio_df["transaction_cost"].mean()),
        "total_estimated_fee_local": float(portfolio_df["estimated_fee_local"].sum()),
        "average_estimated_fee_per_trade_local": float(
            portfolio_df["estimated_fee_local"].sum() / max(float(portfolio_df["trade_order_count"].sum()), 1.0)
        ),
        "slippage_cost_paid": float(portfolio_df["slippage_cost"].sum()),
        "equal_weight_buy_hold_total_return": float(equal_weight_buy_hold_equity[-1] - 1.0),
        "equal_weight_buy_hold_annual_return": _annualized_return(equal_weight_buy_hold_returns, np),
        "equal_weight_buy_hold_annual_volatility": _annualized_volatility(equal_weight_buy_hold_returns, np),
        "equal_weight_buy_hold_sharpe": _sharpe_ratio(equal_weight_buy_hold_excess_returns, np),
        "equal_weight_buy_hold_max_drawdown": _max_drawdown(equal_weight_buy_hold_returns, np),
        "equal_weight_buy_hold_var_95": _historical_var(equal_weight_buy_hold_returns, np, 0.95),
        "equal_weight_buy_hold_cvar_95": _historical_cvar(equal_weight_buy_hold_returns, np, 0.95),
        "equal_weight_buy_hold_var_99": _historical_var(equal_weight_buy_hold_returns, np, 0.99),
        "equal_weight_buy_hold_cvar_99": _historical_cvar(equal_weight_buy_hold_returns, np, 0.99),
        "equal_weight_rebalanced_total_return": float(portfolio_df["equal_weight_rebalanced_equity"].iloc[-1] - 1.0),
        "equal_weight_rebalanced_annual_return": _annualized_return(
            equal_weight_rebalanced_returns,
            np,
        ),
        "equal_weight_rebalanced_annual_volatility": _annualized_volatility(
            equal_weight_rebalanced_returns,
            np,
        ),
        "equal_weight_rebalanced_sharpe": _sharpe_ratio(
            equal_weight_rebalanced_excess_returns,
            np,
        ),
        "equal_weight_rebalanced_max_drawdown": _max_drawdown(
            equal_weight_rebalanced_returns,
            np,
        ),
        "equal_weight_rebalanced_var_95": _historical_var(equal_weight_rebalanced_returns, np, 0.95),
        "equal_weight_rebalanced_cvar_95": _historical_cvar(equal_weight_rebalanced_returns, np, 0.95),
        "equal_weight_rebalanced_var_99": _historical_var(equal_weight_rebalanced_returns, np, 0.99),
        "equal_weight_rebalanced_cvar_99": _historical_cvar(equal_weight_rebalanced_returns, np, 0.99),
        "portfolio_vs_equal_weight_buy_hold_return_delta": float(
            strategy_equity[-1] - 1.0 - (equal_weight_buy_hold_equity[-1] - 1.0)
        ),
        "portfolio_vs_equal_weight_buy_hold_sharpe_delta": float(
            _sharpe_ratio(strategy_excess_returns, np) - _sharpe_ratio(equal_weight_buy_hold_excess_returns, np)
        ),
        "portfolio_vs_equal_weight_rebalanced_return_delta": float(
            strategy_equity[-1] - 1.0 - (portfolio_df["equal_weight_rebalanced_equity"].iloc[-1] - 1.0)
        ),
        "portfolio_vs_equal_weight_rebalanced_sharpe_delta": float(
            _sharpe_ratio(strategy_excess_returns, np)
            - _sharpe_ratio(equal_weight_rebalanced_excess_returns, np)
        ),
        "panel_path": _project_relative_path(panel_path),
        "weight_path": _project_relative_path(weight_path),
        "factor_path": _project_relative_path(factor_path),
        "factor_model_path": _project_relative_path(factor_model_path),
        "factor_risk_path": _project_relative_path(factor_risk_path),
        "curve_path": _project_relative_path(curve_path),
        "cost_audit_path": _project_relative_path(cost_audit_path),
        "loadings_path": _project_relative_path(loadings_path),
        "variance_path": _project_relative_path(variance_path),
        "primary_single_asset_baseline": benchmark_summary,
        "primary_single_asset_baseline_error": benchmark_error,
    }
    return summary


def format_multi_asset_factor_summary(summary: dict) -> str:
    lines = [
        "Multi-Asset Factor Summary",
        "--------------------------",
        f"Output tag: {summary['output_tag']}",
        f"Symbols: {', '.join(summary['symbols'])}",
        f"Aligned rows: {summary['aligned_rows']}",
        f"Train window: {summary['train_window']}",
        f"Test rows: {summary['test_rows']}",
        f"Common sample: {summary['start_date']} to {summary['end_date']}",
        f"Test sample: {summary['test_start_date']} to {summary['test_end_date']}",
        f"Factor count: {summary['n_factors']}",
        f"Factor mean model: {summary['factor_mean_model']}",
        f"Factor volatility model: {summary['factor_vol_model']}",
        f"Allocation mode: {summary['allocation_mode']}",
        f"Selection criterion: {summary['selection_criterion']}",
        f"Allow differencing: {summary['allow_differencing']}",
        f"Max AR order: {summary['max_ar_order']}",
        f"Max MA order: {summary['max_ma_order']}",
        f"Cost model: {summary['cost_model']} ({summary['cost_model_label']})",
        f"Initial capital assumption: {summary['initial_capital']:.2f}",
        f"Annual risk-free rate: {summary['annual_risk_free_rate']:.6%}",
        f"Risk-free daily return: {summary['risk_free_daily_return']:.8%}",
        f"Fee drag convention: {summary['fee_drag_convention']}",
        f"Transaction cost (bps): {summary['transaction_cost_bps']:.2f}",
        f"Slippage proxy (bps): {summary['slippage_bps']:.2f}",
        f"Portfolio total return: {summary['portfolio_total_return']:.6%}",
        f"Portfolio annual return: {summary['portfolio_annual_return']:.6%}",
        f"Portfolio annual volatility: {summary['portfolio_annual_volatility']:.6%}",
        f"Portfolio excess-return Sharpe: {summary['portfolio_sharpe']:.6f}",
        f"Portfolio max drawdown: {summary['portfolio_max_drawdown']:.6%}",
        f"Portfolio VaR 95%: {summary['portfolio_var_95']:.6%}",
        f"Portfolio CVaR 95%: {summary['portfolio_cvar_95']:.6%}",
        f"Portfolio VaR 99%: {summary['portfolio_var_99']:.6%}",
        f"Portfolio CVaR 99%: {summary['portfolio_cvar_99']:.6%}",
        f"Exposure ratio: {summary['exposure_ratio']:.6f}",
        f"Average cash weight: {summary['average_cash_weight']:.6f}",
        f"Average max asset weight: {summary['average_max_asset_weight']:.6f}",
        f"Maximum observed max asset weight: {summary['maximum_observed_max_asset_weight']:.6f}",
        f"Average positive asset count: {summary['average_positive_asset_count']:.6f}",
        f"Average turnover: {summary['average_turnover']:.6f}",
        f"Total turnover: {summary['total_turnover']:.6f}",
        f"Trade days: {summary['trade_days']}",
        f"Total trade orders: {summary['total_trade_orders']}",
        f"Transaction cost paid: {summary['transaction_cost_paid']:.6%}",
        f"Average daily transaction cost: {summary['average_daily_transaction_cost']:.6%}",
        f"Estimated local fees paid: {summary['total_estimated_fee_local']:.6f}",
        f"Average estimated fee per trade: {summary['average_estimated_fee_per_trade_local']:.6f}",
        f"Equal-weight buy-hold total return: {summary['equal_weight_buy_hold_total_return']:.6%}",
        f"Equal-weight buy-hold excess-return Sharpe: {summary['equal_weight_buy_hold_sharpe']:.6f}",
        f"Equal-weight buy-hold VaR 95%: {summary['equal_weight_buy_hold_var_95']:.6%}",
        f"Equal-weight buy-hold CVaR 95%: {summary['equal_weight_buy_hold_cvar_95']:.6%}",
        f"Equal-weight rebalanced total return: {summary['equal_weight_rebalanced_total_return']:.6%}",
        f"Equal-weight rebalanced excess-return Sharpe: {summary['equal_weight_rebalanced_sharpe']:.6f}",
        f"Equal-weight rebalanced VaR 95%: {summary['equal_weight_rebalanced_var_95']:.6%}",
        f"Equal-weight rebalanced CVaR 95%: {summary['equal_weight_rebalanced_cvar_95']:.6%}",
        f"Return delta vs equal-weight buy-hold: {summary['portfolio_vs_equal_weight_buy_hold_return_delta']:.6%}",
        f"Excess-return Sharpe delta vs equal-weight buy-hold: {summary['portfolio_vs_equal_weight_buy_hold_sharpe_delta']:.6f}",
        f"Return delta vs equal-weight rebalanced: {summary['portfolio_vs_equal_weight_rebalanced_return_delta']:.6%}",
        f"Excess-return Sharpe delta vs equal-weight rebalanced: {summary['portfolio_vs_equal_weight_rebalanced_sharpe_delta']:.6f}",
        f"Saved panel CSV: {summary['panel_path']}",
        f"Saved portfolio weights CSV: {summary['weight_path']}",
        f"Saved factor history CSV: {summary['factor_path']}",
        f"Saved factor model-selection CSV: {summary['factor_model_path']}",
        f"Saved factor risk CSV: {summary['factor_risk_path']}",
        f"Saved portfolio curve CSV: {summary['curve_path']}",
        f"Saved cost audit CSV: {summary['cost_audit_path']}",
    ]
    benchmark = summary["primary_single_asset_baseline"]
    if benchmark:
        lines.extend(
            [
                "",
                f"Primary Ridge ML comparison ({benchmark['symbol']}, aligned to portfolio test dates):",
                f"- Sample: {benchmark['test_start_date']} to {benchmark['test_end_date']} ({benchmark['test_rows']} rows)",
                f"- Total return: {benchmark['strategy_total_return']:.6%}",
                f"- Excess-return Sharpe: {benchmark['strategy_sharpe']:.6f}",
                f"- Max drawdown: {benchmark['strategy_max_drawdown']:.6%}",
                f"- VaR 95%: {benchmark['strategy_var_95']:.6%}",
                f"- CVaR 95%: {benchmark['strategy_cvar_95']:.6%}",
            ]
        )
    elif summary["primary_single_asset_baseline_error"]:
        lines.extend(
            [
                "",
                f"Primary Ridge ML comparison unavailable: {summary['primary_single_asset_baseline_error']}",
            ]
        )
    return "\n".join(lines)


def write_multi_asset_factor_report(summary: dict) -> Path:
    report_path = _report_path("multi_asset_factor_portfolio", summary["output_tag"])
    lines = [
        "# Multi-Asset Factor Portfolio Report",
        "",
        "## Setup",
        "",
        f"- Output tag: `{summary['output_tag']}`",
        f"- Symbols: `{', '.join(summary['symbols'])}`",
        f"- Common sample: `{summary['start_date']}` to `{summary['end_date']}`",
        f"- Test sample: `{summary['test_start_date']}` to `{summary['test_end_date']}`",
        f"- Aligned rows: `{summary['aligned_rows']}`",
        f"- Train window: `{summary['train_window']}`",
        f"- Factor count: `{summary['n_factors']}`",
        f"- Factor mean model: `{summary['factor_mean_model']}`",
        f"- Factor volatility model: `{summary['factor_vol_model']}`",
        f"- Allocation mode: `{summary['allocation_mode']}`",
        f"- Selection criterion: `{summary['selection_criterion']}`",
        f"- Allow differencing: `{summary['allow_differencing']}`",
        f"- Max AR order: `{summary['max_ar_order']}`",
        f"- Max MA order: `{summary['max_ma_order']}`",
        f"- Cost model: `{summary['cost_model']}` ({summary['cost_model_label']})",
        f"- Initial capital assumption: `{summary['initial_capital']:.2f}`",
        f"- Annual risk-free rate: `{summary['annual_risk_free_rate']:.6%}`",
        f"- Risk-free daily return: `{summary['risk_free_daily_return']:.8%}`",
        f"- Fee drag convention: {summary['fee_drag_convention']}",
        f"- Transaction cost (bps): `{summary['transaction_cost_bps']:.2f}`",
        f"- Slippage proxy (bps): `{summary['slippage_bps']:.2f}`",
        "",
        "## Method",
        "",
        "- Build a common-date multi-asset log-return panel across the selected symbols.",
        "- For each test date, fit PCA only on the most recent rolling training window.",
        "- Standardize the rolling training panel before PCA so one high-volatility asset does not dominate the factors.",
        "- Forecast each latent factor with a rolling ARIMA-family mean model selected by the configured information criterion.",
        "- Fit ARCH/GARCH-style residual-volatility models on the factor residuals and project those forecasts back to asset-level risk proxies.",
        "- Map the factor mean forecast back to asset expected log returns via PCA inverse transform.",
        "- Construct a long-only cash-allowing portfolio using positive expected returns, optionally risk-adjusted by the forecast volatility layer.",
        "- Apply cash interest to the uninvested portfolio weight using the configured constant daily risk-free return.",
        "- Evaluate the portfolio chronologically with transaction cost and optional slippage penalties.",
        "- Estimate transaction costs per symbol after target weights are formed; the fee model changes net return only, not expected returns or portfolio weights.",
        "- Refit the primary single-asset Ridge ML comparison on pre-test data and evaluate it on the exact same realized dates as the portfolio.",
        "",
        "## Portfolio Performance",
        "",
        f"- Portfolio total return: `{summary['portfolio_total_return']:.6%}`",
        f"- Portfolio annual return: `{summary['portfolio_annual_return']:.6%}`",
        f"- Portfolio annual volatility: `{summary['portfolio_annual_volatility']:.6%}`",
        f"- Portfolio excess-return Sharpe: `{summary['portfolio_sharpe']:.6f}`",
        f"- Portfolio max drawdown: `{summary['portfolio_max_drawdown']:.6%}`",
        f"- Portfolio VaR 95%: `{summary['portfolio_var_95']:.6%}`",
        f"- Portfolio CVaR 95%: `{summary['portfolio_cvar_95']:.6%}`",
        f"- Portfolio VaR 99%: `{summary['portfolio_var_99']:.6%}`",
        f"- Portfolio CVaR 99%: `{summary['portfolio_cvar_99']:.6%}`",
        f"- Exposure ratio: `{summary['exposure_ratio']:.6f}`",
        f"- Average cash weight: `{summary['average_cash_weight']:.6f}`",
        f"- Average max asset weight: `{summary['average_max_asset_weight']:.6f}`",
        f"- Maximum observed max asset weight: `{summary['maximum_observed_max_asset_weight']:.6f}`",
        f"- Average positive asset count: `{summary['average_positive_asset_count']:.6f}`",
        f"- Average turnover: `{summary['average_turnover']:.6f}`",
        f"- Total turnover: `{summary['total_turnover']:.6f}`",
        f"- Trade days: `{summary['trade_days']}`",
        f"- Total trade orders: `{summary['total_trade_orders']}`",
        f"- Transaction cost paid: `{summary['transaction_cost_paid']:.6%}`",
        f"- Average daily transaction cost: `{summary['average_daily_transaction_cost']:.6%}`",
        f"- Estimated local fees paid: `{summary['total_estimated_fee_local']:.6f}`",
        f"- Average estimated fee per trade: `{summary['average_estimated_fee_per_trade_local']:.6f}`",
        f"- Slippage cost paid: `{summary['slippage_cost_paid']:.6%}`",
        "- Sharpe is calculated from daily excess returns over the configured risk-free rate; total return, annual return, volatility, and drawdown use actual net returns.",
        "",
        "## Benchmarks",
        "",
        f"- Equal-weight buy-hold total return: `{summary['equal_weight_buy_hold_total_return']:.6%}`",
        f"- Equal-weight buy-hold excess-return Sharpe: `{summary['equal_weight_buy_hold_sharpe']:.6f}`",
        f"- Equal-weight buy-hold max drawdown: `{summary['equal_weight_buy_hold_max_drawdown']:.6%}`",
        f"- Equal-weight buy-hold VaR 95%: `{summary['equal_weight_buy_hold_var_95']:.6%}`",
        f"- Equal-weight buy-hold CVaR 95%: `{summary['equal_weight_buy_hold_cvar_95']:.6%}`",
        f"- Equal-weight buy-hold VaR 99%: `{summary['equal_weight_buy_hold_var_99']:.6%}`",
        f"- Equal-weight buy-hold CVaR 99%: `{summary['equal_weight_buy_hold_cvar_99']:.6%}`",
        f"- Equal-weight rebalanced total return: `{summary['equal_weight_rebalanced_total_return']:.6%}`",
        f"- Equal-weight rebalanced excess-return Sharpe: `{summary['equal_weight_rebalanced_sharpe']:.6f}`",
        f"- Equal-weight rebalanced max drawdown: `{summary['equal_weight_rebalanced_max_drawdown']:.6%}`",
        f"- Equal-weight rebalanced VaR 95%: `{summary['equal_weight_rebalanced_var_95']:.6%}`",
        f"- Equal-weight rebalanced CVaR 95%: `{summary['equal_weight_rebalanced_cvar_95']:.6%}`",
        f"- Equal-weight rebalanced VaR 99%: `{summary['equal_weight_rebalanced_var_99']:.6%}`",
        f"- Equal-weight rebalanced CVaR 99%: `{summary['equal_weight_rebalanced_cvar_99']:.6%}`",
        f"- Return delta vs equal-weight buy-hold: `{summary['portfolio_vs_equal_weight_buy_hold_return_delta']:.6%}`",
        f"- Excess-return Sharpe delta vs equal-weight buy-hold: `{summary['portfolio_vs_equal_weight_buy_hold_sharpe_delta']:.6f}`",
        f"- Return delta vs equal-weight rebalanced: `{summary['portfolio_vs_equal_weight_rebalanced_return_delta']:.6%}`",
        f"- Excess-return Sharpe delta vs equal-weight rebalanced: `{summary['portfolio_vs_equal_weight_rebalanced_sharpe_delta']:.6f}`",
        "",
        "## Single-Asset Ridge ML Comparison",
        "",
    ]

    benchmark = summary["primary_single_asset_baseline"]
    if benchmark:
        lines.extend(
            [
                f"- Baseline symbol: `{benchmark['symbol']}`",
                f"- Baseline evaluation sample: `{benchmark['test_start_date']}` to `{benchmark['test_end_date']}` (`{benchmark['test_rows']}` rows, matched to portfolio test dates)",
                f"- Baseline total return: `{benchmark['strategy_total_return']:.6%}`",
                f"- Baseline excess-return Sharpe: `{benchmark['strategy_sharpe']:.6f}`",
                f"- Baseline max drawdown: `{benchmark['strategy_max_drawdown']:.6%}`",
                f"- Baseline VaR 95%: `{benchmark['strategy_var_95']:.6%}`",
                f"- Baseline CVaR 95%: `{benchmark['strategy_cvar_95']:.6%}`",
                f"- Baseline VaR 99%: `{benchmark['strategy_var_99']:.6%}`",
                f"- Baseline CVaR 99%: `{benchmark['strategy_cvar_99']:.6%}`",
                f"- Portfolio minus baseline total return: `{summary['portfolio_total_return'] - benchmark['strategy_total_return']:.6%}`",
                f"- Portfolio minus baseline excess-return Sharpe: `{summary['portfolio_sharpe'] - benchmark['strategy_sharpe']:.6f}`",
            ]
        )
    else:
        lines.append(
            f"- Baseline comparison unavailable: `{summary['primary_single_asset_baseline_error'] or 'unknown reason'}`"
        )

    lines.extend(
        [
            "",
            "## Saved Outputs",
            "",
            f"- Aligned return panel: `{_project_relative_path(summary['panel_path'])}`",
            f"- Portfolio weights: `{_project_relative_path(summary['weight_path'])}`",
            f"- Factor history: `{_project_relative_path(summary['factor_path'])}`",
            f"- Factor model selection: `{_project_relative_path(summary['factor_model_path'])}`",
            f"- Factor risk forecasts: `{_project_relative_path(summary['factor_risk_path'])}`",
            f"- Portfolio curve: `{_project_relative_path(summary['curve_path'])}`",
            f"- Cost audit: `{_project_relative_path(summary['cost_audit_path'])}`",
            f"- Final factor loadings: `{_project_relative_path(summary['loadings_path'])}`",
            f"- Final factor variance: `{_project_relative_path(summary['variance_path'])}`",
            "",
            "## Limitations",
            "",
            "- The factors are latent PCA factors rather than named economic factors, so the interpretation is statistical rather than structural.",
            "- The current ARIMA-family and ARCH/GARCH search grid is intentionally small to keep the rolling backtest computationally tractable.",
            "- Cross-market daily alignment across Hong Kong and U.S. assets ignores close-time mismatch, which should be discussed in the final report.",
            "- The portfolio rule is still long-only and cash-allowing; the new volatility layer risk-adjusts scores, but it is not a full mean-variance optimizer yet.",
        ]
    )
    lines.extend(["", "## Fee Model Notes", ""])
    if summary["cost_model"] == "futu-fixed":
        lines.append("- fixed: uses fixed platform fees from the Futu JSON fee tables.")
    elif summary["cost_model"] == "futu-tiered":
        lines.append("- tiered: uses monthly order-count tiers for HK and monthly cumulative-share tiers for U.S. platform fees.")
    else:
        lines.append("- simple-bps: uses the legacy proportional turnover cost model.")
    lines.extend(f"- {note}" for note in summary["fee_model_limitations"])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
