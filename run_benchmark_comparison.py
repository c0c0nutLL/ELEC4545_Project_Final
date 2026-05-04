from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.backtesting import DEFAULT_ANNUAL_RISK_FREE_RATE
from elec4545_project.multi_asset_factor import _build_aligned_primary_baseline


TRADING_DAYS_PER_YEAR = 252
CURRENT_TAG = "7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj"
EARLIER_TAG = "7assets_pca3_win252_tc5_slip0"
CLASSICAL_BACKTEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_costfutufixed_backtest_curve.csv"
)
CLASSICAL_BACKTEST_MISSING_HINT = (
    "Classical single-asset baseline unavailable; run python run_classical_forecast.py --symbol 2800.HK "
    "--write-report and python run_backtest.py --symbol 2800.HK --forecast-source classical --cost-model "
    "futu-fixed --output-tag classical_costfutufixed --write-report first."
)


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _curve_path(tag: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"multi_asset_portfolio_curve_{tag}.csv"


def _weights_path(tag: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"multi_asset_portfolio_weights_{tag}.csv"


def _load_curve(tag: str):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = _curve_path(tag)
    if not path.exists():
        return None, path
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"Portfolio curve missing Date column: {path}")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True), path


def _load_weights(tag: str):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = _weights_path(tag)
    if not path.exists():
        return None, path
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"Portfolio weights missing Date column: {path}")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True), path


def _project_relative_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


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


def _metric_row(
    label: str,
    category: str,
    simple_returns,
    dates,
    np,
    sharpe_returns=None,
    annual_risk_free_rate=None,
    turnover=None,
    transaction_cost=None,
    exposure=None,
    cash_weight=None,
    max_asset_weight=None,
    positive_asset_count=None,
    source_path: Path | None = None,
    notes: str = "",
) -> dict:
    returns = np.asarray(simple_returns, dtype=float)
    sharpe_input = returns if sharpe_returns is None else np.asarray(sharpe_returns, dtype=float)
    date_index = list(dates)
    if len(returns) == 0:
        start_date = ""
        end_date = ""
    else:
        start_date = date_index[0].strftime("%Y-%m-%d")
        end_date = date_index[-1].strftime("%Y-%m-%d")

    def _mean_or_blank(values):
        if values is None:
            return ""
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        return float(arr.mean()) if len(arr) else 0.0

    def _sum_or_blank(values):
        if values is None:
            return ""
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        return float(arr.sum()) if len(arr) else 0.0

    def _max_or_blank(values):
        if values is None:
            return ""
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        return float(arr.max()) if len(arr) else 0.0

    return {
        "strategy": label,
        "category": category,
        "same_sample": True,
        "sample_start": start_date,
        "sample_end": end_date,
        "rows": int(len(returns)),
        "total_return": float(np.prod(1.0 + returns) - 1.0) if len(returns) else 0.0,
        "annual_return": _annualized_return(returns, np),
        "annual_volatility": _annualized_volatility(returns, np),
        "sharpe": _sharpe_ratio(sharpe_input, np),
        "annual_risk_free_rate": "" if annual_risk_free_rate is None else float(annual_risk_free_rate),
        "sharpe_return_source": "raw_return" if sharpe_returns is None else "excess_return",
        "max_drawdown": _max_drawdown(returns, np),
        "var_95": _historical_var(returns, np, 0.95),
        "cvar_95": _historical_cvar(returns, np, 0.95),
        "var_99": _historical_var(returns, np, 0.99),
        "cvar_99": _historical_cvar(returns, np, 0.99),
        "average_turnover": _mean_or_blank(turnover),
        "total_turnover": _sum_or_blank(turnover),
        "transaction_cost_paid": _sum_or_blank(transaction_cost),
        "average_exposure": _mean_or_blank(exposure),
        "average_cash_weight": _mean_or_blank(cash_weight),
        "average_max_asset_weight": _mean_or_blank(max_asset_weight),
        "maximum_observed_max_asset_weight": _max_or_blank(max_asset_weight),
        "average_positive_asset_count": _mean_or_blank(positive_asset_count),
        "source_path": _project_relative_path(source_path),
        "notes": notes,
    }


def _weight_audit_columns(weights_df, np):
    if weights_df is None:
        return {
            "cash_weight": None,
            "max_asset_weight": None,
            "positive_asset_count": None,
        }

    weight_columns = [column for column in weights_df.columns if column.startswith("weight_")]
    if "cash_weight" not in weights_df.columns and weight_columns:
        weights_df = weights_df.copy()
        weights_df["cash_weight"] = 1.0 - weights_df[weight_columns].sum(axis=1)
    if "max_asset_weight" not in weights_df.columns and weight_columns:
        weights_df = weights_df.copy()
        weights_df["max_asset_weight"] = weights_df[weight_columns].max(axis=1)
    if "positive_asset_count" not in weights_df.columns and weight_columns:
        weights_df = weights_df.copy()
        weights_df["positive_asset_count"] = (weights_df[weight_columns] > 0).sum(axis=1)

    return {
        "cash_weight": weights_df["cash_weight"].to_numpy() if "cash_weight" in weights_df.columns else None,
        "max_asset_weight": weights_df["max_asset_weight"].to_numpy()
        if "max_asset_weight" in weights_df.columns
        else None,
        "positive_asset_count": weights_df["positive_asset_count"].to_numpy()
        if "positive_asset_count" in weights_df.columns
        else None,
    }


def _align_by_dates(df, common_dates):
    return df.loc[df["Date"].isin(common_dates)].sort_values("Date").reset_index(drop=True)


def _first_numeric_column_value(df, column: str, default: float = 0.0) -> float:
    if column not in df.columns:
        return float(default)
    values = df[column].dropna()
    if values.empty:
        return float(default)
    return float(values.iloc[0])


def _first_string_column_value(df, column: str, default: str) -> str:
    if column not in df.columns:
        return default
    values = df[column].dropna()
    if values.empty:
        return default
    return str(values.iloc[0])


def _optional_series(df, column: str):
    return df[column].to_numpy() if column in df.columns else None


def _load_classical_backtest_curve(path: Path = CLASSICAL_BACKTEST_PATH):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    if not path.exists():
        return None, path
    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"Classical backtest curve missing Date column: {path}")
    if "strategy_net_return" not in df.columns:
        raise ValueError(f"Classical backtest curve missing strategy_net_return column: {path}")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True), path


def _classical_backtest_row(classical_curve, classical_path: Path, common_dates, primary_symbol: str, np) -> dict:
    aligned = _align_by_dates(classical_curve, common_dates)
    if aligned.empty:
        raise ValueError(
            "Classical single-asset baseline unavailable on the common portfolio dates; rerun the classical "
            "forecast and classical backtest artifacts before rebuilding the benchmark comparison."
        )
    return _metric_row(
        label=f"Same-sample {primary_symbol} classical ARIMA-family baseline",
        category="single_asset_context",
        simple_returns=aligned["strategy_net_return"].to_numpy(),
        sharpe_returns=_optional_series(aligned, "strategy_excess_return"),
        annual_risk_free_rate=_first_numeric_column_value(
            aligned,
            "annual_risk_free_rate",
            default=DEFAULT_ANNUAL_RISK_FREE_RATE,
        ),
        dates=aligned["Date"],
        np=np,
        turnover=_optional_series(aligned, "position_change"),
        transaction_cost=_optional_series(aligned, "transaction_cost"),
        exposure=_optional_series(aligned, "strategy_weight"),
        cash_weight=_optional_series(aligned, "cash_weight"),
        max_asset_weight=_optional_series(aligned, "strategy_weight"),
        positive_asset_count=_optional_series(aligned, "strategy_weight"),
        source_path=classical_path,
        notes="Main course-native single-asset baseline aligned to the same realized dates.",
    )


def build_benchmark_comparison(
    current_tag: str = CURRENT_TAG,
    earlier_tag: str = EARLIER_TAG,
    primary_symbol: str = "2800.HK",
    annual_risk_free_rate: float | None = None,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")

    current_curve, current_curve_path = _load_curve(current_tag)
    if current_curve is None:
        raise FileNotFoundError(f"Current portfolio curve not found: {current_curve_path}")

    earlier_curve, earlier_curve_path = _load_curve(earlier_tag)
    available_curves = [current_curve]
    earlier_available = earlier_curve is not None
    if earlier_available:
        available_curves.append(earlier_curve)

    common_dates = set(available_curves[0]["Date"])
    for frame in available_curves[1:]:
        common_dates = common_dates.intersection(set(frame["Date"]))
    common_dates = sorted(common_dates)
    if not common_dates:
        raise ValueError("No overlapping dates found across available portfolio curves.")

    current_curve = _align_by_dates(current_curve, common_dates)
    baseline_risk_free_rate = (
        float(annual_risk_free_rate)
        if annual_risk_free_rate is not None
        else _first_numeric_column_value(
            current_curve,
            "annual_risk_free_rate",
            default=DEFAULT_ANNUAL_RISK_FREE_RATE,
        )
    )
    baseline_cost_model = _first_string_column_value(current_curve, "transaction_cost_model", default="simple-bps")
    current_weights, current_weights_path = _load_weights(current_tag)
    current_weights = _align_by_dates(current_weights, common_dates) if current_weights is not None else None
    current_audit = _weight_audit_columns(current_weights, np)

    rows = [
        _metric_row(
            label="Current ARIMA/GARCH risk-adjusted PCA portfolio",
            category="portfolio_variant",
            simple_returns=current_curve["portfolio_net_return"].to_numpy(),
            sharpe_returns=_optional_series(current_curve, "portfolio_excess_return"),
            annual_risk_free_rate=_first_numeric_column_value(
                current_curve,
                "annual_risk_free_rate",
                default=DEFAULT_ANNUAL_RISK_FREE_RATE,
            ),
            dates=current_curve["Date"],
            np=np,
            turnover=current_curve["turnover"].to_numpy() if "turnover" in current_curve.columns else None,
            transaction_cost=current_curve["transaction_cost"].to_numpy()
            if "transaction_cost" in current_curve.columns
            else None,
            exposure=current_curve["exposure"].to_numpy() if "exposure" in current_curve.columns else None,
            cash_weight=current_curve["cash_weight"].to_numpy() if "cash_weight" in current_curve.columns else current_audit["cash_weight"],
            max_asset_weight=current_curve["max_asset_weight"].to_numpy()
            if "max_asset_weight" in current_curve.columns
            else current_audit["max_asset_weight"],
            positive_asset_count=current_curve["positive_asset_count"].to_numpy()
            if "positive_asset_count" in current_curve.columns
            else current_audit["positive_asset_count"],
            source_path=current_curve_path,
            notes="Current main specification.",
        ),
        _metric_row(
            label="Equal-weight buy-and-hold",
            category="simple_benchmark",
            simple_returns=current_curve["equal_weight_buy_hold_return"].to_numpy(),
            sharpe_returns=_optional_series(current_curve, "equal_weight_buy_hold_excess_return"),
            annual_risk_free_rate=_first_numeric_column_value(
                current_curve,
                "annual_risk_free_rate",
                default=DEFAULT_ANNUAL_RISK_FREE_RATE,
            ),
            dates=current_curve["Date"],
            np=np,
            source_path=current_curve_path,
            notes="Same dates as current portfolio curve.",
        ),
        _metric_row(
            label="Equal-weight rebalanced",
            category="simple_benchmark",
            simple_returns=current_curve["equal_weight_rebalanced_return"].to_numpy(),
            sharpe_returns=_optional_series(current_curve, "equal_weight_rebalanced_excess_return"),
            annual_risk_free_rate=_first_numeric_column_value(
                current_curve,
                "annual_risk_free_rate",
                default=DEFAULT_ANNUAL_RISK_FREE_RATE,
            ),
            dates=current_curve["Date"],
            np=np,
            source_path=current_curve_path,
            notes="Same dates as current portfolio curve.",
        ),
    ]

    if earlier_available:
        earlier_curve = _align_by_dates(earlier_curve, common_dates)
        earlier_weights, earlier_weights_path = _load_weights(earlier_tag)
        earlier_weights = _align_by_dates(earlier_weights, common_dates) if earlier_weights is not None else None
        earlier_audit = _weight_audit_columns(earlier_weights, np)
        rows.append(
            _metric_row(
                label="Earlier PCA + AR(1) portfolio",
                category="portfolio_variant",
                simple_returns=earlier_curve["portfolio_net_return"].to_numpy(),
                sharpe_returns=_optional_series(earlier_curve, "portfolio_excess_return"),
                annual_risk_free_rate=_first_numeric_column_value(
                    earlier_curve,
                    "annual_risk_free_rate",
                    default=DEFAULT_ANNUAL_RISK_FREE_RATE,
                ),
                dates=earlier_curve["Date"],
                np=np,
                turnover=earlier_curve["turnover"].to_numpy() if "turnover" in earlier_curve.columns else None,
                transaction_cost=earlier_curve["transaction_cost"].to_numpy()
                if "transaction_cost" in earlier_curve.columns
                else None,
                exposure=earlier_curve["exposure"].to_numpy() if "exposure" in earlier_curve.columns else None,
                cash_weight=earlier_curve["cash_weight"].to_numpy()
                if "cash_weight" in earlier_curve.columns
                else earlier_audit["cash_weight"],
                max_asset_weight=earlier_curve["max_asset_weight"].to_numpy()
                if "max_asset_weight" in earlier_curve.columns
                else earlier_audit["max_asset_weight"],
                positive_asset_count=earlier_curve["positive_asset_count"].to_numpy()
                if "positive_asset_count" in earlier_curve.columns
                else earlier_audit["positive_asset_count"],
                source_path=earlier_curve_path,
                notes="Earlier generated PCA portfolio output.",
            )
        )

    classical_error = ""
    try:
        classical_curve, classical_path = _load_classical_backtest_curve()
        if classical_curve is None:
            classical_error = CLASSICAL_BACKTEST_MISSING_HINT
        else:
            rows.append(_classical_backtest_row(classical_curve, classical_path, common_dates, primary_symbol, np))
    except Exception as exc:
        classical_error = f"{CLASSICAL_BACKTEST_MISSING_HINT} Details: {exc}"

    baseline_error = ""
    try:
        baseline = _build_aligned_primary_baseline(
            symbol=primary_symbol,
            portfolio_test_dates=pd.DatetimeIndex(common_dates),
            transaction_cost_bps=5.0,
            slippage_bps=0.0,
            cost_model=baseline_cost_model,
            initial_capital=1_000_000.0,
            annual_risk_free_rate=baseline_risk_free_rate,
        )
        rows.append(
            {
                "strategy": f"Same-sample {primary_symbol} Ridge ML comparison",
                "category": "single_asset_context",
                "same_sample": True,
                "sample_start": baseline["test_start_date"],
                "sample_end": baseline["test_end_date"],
                "rows": baseline["test_rows"],
                "total_return": baseline["strategy_total_return"],
                "annual_return": baseline["strategy_annual_return"],
                "annual_volatility": baseline["strategy_annual_volatility"],
                "sharpe": baseline["strategy_sharpe"],
                "annual_risk_free_rate": baseline["annual_risk_free_rate"],
                "sharpe_return_source": "excess_return",
                "max_drawdown": baseline["strategy_max_drawdown"],
                "var_95": baseline["strategy_var_95"],
                "cvar_95": baseline["strategy_cvar_95"],
                "var_99": baseline["strategy_var_99"],
                "cvar_99": baseline["strategy_cvar_99"],
                "average_turnover": "",
                "total_turnover": baseline["total_turnover"],
                "transaction_cost_paid": baseline["transaction_cost_paid"],
                "average_exposure": baseline["exposure_ratio"],
                "average_cash_weight": baseline.get("average_cash_weight", 1.0 - baseline["exposure_ratio"]),
                "average_max_asset_weight": baseline["exposure_ratio"],
                "maximum_observed_max_asset_weight": "",
                "average_positive_asset_count": baseline["exposure_ratio"],
                "source_path": "computed from existing 2800.HK feature data on common portfolio dates",
                "notes": "Optional Ridge ML comparison aligned to the same realized dates.",
            }
        )
    except Exception as exc:
        baseline_error = str(exc)

    comparison_df = pd.DataFrame(rows)
    comparison_df = comparison_df.sort_values(
        by=["total_return", "sharpe"],
        ascending=[False, False],
    ).reset_index(drop=True)

    output_path = PROJECT_ROOT / "data" / "processed" / "benchmark_comparison_main.csv"
    comparison_df.to_csv(output_path, index=False)

    return {
        "comparison": comparison_df,
        "output_path": output_path,
        "current_tag": current_tag,
        "earlier_tag": earlier_tag,
        "earlier_available": earlier_available,
        "earlier_path": earlier_curve_path,
        "primary_symbol": primary_symbol,
        "annual_risk_free_rate": baseline_risk_free_rate,
        "classical_error": classical_error,
        "baseline_error": baseline_error,
        "common_start": common_dates[0].strftime("%Y-%m-%d"),
        "common_end": common_dates[-1].strftime("%Y-%m-%d"),
        "common_rows": len(common_dates),
    }


def _fmt_pct(value) -> str:
    if value == "":
        return ""
    return f"{float(value):.2%}"


def _fmt_num(value) -> str:
    if value == "":
        return ""
    return f"{float(value):.3f}"


def _markdown_table(df, columns: list[str]) -> list[str]:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, separator]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if column in {
                "total_return",
                "annual_return",
                "annual_volatility",
                "max_drawdown",
                "var_95",
                "cvar_95",
                "var_99",
                "cvar_99",
                "transaction_cost_paid",
                "average_exposure",
                "average_cash_weight",
                "average_max_asset_weight",
                "maximum_observed_max_asset_weight",
            }:
                values.append(_fmt_pct(value))
            elif column in {"sharpe", "average_turnover", "total_turnover", "average_positive_asset_count"}:
                values.append(_fmt_num(value))
            elif column == "annual_risk_free_rate":
                values.append(_fmt_pct(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def write_benchmark_report(result: dict) -> Path:
    df = result["comparison"]
    report_path = PROJECT_ROOT / "reports" / "benchmark_comparison_main.md"
    current = df.loc[df["strategy"] == "Current ARIMA/GARCH risk-adjusted PCA portfolio"]
    buy_hold = df.loc[df["strategy"] == "Equal-weight buy-and-hold"]
    rebalanced = df.loc[df["strategy"] == "Equal-weight rebalanced"]
    earlier = df.loc[df["strategy"] == "Earlier PCA + AR(1) portfolio"]

    lines = [
        "# Benchmark Comparison: Main Portfolio Results",
        "",
        "## Setup and Sample Alignment",
        "",
        f"- Common test sample: `{result['common_start']}` to `{result['common_end']}` (`{result['common_rows']}` rows).",
        f"- Current portfolio tag: `{result['current_tag']}`.",
        f"- Earlier portfolio tag: `{result['earlier_tag']}`.",
        f"- Risk-free rate used for recomputed same-sample Ridge ML comparison: `{result['annual_risk_free_rate']:.6%}`.",
        "- All portfolio and equal-weight benchmark rows are recomputed from daily return columns on the common date intersection.",
        "- The 2800.HK classical ARIMA-family row is the main course-native single-asset context row, aligned to overlapping realized dates from its generated backtest curve.",
        "- The 2800.HK Ridge row is retained only as an optional Chapter 8 ML comparison.",
        "- The single-asset context rows are not multi-asset portfolio benchmarks.",
        "- Sharpe uses existing excess-return columns when they are available; older artifacts without those columns fall back to raw daily returns.",
        "- VaR and CVaR are historical signed daily return tail metrics; more negative values indicate larger downside tail losses.",
        "",
    ]
    if not result["earlier_available"]:
        lines.append(f"- Earlier PCA + AR(1) output unavailable: `{_project_relative_path(result['earlier_path'])}`.")
        lines.append("")
    if result["baseline_error"]:
        lines.append(f"- Same-sample 2800.HK Ridge ML comparison unavailable: `{result['baseline_error']}`.")
        lines.append("")
    if result["classical_error"]:
        lines.append(f"- {result['classical_error']}")
        lines.append("")

    lines.extend(
        [
            "## Strategy Comparison",
            "",
            *_markdown_table(
                df,
                [
                    "strategy",
                    "total_return",
                    "annual_return",
                    "annual_volatility",
                    "sharpe",
                    "sharpe_return_source",
                    "max_drawdown",
                ],
            ),
            "",
            "## Risk Comparison",
            "",
            *_markdown_table(
                df,
                ["strategy", "var_95", "cvar_95", "var_99", "cvar_99"],
            ),
            "",
            "## Turnover and Transaction-Cost Comparison",
            "",
            *_markdown_table(
                df,
                [
                    "strategy",
                    "average_turnover",
                    "total_turnover",
                    "transaction_cost_paid",
                    "average_exposure",
                    "average_cash_weight",
                ],
            ),
            "",
            "## Concentration Audit",
            "",
            *_markdown_table(
                df,
                [
                    "strategy",
                    "average_max_asset_weight",
                    "maximum_observed_max_asset_weight",
                    "average_positive_asset_count",
                ],
            ),
            "",
            "## Interpretation for Final Report",
            "",
        ]
    )

    if not current.empty:
        current_row = current.iloc[0]
        if not buy_hold.empty:
            buy_hold_row = buy_hold.iloc[0]
            delta = current_row["total_return"] - buy_hold_row["total_return"]
            if delta >= 0:
                lines.append(
                    f"- The current ARIMA/GARCH risk-adjusted PCA portfolio beats equal-weight buy-and-hold by `{delta:.2%}` percentage points of total return on the common sample."
                )
            else:
                lines.append(
                    f"- The current ARIMA/GARCH risk-adjusted PCA portfolio trails equal-weight buy-and-hold by `{abs(delta):.2%}` percentage points of total return on the common sample."
                )
        if not rebalanced.empty:
            rebalanced_row = rebalanced.iloc[0]
            delta = current_row["total_return"] - rebalanced_row["total_return"]
            if delta >= 0:
                lines.append(
                    f"- The current portfolio beats equal-weight rebalanced by `{delta:.2%}` percentage points of total return."
                )
            else:
                lines.append(
                    f"- The current portfolio trails equal-weight rebalanced by `{abs(delta):.2%}` percentage points of total return."
                )
        if not earlier.empty:
            earlier_row = earlier.iloc[0]
            delta = current_row["total_return"] - earlier_row["total_return"]
            if delta >= 0:
                lines.append(
                    f"- The current portfolio beats the earlier PCA + AR(1) variant by `{delta:.2%}` percentage points of total return."
                )
            else:
                lines.append(
                    f"- The current portfolio trails the earlier PCA + AR(1) variant by `{abs(delta):.2%}` percentage points of total return."
                )
    lines.extend(
        [
            "- The upgraded specification is more methodologically defensible for the course narrative because it separates latent factor forecasting from residual risk modeling and uses risk-adjusted allocation scores.",
            "- The comparison also makes clear that stronger methodology does not automatically dominate simpler allocation benchmarks on raw return or Sharpe.",
            "",
            "## Limitations",
            "",
            "- This comparison reads existing generated artifacts and does not rerun missing variants.",
            "- The same-sample comparison is limited to dates available in the generated portfolio curves.",
            "- The 2800.HK row is supporting context, not a multi-asset portfolio benchmark.",
            "- Historical VaR/CVaR are sample estimates and are sensitive to the realized test window.",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the main same-sample benchmark comparison for the ELEC4545 portfolio results."
    )
    parser.add_argument("--current-tag", default=CURRENT_TAG, help="Output tag for the current main portfolio.")
    parser.add_argument("--earlier-tag", default=EARLIER_TAG, help="Output tag for the earlier PCA + AR(1) portfolio.")
    parser.add_argument("--primary-symbol", default="2800.HK", help="Single-asset context comparison symbol.")
    parser.add_argument(
        "--annual-risk-free-rate",
        type=float,
        default=None,
        help=(
            "Override the annual risk-free rate used when recomputing the same-sample Ridge ML comparison. "
            "If source artifacts lack a risk-free column, the fallback default is 1.8%, referencing the current "
            "Futu HKD money-market fund yield assumption."
        ),
    )
    parser.add_argument("--write-report", action="store_true", help="Write reports/benchmark_comparison_main.md.")
    args = parser.parse_args()

    try:
        result = build_benchmark_comparison(
            current_tag=args.current_tag,
            earlier_tag=args.earlier_tag,
            primary_symbol=args.primary_symbol,
            annual_risk_free_rate=args.annual_risk_free_rate,
        )
        print("Benchmark comparison")
        print("--------------------")
        print(f"Common sample: {result['common_start']} to {result['common_end']} ({result['common_rows']} rows)")
        print(f"Baseline risk-free rate: {result['annual_risk_free_rate']:.6%}")
        print(f"Saved CSV: {_project_relative_path(result['output_path'])}")
        if not result["earlier_available"]:
            print(f"Earlier PCA + AR(1) output unavailable: {_project_relative_path(result['earlier_path'])}")
        if result["baseline_error"]:
            print(f"Ridge ML comparison unavailable: {result['baseline_error']}")
        if result["classical_error"]:
            print(result["classical_error"])
        print("")
        print(result["comparison"][["strategy", "total_return", "sharpe", "max_drawdown"]].to_string(index=False))
        if args.write_report:
            report_path = write_benchmark_report(result)
            print(f"\nSaved benchmark comparison report to: {_project_relative_path(report_path)}")
        return 0
    except Exception as exc:
        print(f"Benchmark comparison failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
