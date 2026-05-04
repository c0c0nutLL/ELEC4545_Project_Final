from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
TRADING_DAYS_PER_YEAR = 252
DEFAULT_SPREAD_GRID_BPS = [0.0, 1.0, 2.0, 5.0, 10.0]
DEFAULT_PORTFOLIO_CURVE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multi_asset_portfolio_curve_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv"
)
DEFAULT_SINGLE_ASSET_CURVE = PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_costfutufixed_backtest_curve.csv"
DEFAULT_BENCHMARK_COMPARISON = PROJECT_ROOT / "data" / "processed" / "benchmark_comparison_main.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "friction_sensitivity_main.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "friction_sensitivity_main.md"


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


@dataclass(frozen=True)
class ReturnSpec:
    strategy_name: str
    category: str
    source_curve: Path
    return_column: str
    cost_driver_column: str | None
    excess_return_column: str | None = None
    base_transaction_cost_column: str | None = None
    notes: str = ""


def _project_relative_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _parse_grid(text: str | None) -> list[float]:
    if not text:
        return DEFAULT_SPREAD_GRID_BPS
    values = []
    for item in text.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        value = float(stripped)
        if value < 0:
            raise ValueError("one_way_spread_bps grid values must be non-negative.")
        values.append(value)
    if not values:
        raise ValueError("Spread grid cannot be empty.")
    return values


def _load_curve(path: Path):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("Date").reset_index(drop=True)
    return df


def _annualized_return(simple_returns, np) -> float:
    if len(simple_returns) == 0:
        return 0.0
    cumulative = np.prod(1.0 + simple_returns)
    return float(cumulative ** (TRADING_DAYS_PER_YEAR / len(simple_returns)) - 1.0)


def _annualized_volatility(simple_returns, np) -> float:
    if len(simple_returns) <= 1:
        return 0.0
    return float(np.std(simple_returns, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def _sharpe_ratio(simple_returns, np) -> float:
    if len(simple_returns) <= 1:
        return 0.0
    vol = np.std(simple_returns, ddof=1)
    if vol == 0:
        return 0.0
    return float((np.mean(simple_returns) / vol) * np.sqrt(TRADING_DAYS_PER_YEAR))


def _max_drawdown(simple_returns, np) -> float:
    if len(simple_returns) == 0:
        return 0.0
    equity_curve = np.cumprod(1.0 + simple_returns)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = equity_curve / running_peak - 1.0
    return float(np.min(drawdowns))


def _clean_numeric_series(df, column: str, pd):
    return pd.to_numeric(df[column], errors="coerce")


def _build_specs(portfolio_curve: Path, single_asset_curve: Path) -> list[ReturnSpec]:
    spread_note = (
        "Post-hoc daily-data sensitivity. one_way_spread_bps is an assumed one-way "
        "implementation shortfall/slippage proxy, not an observed bid-ask quote."
    )
    no_turnover_note = (
        "No benchmark-specific turnover column is available in the source curve; extra spread cost is set to zero."
    )
    return [
        ReturnSpec(
            strategy_name="Current multi-asset strategy",
            category="main_strategy",
            source_curve=portfolio_curve,
            return_column="portfolio_net_return",
            excess_return_column="portfolio_excess_return",
            cost_driver_column="turnover",
            base_transaction_cost_column="transaction_cost",
            notes=spread_note,
        ),
        ReturnSpec(
            strategy_name="Equal-weight buy-and-hold",
            category="benchmark",
            source_curve=portfolio_curve,
            return_column="equal_weight_buy_hold_return",
            excess_return_column="equal_weight_buy_hold_excess_return",
            cost_driver_column=None,
            base_transaction_cost_column=None,
            notes=f"{spread_note} {no_turnover_note}",
        ),
        ReturnSpec(
            strategy_name="Equal-weight rebalanced",
            category="benchmark",
            source_curve=portfolio_curve,
            return_column="equal_weight_rebalanced_return",
            excess_return_column="equal_weight_rebalanced_excess_return",
            cost_driver_column=None,
            base_transaction_cost_column=None,
            notes=f"{spread_note} {no_turnover_note}",
        ),
        ReturnSpec(
            strategy_name="2800.HK single-asset strategy",
            category="single_asset_context",
            source_curve=single_asset_curve,
            return_column="strategy_net_return",
            excess_return_column="strategy_excess_return",
            cost_driver_column="position_change",
            base_transaction_cost_column="transaction_cost",
            notes=spread_note,
        ),
        ReturnSpec(
            strategy_name="2800.HK buy-and-hold",
            category="single_asset_benchmark",
            source_curve=single_asset_curve,
            return_column="buy_hold_simple_return",
            excess_return_column="buy_hold_excess_return",
            cost_driver_column=None,
            base_transaction_cost_column=None,
            notes=f"{spread_note} {no_turnover_note}",
        ),
    ]


def _evaluate_spec(spec: ReturnSpec, df, grid_bps: list[float], np, pd) -> list[dict]:
    missing_columns = [spec.return_column]
    if spec.cost_driver_column:
        missing_columns.append(spec.cost_driver_column)
    missing_columns = [column for column in missing_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{_project_relative_path(spec.source_curve)} is missing columns: {missing_columns}")

    base_returns = _clean_numeric_series(df, spec.return_column, pd)
    cost_driver = (
        _clean_numeric_series(df, spec.cost_driver_column, pd)
        if spec.cost_driver_column is not None
        else pd.Series(0.0, index=df.index)
    )
    valid_mask = base_returns.notna() & cost_driver.notna()

    if spec.excess_return_column and spec.excess_return_column in df.columns:
        excess_returns = _clean_numeric_series(df, spec.excess_return_column, pd)
        valid_mask = valid_mask & excess_returns.notna()
        sharpe_source = "excess_return"
    else:
        excess_returns = None
        sharpe_source = "raw_adjusted_return"

    if "Date" in df.columns:
        valid_mask = valid_mask & df["Date"].notna()

    clean_base_returns = base_returns.loc[valid_mask].to_numpy(dtype=float)
    clean_cost_driver = cost_driver.loc[valid_mask].to_numpy(dtype=float)
    clean_excess_returns = (
        excess_returns.loc[valid_mask].to_numpy(dtype=float) if excess_returns is not None else None
    )
    if len(clean_base_returns) == 0:
        raise ValueError(f"No usable return rows for {spec.strategy_name} in {_project_relative_path(spec.source_curve)}.")

    if spec.base_transaction_cost_column and spec.base_transaction_cost_column in df.columns:
        base_cost = float(_clean_numeric_series(df.loc[valid_mask], spec.base_transaction_cost_column, pd).fillna(0.0).sum())
    else:
        base_cost = np.nan

    if "Date" in df.columns:
        clean_dates = df.loc[valid_mask, "Date"]
        sample_start = clean_dates.min().strftime("%Y-%m-%d")
        sample_end = clean_dates.max().strftime("%Y-%m-%d")
    else:
        sample_start = ""
        sample_end = ""

    rows = []
    for one_way_spread_bps in grid_bps:
        extra_cost = clean_cost_driver * (float(one_way_spread_bps) / 10000.0)
        adjusted_returns = clean_base_returns - extra_cost
        sharpe_returns = (
            clean_excess_returns - extra_cost if clean_excess_returns is not None else adjusted_returns
        )
        rows.append(
            {
                "strategy_name": spec.strategy_name,
                "category": spec.category,
                "source_curve": _project_relative_path(spec.source_curve),
                "one_way_spread_bps": float(one_way_spread_bps),
                "sample_start": sample_start,
                "sample_end": sample_end,
                "rows": int(len(adjusted_returns)),
                "total_return": float(np.prod(1.0 + adjusted_returns) - 1.0),
                "annual_return": _annualized_return(adjusted_returns, np),
                "annual_volatility": _annualized_volatility(adjusted_returns, np),
                "sharpe": _sharpe_ratio(sharpe_returns, np),
                "sharpe_return_source": sharpe_source,
                "max_drawdown": _max_drawdown(adjusted_returns, np),
                "total_turnover": float(np.sum(clean_cost_driver)),
                "extra_spread_cost_paid": float(np.sum(extra_cost)),
                "base_transaction_cost_paid": base_cost,
                "notes": spec.notes,
            }
        )
    return rows


def build_friction_sensitivity(
    grid_bps: list[float] | None = None,
    portfolio_curve: Path = DEFAULT_PORTFOLIO_CURVE,
    single_asset_curve: Path = DEFAULT_SINGLE_ASSET_CURVE,
    benchmark_comparison: Path = DEFAULT_BENCHMARK_COMPARISON,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")

    grid_bps = grid_bps or DEFAULT_SPREAD_GRID_BPS
    rows: list[dict] = []
    missing_inputs: list[str] = []
    skipped_specs: list[str] = []
    curve_cache = {}

    for spec in _build_specs(portfolio_curve=portfolio_curve, single_asset_curve=single_asset_curve):
        if not spec.source_curve.exists():
            missing = _project_relative_path(spec.source_curve)
            if missing not in missing_inputs:
                missing_inputs.append(missing)
            skipped_specs.append(f"{spec.strategy_name}: missing {missing}")
            continue

        try:
            if spec.source_curve not in curve_cache:
                curve_cache[spec.source_curve] = _load_curve(spec.source_curve)
            rows.extend(_evaluate_spec(spec, curve_cache[spec.source_curve], grid_bps=grid_bps, np=np, pd=pd))
        except Exception as exc:
            skipped_specs.append(f"{spec.strategy_name}: {exc}")

    if not rows:
        raise FileNotFoundError("No usable curve inputs were available for friction sensitivity analysis.")

    if not benchmark_comparison.exists():
        missing_inputs.append(_project_relative_path(benchmark_comparison))

    result_df = pd.DataFrame(rows)
    result_df = result_df.sort_values(["strategy_name", "one_way_spread_bps"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    return {
        "table": result_df,
        "output_csv": output_csv,
        "grid_bps": grid_bps,
        "missing_inputs": missing_inputs,
        "skipped_specs": skipped_specs,
        "benchmark_comparison_available": benchmark_comparison.exists(),
    }


def _fmt_pct(value) -> str:
    if value != value:
        return ""
    return f"{float(value):.2%}"


def _fmt_num(value) -> str:
    if value != value:
        return ""
    return f"{float(value):.3f}"


def _fmt_bps(value) -> str:
    return f"{float(value):g}"


def _markdown_table(df) -> list[str]:
    columns = [
        "strategy_name",
        "one_way_spread_bps",
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
        "total_turnover",
        "extra_spread_cost_paid",
        "base_transaction_cost_paid",
        "sharpe_return_source",
    ]
    labels = [
        "strategy",
        "spread bps",
        "total return",
        "annual return",
        "annual vol",
        "Sharpe",
        "max drawdown",
        "total turnover",
        "extra spread cost",
        "base cost",
        "Sharpe source",
    ]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(labels)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if column in {
                "total_return",
                "annual_return",
                "annual_volatility",
                "max_drawdown",
                "extra_spread_cost_paid",
                "base_transaction_cost_paid",
            }:
                values.append(_fmt_pct(value))
            elif column in {"sharpe", "total_turnover"}:
                values.append(_fmt_num(value))
            elif column == "one_way_spread_bps":
                values.append(_fmt_bps(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _robustness_comment(df) -> str:
    current = df.loc[df["strategy_name"] == "Current multi-asset strategy"].sort_values("one_way_spread_bps")
    if current.empty:
        return "The current multi-asset strategy row was unavailable, so robustness cannot be assessed."

    base = current.iloc[0]
    stressed = current.iloc[-1]
    max_bps = stressed["one_way_spread_bps"]
    return_delta = stressed["total_return"] - base["total_return"]
    if stressed["total_return"] > 0 and stressed["sharpe"] > 0:
        return (
            f"At {max_bps:g} bps one-way assumed spread/slippage, the current multi-asset strategy remains "
            f"positive on total return ({stressed['total_return']:.2%}) with Sharpe {stressed['sharpe']:.3f}; "
            f"total return is {abs(return_delta) * 100.0:.2f} percentage points lower than the 0 bps case."
        )
    return (
        f"At {max_bps:g} bps one-way assumed spread/slippage, the current multi-asset strategy is not robust "
        f"on the simple positive-return/positive-Sharpe check: total return {stressed['total_return']:.2%}, "
        f"Sharpe {stressed['sharpe']:.3f}."
    )


def write_report(result: dict, report_path: Path = DEFAULT_REPORT_PATH) -> Path:
    df = result["table"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Friction Sensitivity: One-Way Spread/Slippage Assumptions",
        "",
        "## Scope",
        "",
        "- This is a daily-data sensitivity analysis using existing generated curve CSVs.",
        "- The project does not observe real bid/ask quote data in these artifacts; the available data is daily OHLCV and generated return curves.",
        "- `one_way_spread_bps` is an assumption-based one-way implementation shortfall/slippage proxy in basis points.",
        "- The post-hoc adjustment is `adjusted_return = base_return - turnover_or_position_change * one_way_spread_bps / 10000`.",
        "- Equal-weight buy-and-hold and equal-weight rebalanced benchmark rows are not friction-adjusted because the source curve does not provide benchmark-specific turnover columns; this is marked in the CSV notes.",
        "",
        "## Inputs",
        "",
        f"- Output CSV: `{_project_relative_path(result['output_csv'])}`",
        f"- Sensitivity grid: `{', '.join(_fmt_bps(item) for item in result['grid_bps'])}` bps",
        f"- Benchmark comparison artifact available: `{result['benchmark_comparison_available']}`",
        "",
    ]
    if result["missing_inputs"]:
        lines.append(f"- Missing input artifact(s): `{', '.join(result['missing_inputs'])}`")
    else:
        lines.append("- Missing input artifact(s): `none`")
    if result["skipped_specs"]:
        lines.append(f"- Skipped strategy specification(s): `{'; '.join(result['skipped_specs'])}`")
    else:
        lines.append("- Skipped strategy specification(s): `none`")

    lines.extend(
        [
            "",
            "## Sensitivity Table",
            "",
            *_markdown_table(df),
            "",
            "## Benchmark Friction Treatment",
            "",
            "- Equal-weight buy-and-hold and equal-weight rebalanced rows are displayed as reference benchmarks only.",
            "- They are not adjusted for the one-way spread/slippage grid because the generated curve artifact does not contain benchmark-specific turnover needed for a defensible post-hoc cost deduction.",
            "",
            "## Robustness Read",
            "",
            f"- {_robustness_comment(df)}",
            "",
            "## Limitations",
            "",
            "- These rows are not observed bid-ask spread estimates.",
            "- The table does not rerun forecasts, PCA, ARIMA, GARCH, or allocation decisions under different costs.",
            "- Because this is a post-hoc return adjustment, it captures first-order cost drag from assumed implementation shortfall but not strategy behavior changes caused by wider spreads.",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a post-backtest daily-data spread/slippage sensitivity table."
    )
    parser.add_argument(
        "--spread-grid-bps",
        default=None,
        help="Comma-separated one-way spread/slippage assumptions in bps. Default: 0,1,2,5,10.",
    )
    parser.add_argument("--portfolio-curve", type=Path, default=DEFAULT_PORTFOLIO_CURVE)
    parser.add_argument("--single-asset-curve", type=Path, default=DEFAULT_SINGLE_ASSET_CURVE)
    parser.add_argument("--benchmark-comparison", type=Path, default=DEFAULT_BENCHMARK_COMPARISON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--write-report", action="store_true", help="Write reports/friction_sensitivity_main.md.")
    args = parser.parse_args()

    try:
        result = build_friction_sensitivity(
            grid_bps=_parse_grid(args.spread_grid_bps),
            portfolio_curve=args.portfolio_curve,
            single_asset_curve=args.single_asset_curve,
            benchmark_comparison=args.benchmark_comparison,
            output_csv=args.output_csv,
        )
        print("Friction sensitivity")
        print("--------------------")
        print(f"Saved CSV: {_project_relative_path(result['output_csv'])}")
        print(f"Grid bps: {', '.join(_fmt_bps(item) for item in result['grid_bps'])}")
        if result["missing_inputs"]:
            print(f"Missing input artifact(s): {', '.join(result['missing_inputs'])}")
        if result["skipped_specs"]:
            print("Skipped strategy specification(s):")
            for item in result["skipped_specs"]:
                print(f"- {item}")
        print("")
        print(
            result["table"][
                [
                    "strategy_name",
                    "one_way_spread_bps",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "extra_spread_cost_paid",
                ]
            ].to_string(index=False)
        )
        if args.write_report:
            report_path = write_report(result, report_path=args.report_path)
            print(f"\nSaved report: {_project_relative_path(report_path)}")
        return 0
    except Exception as exc:
        print(f"Friction sensitivity failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
