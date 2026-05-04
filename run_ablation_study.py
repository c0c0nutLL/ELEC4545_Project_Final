from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
TRADING_DAYS_PER_YEAR = 252

BENCHMARK_COMPARISON_PATH = PROJECT_ROOT / "data" / "processed" / "benchmark_comparison_main.csv"
SINGLE_ASSET_BACKTEST_PATH = PROJECT_ROOT / "data" / "processed" / "2800_HK_costfutufixed_backtest_curve.csv"
CLASSICAL_BACKTEST_PATH = PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_costfutufixed_backtest_curve.csv"
CLASSICAL_FORECAST_PATH = PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_forecast_eval.csv"
FRICTION_SENSITIVITY_PATH = PROJECT_ROOT / "data" / "processed" / "friction_sensitivity_main.csv"
CURRENT_PORTFOLIO_CURVE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multi_asset_portfolio_curve_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv"
)
OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "ablation_study_main.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "ablation_study_main.md"


ABLATION_COLUMNS = [
    "layer_order",
    "model_variant",
    "asset_scope",
    "forecasting_method",
    "risk_model",
    "allocation_rule",
    "practical_friction",
    "total_return",
    "annual_return",
    "annual_volatility",
    "sharpe",
    "sharpe_return_source",
    "max_drawdown",
    "transaction_cost_paid",
    "total_turnover",
    "source_artifact",
    "notes",
]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _project_relative_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _read_csv(path: Path):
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


def _metric_dict(simple_returns, np, sharpe_returns=None) -> dict:
    returns = np.asarray(simple_returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    sharpe_input = returns if sharpe_returns is None else np.asarray(sharpe_returns, dtype=float)
    sharpe_input = sharpe_input[~np.isnan(sharpe_input)]
    return {
        "total_return": float(np.prod(1.0 + returns) - 1.0) if len(returns) else np.nan,
        "annual_return": _annualized_return(returns, np) if len(returns) else np.nan,
        "annual_volatility": _annualized_volatility(returns, np) if len(returns) else np.nan,
        "sharpe": _sharpe_ratio(sharpe_input, np) if len(sharpe_input) else np.nan,
        "max_drawdown": _max_drawdown(returns, np) if len(returns) else np.nan,
    }


def _base_row(
    layer_order: int,
    model_variant: str,
    asset_scope: str,
    forecasting_method: str,
    risk_model: str,
    allocation_rule: str,
    practical_friction: str,
    source_artifact: Path | str,
    notes: str,
) -> dict:
    return {
        "layer_order": layer_order,
        "model_variant": model_variant,
        "asset_scope": asset_scope,
        "forecasting_method": forecasting_method,
        "risk_model": risk_model,
        "allocation_rule": allocation_rule,
        "practical_friction": practical_friction,
        "total_return": None,
        "annual_return": None,
        "annual_volatility": None,
        "sharpe": None,
        "sharpe_return_source": "",
        "max_drawdown": None,
        "transaction_cost_paid": None,
        "total_turnover": None,
        "source_artifact": _project_relative_path(source_artifact),
        "notes": notes,
    }


def _missing_row(
    layer_order: int,
    model_variant: str,
    asset_scope: str,
    source_artifact: Path,
    notes: str,
) -> dict:
    return _base_row(
        layer_order=layer_order,
        model_variant=model_variant,
        asset_scope=asset_scope,
        forecasting_method="missing artifact",
        risk_model="missing artifact",
        allocation_rule="missing artifact",
        practical_friction="missing artifact",
        source_artifact=source_artifact,
        notes=notes,
    )


def _row_from_benchmark(
    benchmark_df,
    strategy: str,
    layer_order: int,
    model_variant: str,
    asset_scope: str,
    forecasting_method: str,
    risk_model: str,
    allocation_rule: str,
    practical_friction: str,
    notes: str,
) -> dict | None:
    match = benchmark_df.loc[benchmark_df["strategy"] == strategy]
    if match.empty:
        return None
    item = match.iloc[0]
    row = _base_row(
        layer_order=layer_order,
        model_variant=model_variant,
        asset_scope=asset_scope,
        forecasting_method=forecasting_method,
        risk_model=risk_model,
        allocation_rule=allocation_rule,
        practical_friction=practical_friction,
        source_artifact=item.get("source_path", BENCHMARK_COMPARISON_PATH),
        notes=notes,
    )
    for column in [
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe",
        "sharpe_return_source",
        "max_drawdown",
    ]:
        row[column] = item.get(column)
    row["transaction_cost_paid"] = item.get("transaction_cost_paid")
    row["total_turnover"] = item.get("total_turnover")
    return row


def _single_asset_ridge_row(np, pd) -> dict:
    df = _read_csv(SINGLE_ASSET_BACKTEST_PATH)
    returns = pd.to_numeric(df["strategy_net_return"], errors="coerce")
    excess = pd.to_numeric(df["strategy_excess_return"], errors="coerce") if "strategy_excess_return" in df else None
    row = _base_row(
        layer_order=1,
        model_variant="Single-asset Ridge ML comparison",
        asset_scope="2800.HK",
        forecasting_method="Ridge return forecast",
        risk_model="none",
        allocation_rule="long/flat signal",
        practical_friction="Futu fixed cost model in source curve",
        source_artifact=SINGLE_ASSET_BACKTEST_PATH,
        notes="Optional Chapter 8 machine-learning comparison, not the course-native baseline.",
    )
    row.update(_metric_dict(returns.to_numpy(), np, sharpe_returns=excess.to_numpy() if excess is not None else None))
    row["sharpe_return_source"] = "excess_return" if excess is not None else "raw_return"
    row["transaction_cost_paid"] = (
        float(pd.to_numeric(df["transaction_cost"], errors="coerce").fillna(0.0).sum())
        if "transaction_cost" in df
        else None
    )
    row["total_turnover"] = (
        float(pd.to_numeric(df["position_change"], errors="coerce").fillna(0.0).sum())
        if "position_change" in df
        else None
    )
    return row


def _classical_row(np, pd) -> dict:
    source_path = CLASSICAL_BACKTEST_PATH if CLASSICAL_BACKTEST_PATH.exists() else CLASSICAL_FORECAST_PATH
    df = _read_csv(source_path)
    if "strategy_net_return" in df.columns:
        returns = pd.to_numeric(df["strategy_net_return"], errors="coerce")
        excess = pd.to_numeric(df["strategy_excess_return"], errors="coerce") if "strategy_excess_return" in df else None
        transaction_cost_paid = (
            float(pd.to_numeric(df["transaction_cost"], errors="coerce").fillna(0.0).sum())
            if "transaction_cost" in df
            else None
        )
        total_turnover = (
            float(pd.to_numeric(df["position_change"], errors="coerce").fillna(0.0).sum())
            if "position_change" in df
            else None
        )
        practical_friction = "Futu fixed cost model in source curve"
        notes = "Main course-native single-asset classical baseline backtest."
    else:
        returns = pd.to_numeric(df["classical_strategy_simple_return"], errors="coerce")
        excess = None
        transaction_cost_paid = None
        total_turnover = None
        practical_friction = "no additional transaction-cost column in artifact"
        notes = "Main course-native forecast artifact is available, but the classical backtest curve is missing."
    row = _base_row(
        layer_order=1,
        model_variant="Single-asset classical AR/MA/ARMA/ARIMA baseline",
        asset_scope="2800.HK",
        forecasting_method="selected classical time-series model",
        risk_model="none",
        allocation_rule="long/flat signal",
        practical_friction=practical_friction,
        source_artifact=source_path,
        notes=notes,
    )
    row.update(_metric_dict(returns.to_numpy(), np, sharpe_returns=excess.to_numpy() if excess is not None else None))
    row["sharpe_return_source"] = "excess_return" if excess is not None else "raw_return"
    row["transaction_cost_paid"] = transaction_cost_paid
    row["total_turnover"] = total_turnover
    if "classical_strategy_signal" in df:
        signal = pd.to_numeric(df["classical_strategy_signal"], errors="coerce").fillna(0.0)
        row["total_turnover"] = float(signal.diff().fillna(signal).abs().sum())
    return row


def _current_gross_portfolio_row(np, pd) -> dict:
    df = _read_csv(CURRENT_PORTFOLIO_CURVE_PATH)
    returns = pd.to_numeric(df["portfolio_gross_return"], errors="coerce")
    risk_free = (
        pd.to_numeric(df["risk_free_daily_return"], errors="coerce").fillna(0.0)
        if "risk_free_daily_return" in df
        else 0.0
    )
    sharpe_returns = returns - risk_free
    row = _base_row(
        layer_order=6,
        model_variant="Current PCA + ARIMA-family + ARCH/GARCH + risk-adjusted portfolio",
        asset_scope="multi-asset",
        forecasting_method="PCA factors with ARIMA-family mean forecasts",
        risk_model="ARCH/GARCH volatility layer",
        allocation_rule="risk-adjusted factor allocation",
        practical_friction="gross return before source transaction-cost deduction",
        source_artifact=CURRENT_PORTFOLIO_CURVE_PATH,
        notes="Separates the modelling stack from the practical cost layer using the curve's gross-return column.",
    )
    row.update(_metric_dict(returns.to_numpy(), np, sharpe_returns=sharpe_returns.to_numpy()))
    row["sharpe_return_source"] = "gross_excess_return"
    row["transaction_cost_paid"] = 0.0
    row["total_turnover"] = (
        float(pd.to_numeric(df["turnover"], errors="coerce").fillna(0.0).sum()) if "turnover" in df else None
    )
    return row


def _friction_row(friction_df, pd) -> dict | None:
    current = friction_df.loc[friction_df["strategy_name"] == "Current multi-asset strategy"].copy()
    if current.empty:
        return None
    current["one_way_spread_bps"] = pd.to_numeric(current["one_way_spread_bps"], errors="coerce")
    current = current.sort_values("one_way_spread_bps")
    item = current.iloc[-1]
    spread_bps = float(item["one_way_spread_bps"])
    row = _base_row(
        layer_order=8,
        model_variant=f"Current portfolio under friction sensitivity ({spread_bps:g} bps one-way)",
        asset_scope="multi-asset",
        forecasting_method="PCA factors with ARIMA-family mean forecasts",
        risk_model="ARCH/GARCH volatility layer",
        allocation_rule="risk-adjusted factor allocation",
        practical_friction=f"Futu cost model plus {spread_bps:g} bps assumed one-way implementation shortfall",
        source_artifact=FRICTION_SENSITIVITY_PATH,
        notes="Assumption-based daily-data friction sensitivity; not observed bid/ask quote data.",
    )
    for column in ["total_return", "annual_return", "annual_volatility", "sharpe", "sharpe_return_source", "max_drawdown"]:
        row[column] = item.get(column)
    row["transaction_cost_paid"] = item.get("base_transaction_cost_paid")
    row["total_turnover"] = item.get("total_turnover")
    return row


def build_ablation_study(output_csv: Path = OUTPUT_CSV_PATH) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")
    rows: list[dict] = []
    missing_artifacts: list[str] = []
    skipped_items: list[str] = []

    if SINGLE_ASSET_BACKTEST_PATH.exists():
        ridge_row = _single_asset_ridge_row(np, pd)
        ridge_row["layer_order"] = 2
        rows.append(ridge_row)
    else:
        missing_artifacts.append(_project_relative_path(SINGLE_ASSET_BACKTEST_PATH))
        rows.append(
            _missing_row(
                2,
                "Single-asset Ridge ML comparison",
                "2800.HK",
                SINGLE_ASSET_BACKTEST_PATH,
                "Optional Ridge ML comparison backtest curve missing; run the Ridge forecast and Ridge backtest first.",
            )
        )

    if CLASSICAL_FORECAST_PATH.exists():
        rows.append(_classical_row(np, pd))
    else:
        missing_artifacts.append(_project_relative_path(CLASSICAL_FORECAST_PATH))
        rows.append(
            _missing_row(
                1,
                "Single-asset classical AR/MA/ARMA/ARIMA baseline",
                "2800.HK",
                CLASSICAL_FORECAST_PATH,
                "Missing main course-native classical forecast artifact; run the classical forecast script first.",
            )
        )

    benchmark_df = None
    if BENCHMARK_COMPARISON_PATH.exists():
        benchmark_df = _read_csv(BENCHMARK_COMPARISON_PATH)
    else:
        missing_artifacts.append(_project_relative_path(BENCHMARK_COMPARISON_PATH))

    benchmark_specs = [
        (
            "Equal-weight buy-and-hold",
            3,
            "Equal-weight buy-and-hold multi-asset benchmark",
            "multi-asset",
            "none",
            "none",
            "static equal weight",
            "existing benchmark artifact",
            "Moves from single-asset trading to a simple diversified reference portfolio.",
        ),
        (
            "Equal-weight rebalanced",
            4,
            "Equal-weight rebalanced multi-asset benchmark",
            "multi-asset",
            "none",
            "none",
            "periodic equal-weight rebalance in generated curve",
            "existing benchmark artifact",
            "Adds mechanical portfolio maintenance without factor forecasting.",
        ),
        (
            "Earlier PCA + AR(1) portfolio",
            5,
            "Earlier PCA + AR(1) portfolio",
            "multi-asset",
            "PCA factors with AR(1) mean forecast",
            "simple historical risk controls",
            "factor allocation",
            "simple bps cost model in earlier artifact",
            "Shows the factor-model layer before the final ARIMA/GARCH and risk-adjusted allocation refinements.",
        ),
        (
            "Current ARIMA/GARCH risk-adjusted PCA portfolio",
            7,
            "Current portfolio with Futu cost model",
            "multi-asset",
            "PCA factors with ARIMA-family mean forecasts",
            "ARCH/GARCH volatility layer",
            "risk-adjusted factor allocation",
            "Futu fixed cost model in source curve",
            "Adds the practical transaction-cost model on top of the final modelling stack.",
        ),
    ]
    for strategy, layer_order, model_variant, asset_scope, forecasting, risk_model, allocation, friction, notes in benchmark_specs:
        if benchmark_df is None:
            rows.append(
                _missing_row(
                    layer_order,
                    model_variant,
                    asset_scope,
                    BENCHMARK_COMPARISON_PATH,
                    f"Missing benchmark comparison artifact for source strategy '{strategy}'.",
                )
            )
            continue
        row = _row_from_benchmark(
            benchmark_df=benchmark_df,
            strategy=strategy,
            layer_order=layer_order,
            model_variant=model_variant,
            asset_scope=asset_scope,
            forecasting_method=forecasting,
            risk_model=risk_model,
            allocation_rule=allocation,
            practical_friction=friction,
            notes=notes,
        )
        if row is None:
            skipped_items.append(f"benchmark row not found: {strategy}")
            rows.append(
                _missing_row(
                    layer_order,
                    model_variant,
                    asset_scope,
                    BENCHMARK_COMPARISON_PATH,
                    f"Benchmark comparison artifact exists but does not contain '{strategy}'.",
                )
            )
        else:
            rows.append(row)

    if CURRENT_PORTFOLIO_CURVE_PATH.exists():
        rows.append(_current_gross_portfolio_row(np, pd))
    else:
        missing_artifacts.append(_project_relative_path(CURRENT_PORTFOLIO_CURVE_PATH))
        rows.append(
            _missing_row(
                6,
                "Current PCA + ARIMA-family + ARCH/GARCH + risk-adjusted portfolio",
                "multi-asset",
                CURRENT_PORTFOLIO_CURVE_PATH,
                "Missing current portfolio curve; cannot compute gross pre-cost final-stack row.",
            )
        )

    if FRICTION_SENSITIVITY_PATH.exists():
        friction_df = _read_csv(FRICTION_SENSITIVITY_PATH)
        row = _friction_row(friction_df, pd)
        if row is None:
            skipped_items.append("friction sensitivity row not found: Current multi-asset strategy")
            rows.append(
                _missing_row(
                    8,
                    "Current portfolio under friction sensitivity",
                    "multi-asset",
                    FRICTION_SENSITIVITY_PATH,
                    "Friction sensitivity artifact exists but lacks the current multi-asset strategy row.",
                )
            )
        else:
            rows.append(row)
    else:
        missing_artifacts.append(_project_relative_path(FRICTION_SENSITIVITY_PATH))
        rows.append(
            _missing_row(
                8,
                "Current portfolio under friction sensitivity",
                "multi-asset",
                FRICTION_SENSITIVITY_PATH,
                "Optional friction sensitivity artifact missing; run run_friction_sensitivity.py --write-report first.",
            )
        )

    result_df = pd.DataFrame(rows, columns=ABLATION_COLUMNS)
    result_df = result_df.sort_values(["layer_order", "model_variant"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    return {
        "table": result_df,
        "output_csv": output_csv,
        "missing_artifacts": sorted(set(missing_artifacts)),
        "skipped_items": skipped_items,
    }


def _fmt_pct(value) -> str:
    if value is None or value != value:
        return ""
    return f"{float(value):.2%}"


def _fmt_num(value) -> str:
    if value is None or value != value:
        return ""
    return f"{float(value):.3f}"


def _markdown_table(df) -> list[str]:
    columns = [
        "layer_order",
        "model_variant",
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
        "transaction_cost_paid",
        "total_turnover",
    ]
    labels = [
        "layer",
        "variant",
        "total return",
        "annual return",
        "annual vol",
        "Sharpe",
        "max drawdown",
        "cost paid",
        "turnover",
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
                "transaction_cost_paid",
            }:
                values.append(_fmt_pct(value))
            elif column in {"sharpe", "total_turnover"}:
                values.append(_fmt_num(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _methodology_table(df) -> list[str]:
    columns = [
        "layer_order",
        "model_variant",
        "forecasting_method",
        "risk_model",
        "allocation_rule",
        "practical_friction",
    ]
    labels = ["layer", "variant", "forecasting", "risk model", "allocation", "friction"]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join(["---"] * len(labels)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return lines


def write_report(result: dict, report_path: Path = REPORT_PATH) -> Path:
    df = result["table"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ablation Study: Modelling Layer Contribution",
        "",
        "## Purpose",
        "",
        "This table summarizes existing generated artifacts to support the final report and demo. It does not rerun PCA, ARIMA, GARCH, forecasting, or backtesting jobs.",
        "",
        "The comparison should not be read as a monotonic performance ladder. Stronger methodology may improve realism, interpretability, risk control, and implementation detail even when raw return or Sharpe does not dominate every simpler benchmark.",
        "",
        "## Missing Inputs",
        "",
    ]
    if result["missing_artifacts"]:
        for item in result["missing_artifacts"]:
            lines.append(f"- `{item}`")
    else:
        lines.append("- `none`")
    if result["skipped_items"]:
        lines.extend(["", "## Skipped Items", ""])
        for item in result["skipped_items"]:
            lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Performance Summary",
            "",
            *_markdown_table(df),
            "",
            "## Methodological Contribution",
            "",
            *_methodology_table(df),
            "",
            "## Interpretation for Report",
            "",
            "- The first layer is the course-native AR/MA/ARMA/ARIMA single-asset classical baseline translated into a long/flat trading rule.",
            "- The Ridge row is retained as an optional Chapter 8 machine-learning comparison, not as the main baseline.",
            "- The equal-weight rows show what simple multi-asset diversification can do before factor forecasting or volatility modelling.",
            "- The earlier PCA + AR(1) row isolates the contribution of moving from individual assets to latent factors with a simple factor forecast.",
            "- The current final-stack rows add ARIMA-family factor forecasts, ARCH/GARCH-style volatility information, and risk-adjusted allocation.",
            "- The Futu-cost and friction-sensitivity rows make the practical implementation layer explicit instead of presenting gross model output only.",
            "- In this artifact set, added sophistication improves the modelling narrative and implementation realism, but it does not guarantee dominance over all simple benchmarks on raw return or Sharpe.",
            "",
            "## Limitations",
            "",
            "- Older PCA + AR(1) artifacts and current portfolio artifacts may use different cost assumptions and Sharpe-return conventions, so this table is primarily a model-layer narrative rather than a strict controlled experiment.",
            "- The table reads existing artifacts and does not rerun model layers under one unified configuration.",
            "",
            "## Source Artifacts",
            "",
        ]
    )
    for _, row in df.iterrows():
        lines.append(f"- Layer {row['layer_order']}: `{row['source_artifact']}`")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the main ablation-study summary from existing artifacts.")
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV_PATH)
    parser.add_argument("--report-path", type=Path, default=REPORT_PATH)
    parser.add_argument("--write-report", action="store_true", help="Write reports/ablation_study_main.md.")
    args = parser.parse_args()

    try:
        result = build_ablation_study(output_csv=args.output_csv)
        print("Ablation study")
        print("--------------")
        print(f"Saved CSV: {_project_relative_path(result['output_csv'])}")
        if result["missing_artifacts"]:
            print("Missing artifact(s):")
            for item in result["missing_artifacts"]:
                print(f"- {item}")
        else:
            print("Missing artifact(s): none")
        if result["skipped_items"]:
            print("Skipped item(s):")
            for item in result["skipped_items"]:
                print(f"- {item}")
        print("")
        print(
            result["table"][
                [
                    "layer_order",
                    "model_variant",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "source_artifact",
                ]
            ].to_string(index=False)
        )
        if args.write_report:
            report_path = write_report(result, report_path=args.report_path)
            print(f"\nSaved report: {_project_relative_path(report_path)}")
        return 0
    except Exception as exc:
        print(f"Ablation study failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
