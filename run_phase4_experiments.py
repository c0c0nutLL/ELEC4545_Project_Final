from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.backtesting import (
    DEFAULT_ANNUAL_RISK_FREE_RATE,
    format_strategy_sweep_summary,
    format_validation_strategy_sweep_summary,
    run_strategy_sweep,
    run_validation_strategy_sweep,
    write_strategy_sweep_report,
    write_validation_strategy_sweep_report,
)
from elec4545_project.market_data import primary_symbol, scope_symbols


def _parse_float_list(values: list[str] | None, fallback: list[float]) -> list[float]:
    if not values:
        return fallback
    return [float(item) for item in values]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 threshold/cost experiments on one symbol using forecast evaluation outputs."
    )
    parser.add_argument("--symbol", default=primary_symbol(), help="Ticker symbol from the configured watchlist.")
    parser.add_argument(
        "--forecast-source",
        choices=["classical", "ridge"],
        default="classical",
        help=(
            "Forecast evaluation source. Defaults to the course-native classical AR/MA/ARMA/ARIMA-family "
            "forecast; ridge is retained as an optional Chapter 8 ML comparison."
        ),
    )
    parser.add_argument(
        "--threshold-bps",
        nargs="*",
        default=None,
        help="Signal thresholds in basis points. Example: --threshold-bps 0 5 10 20",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        nargs="*",
        default=None,
        help="Legacy one-way transaction costs in basis points, used only with --cost-model simple-bps.",
    )
    parser.add_argument(
        "--cost-model",
        choices=["simple-bps", "futu-fixed", "futu-tiered"],
        default="futu-fixed",
        help="Transaction cost model. Defaults to the Futu fixed-fee approximation.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=1_000_000.0,
        help="Local-currency portfolio value used to convert fixed fees into return drag.",
    )
    parser.add_argument(
        "--annual-risk-free-rate",
        type=float,
        default=DEFAULT_ANNUAL_RISK_FREE_RATE,
        help=(
            "Constant annualized risk-free rate used for cash return and excess-return Sharpe. "
            "Default 1.8% references the current Futu HKD money-market fund yield assumption."
        ),
    )
    parser.add_argument(
        "--vol-target",
        type=float,
        default=None,
        help="Optional annualized volatility target for position sizing, e.g. 0.10 for 10%%.",
    )
    parser.add_argument(
        "--vol-window",
        type=int,
        default=20,
        help="Rolling window used to estimate realized volatility for risk scaling.",
    )
    parser.add_argument(
        "--max-leverage",
        type=float,
        default=1.0,
        help="Maximum long exposure allowed when volatility targeting is enabled.",
    )
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional tag appended to the sweep output filenames.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the Phase 4 sweep markdown report into reports/.",
    )
    parser.add_argument(
        "--validation-aware",
        action="store_true",
        help="Select threshold/cost parameters on a validation split, then report once on held-out test data.",
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.5,
        help="Chronological fraction of the forecast evaluation sample used for validation selection.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["sharpe"],
        default="sharpe",
        help="Validation metric used for model selection. Ties use validation return and drawdown.",
    )
    parser.add_argument(
        "--list-symbols",
        action="store_true",
        help="List the configured symbols and exit.",
    )
    args = parser.parse_args()

    if args.list_symbols:
        print("Configured symbols:")
        for item in scope_symbols():
            print(f"- {item['symbol']} ({item['market']})")
        return 0

    try:
        thresholds = _parse_float_list(args.threshold_bps, fallback=[0.0, 5.0, 10.0, 20.0])
        costs = _parse_float_list(args.transaction_cost_bps, fallback=[0.0, 5.0, 10.0])
        if args.validation_aware:
            sweep = run_validation_strategy_sweep(
                symbol=args.symbol,
                forecast_source=args.forecast_source,
                threshold_bps_values=thresholds,
                transaction_cost_bps_values=costs,
                cost_model=args.cost_model,
                initial_capital=args.initial_capital,
                annual_risk_free_rate=args.annual_risk_free_rate,
                volatility_target=args.vol_target,
                volatility_window=args.vol_window,
                max_leverage=args.max_leverage,
                validation_ratio=args.validation_ratio,
                selection_metric=args.selection_metric,
                output_tag=args.output_tag,
            )
            print(format_validation_strategy_sweep_summary(sweep))
            if args.write_report:
                report_path = write_validation_strategy_sweep_report(sweep)
                print(f"\nSaved validation-aware Phase 4 sweep report to: {report_path}")
        else:
            sweep = run_strategy_sweep(
                symbol=args.symbol,
                forecast_source=args.forecast_source,
                threshold_bps_values=thresholds,
                transaction_cost_bps_values=costs,
                cost_model=args.cost_model,
                initial_capital=args.initial_capital,
                annual_risk_free_rate=args.annual_risk_free_rate,
                volatility_target=args.vol_target,
                volatility_window=args.vol_window,
                max_leverage=args.max_leverage,
                output_tag=args.output_tag,
            )
            print(format_strategy_sweep_summary(sweep))
            if args.write_report:
                report_path = write_strategy_sweep_report(sweep)
                print(f"\nSaved Phase 4 sweep report to: {report_path}")
        return 0
    except Exception as exc:
        print(f"Phase 4 experiments failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
