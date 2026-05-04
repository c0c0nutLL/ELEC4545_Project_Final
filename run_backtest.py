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
    format_backtest_summary,
    run_backtest,
    write_backtest_report,
)
from elec4545_project.market_data import primary_symbol, scope_symbols


def _project_relative_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 3 trading backtest on one symbol.")
    parser.add_argument("--symbol", default=primary_symbol(), help="Ticker symbol from the configured watchlist.")
    parser.add_argument(
        "--forecast-source",
        choices=["classical", "ridge"],
        default="classical",
        help="Forecast evaluation artifact used by the backtest. Defaults to the course-native classical ARIMA-family source.",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=0.0,
        help="Legacy one-way transaction cost in basis points, used only with --cost-model simple-bps.",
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
        "--signal-threshold-bps",
        type=float,
        default=0.0,
        help="Only go long when predicted log return exceeds this threshold in basis points.",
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
        help="Optional tag appended to output filenames to avoid overwriting earlier runs.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the backtest markdown report into reports/.",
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
        summary = run_backtest(
            symbol=args.symbol,
            forecast_source=args.forecast_source,
            transaction_cost_bps=args.transaction_cost_bps,
            cost_model=args.cost_model,
            initial_capital=args.initial_capital,
            annual_risk_free_rate=args.annual_risk_free_rate,
            signal_threshold_bps=args.signal_threshold_bps,
            volatility_target=args.vol_target,
            volatility_window=args.vol_window,
            max_leverage=args.max_leverage,
            output_tag=args.output_tag,
        )
        print(format_backtest_summary(summary))
        if args.write_report:
            report_path = write_backtest_report(summary)
            print(f"\nSaved backtest report to: {_project_relative_path(report_path)}")
        return 0
    except Exception as exc:
        print(f"Backtest failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
