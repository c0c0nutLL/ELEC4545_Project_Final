from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.forecasting import format_forecast_summary, run_forecast_pipeline
from elec4545_project.forecasting import write_symbol_reports
from elec4545_project.market_data import primary_symbol, scope_symbols


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 2 baseline forecast pipeline on one symbol.")
    parser.add_argument("--symbol", default=primary_symbol(), help="Ticker symbol from the configured watchlist.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Chronological train split ratio.")
    parser.add_argument(
        "--write-reports",
        action="store_true",
        help="Write markdown forecast and backtest reports into reports/.",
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
        summary = run_forecast_pipeline(symbol=args.symbol, train_ratio=args.train_ratio)
        print(format_forecast_summary(summary))
        if args.write_reports:
            forecast_report, backtest_report = write_symbol_reports(summary)
            print(f"\nSaved forecast report to: {forecast_report}")
            print(f"Saved backtest report to: {backtest_report}")
        return 0
    except Exception as exc:
        print(f"Forecast pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
