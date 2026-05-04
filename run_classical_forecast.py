from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.classical_forecasting import (
    format_classical_forecast_summary,
    run_classical_forecast_pipeline,
    write_classical_forecast_report,
)
from elec4545_project.market_data import primary_symbol, scope_symbols


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the classical AR/MA/ARMA/ARIMA-family forecast benchmark on one symbol."
    )
    parser.add_argument("--symbol", default=primary_symbol(), help="Ticker symbol from the configured watchlist.")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Chronological train split ratio.")
    parser.add_argument(
        "--criterion",
        choices=["aic", "bic", "aicc"],
        default="bic",
        help="Information criterion used for ARIMA-family model selection.",
    )
    parser.add_argument(
        "--max-ar-order",
        type=int,
        default=2,
        help="Maximum AR order considered in the candidate grid.",
    )
    parser.add_argument(
        "--max-ma-order",
        type=int,
        default=2,
        help="Maximum MA order considered in the candidate grid.",
    )
    parser.add_argument(
        "--allow-differencing",
        dest="allow_differencing",
        action="store_true",
        help="Allow ARIMA candidates with d=1 when the ADF test suggests non-stationarity.",
    )
    parser.add_argument(
        "--no-allow-differencing",
        dest="allow_differencing",
        action="store_false",
        help="Restrict the candidate grid to AR/MA/ARMA models with d=0.",
    )
    parser.set_defaults(allow_differencing=True)
    parser.add_argument(
        "--rolling-refit",
        action="store_true",
        help="Refit an expanding-window ARIMA-family model before each test prediction.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the classical forecast markdown report into reports/.",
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
        summary = run_classical_forecast_pipeline(
            symbol=args.symbol,
            train_ratio=args.train_ratio,
            max_ar_order=args.max_ar_order,
            max_ma_order=args.max_ma_order,
            criterion=args.criterion,
            allow_differencing=args.allow_differencing,
            rolling_refit=args.rolling_refit,
        )
        print(format_classical_forecast_summary(summary))
        if args.write_report:
            report_path = write_classical_forecast_report(summary)
            print(f"\nSaved classical forecast report to: {report_path}")
        return 0
    except Exception as exc:
        print(f"Classical forecast pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
