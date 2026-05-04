from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.market_data import download_watchlist, scope_symbols


def main() -> int:
    parser = argparse.ArgumentParser(description="Download raw daily stock data for the configured watchlist.")
    parser.add_argument("--period", default="5y", help="yfinance period, e.g. 1y, 5y, max")
    parser.add_argument("--interval", default="1d", help="yfinance interval, usually 1d")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing CSV files")
    parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="Optional subset of symbols to download, e.g. 2800.HK 0700.HK AAPL",
    )
    args = parser.parse_args()

    chosen_symbols = args.symbols or [item["symbol"] for item in scope_symbols()]
    name_map = {item["symbol"]: item["name"] for item in scope_symbols()}

    try:
        print("Downloading symbols:")
        for symbol in chosen_symbols:
            print(f"- {symbol} ({name_map.get(symbol, 'Unknown')})")

        paths = download_watchlist(
            symbols=chosen_symbols,
            period=args.period,
            interval=args.interval,
            overwrite=args.overwrite,
        )
        print("\nSaved files:")
        for path in paths:
            print(f"- {path}")
        return 0
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
