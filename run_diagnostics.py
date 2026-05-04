from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.diagnostics import (
    compute_acf_pacf_diagnostics,
    format_diagnostics_report,
    run_symbol_diagnostics,
    save_acf_pacf_plots,
    save_symbol_features,
)
from elec4545_project.market_data import primary_symbol, scope_symbols


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 diagnostics on one configured symbol.")
    parser.add_argument("--symbol", default=primary_symbol(), help="Ticker symbol from the configured watchlist.")
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Save engineered features into data/processed/",
    )
    parser.add_argument(
        "--save-acf-pacf",
        action="store_true",
        help="Save ACF/PACF diagnostic CSV and plots for log returns and squared log returns.",
    )
    parser.add_argument(
        "--max-lags",
        type=int,
        default=20,
        help="Maximum lag used for ACF/PACF diagnostics.",
    )
    parser.add_argument(
        "--list-symbols",
        action="store_true",
        help="List the configured watchlist and exit.",
    )
    args = parser.parse_args()

    if args.list_symbols:
        print("Configured symbols:")
        for item in scope_symbols():
            print(f"- {item['symbol']} ({item['market']})")
        return 0

    try:
        summary = run_symbol_diagnostics(args.symbol)
        print(format_diagnostics_report(summary))

        if args.save_features:
            path = save_symbol_features(args.symbol)
            print(f"\nSaved features to: {path}")

        if args.save_acf_pacf:
            diagnostics = compute_acf_pacf_diagnostics(args.symbol, max_lags=args.max_lags)
            requested_lags = diagnostics.attrs.get("requested_max_lags", args.max_lags)
            effective_lags = diagnostics.attrs.get("effective_max_lags", args.max_lags)
            if diagnostics.attrs.get("max_lags_reduced"):
                print(
                    f"\nRequested max_lags={requested_lags} was reduced to {effective_lags} "
                    "to satisfy the PACF sample-size limit."
                )
            print(f"\nSaved ACF/PACF diagnostics CSV to: {diagnostics.attrs['output_path']}")
            plot_paths = save_acf_pacf_plots(args.symbol, max_lags=effective_lags)
            print("Saved ACF/PACF figures:")
            for path in plot_paths:
                print(f"- {path}")
        return 0
    except Exception as exc:
        print(f"Diagnostics failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
