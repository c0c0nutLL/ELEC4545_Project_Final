from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.market_data import primary_symbol, scope_symbols
from elec4545_project.phase4_analysis import (
    build_phase4_review,
    format_phase4_review,
    write_phase4_review_report,
)


def _default_review_symbols() -> list[str]:
    configured = [item["symbol"] for item in scope_symbols()]
    preferred = [primary_symbol(), "AAPL"]
    return [symbol for symbol in preferred if symbol in configured]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize completed Phase 4 sweep outputs across one or more symbols."
    )
    parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="Symbols to include in the Phase 4 review. Defaults to the primary baseline plus AAPL if available.",
    )
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional tag used to locate tagged sweep files.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the Phase 4 review markdown and CSV outputs.",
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

    symbols = args.symbols or _default_review_symbols()
    if not symbols:
        print("Phase 4 review failed: no symbols selected.", file=sys.stderr)
        return 1

    try:
        review = build_phase4_review(symbols=symbols, output_tag=args.output_tag)
        print(format_phase4_review(review))
        if args.write_report:
            report_path, csv_path = write_phase4_review_report(review)
            print(f"\nSaved Phase 4 review report to: {report_path}")
            print(f"Saved Phase 4 review CSV to: {csv_path}")
        return 0
    except Exception as exc:
        print(f"Phase 4 review failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
