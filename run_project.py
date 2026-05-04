from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.project_setup import format_scope_summary, format_workflow_summary
from elec4545_project.project_setup import validate_phase_1_layout
from elec4545_project.market_data import scope_symbols


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Show the ELEC4545 project scope and validate the Phase 1 scaffold."
    )
    parser.add_argument("--show-scope", action="store_true", help="Print the Phase 1 scope summary.")
    parser.add_argument(
        "--show-workflow",
        action="store_true",
        help="Print the planned end-to-end workflow.",
    )
    parser.add_argument(
        "--validate-layout",
        action="store_true",
        help="Validate the required repository layout and pending raw-data files.",
    )
    parser.add_argument(
        "--list-symbols",
        action="store_true",
        help="List the configured watchlist symbols.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not any((args.show_scope, args.show_workflow, args.validate_layout, args.list_symbols)):
        args.show_scope = True
        args.show_workflow = True
        args.validate_layout = True

    if args.show_scope:
        print(format_scope_summary())
        print()

    if args.show_workflow:
        print(format_workflow_summary())
        print()

    if args.list_symbols:
        print("Configured symbols")
        print("------------------")
        for item in scope_symbols():
            print(f"{item['symbol']} | {item['market']} | {item['name']} | {item['role']}")
        print()

    if args.validate_layout:
        print(validate_phase_1_layout())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
