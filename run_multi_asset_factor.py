from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from elec4545_project.backtesting import DEFAULT_ANNUAL_RISK_FREE_RATE
from elec4545_project.market_data import primary_symbol, scope_symbols
from elec4545_project.multi_asset_factor import (
    default_portfolio_symbols,
    format_multi_asset_factor_summary,
    run_multi_asset_factor_backtest,
    write_multi_asset_factor_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the multi-asset PCA factor model with rolling ARIMA-family factor forecasts and long-only portfolio backtest."
    )
    parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="Symbols to include in the aligned return panel. Defaults to the configured watchlist.",
    )
    parser.add_argument(
        "--n-factors",
        type=int,
        default=3,
        help="Maximum number of PCA factors used in the model.",
    )
    parser.add_argument(
        "--train-window",
        type=int,
        default=252,
        help="Rolling training window length in trading days.",
    )
    parser.add_argument(
        "--transaction-cost-bps",
        type=float,
        default=5.0,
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
        "--slippage-bps",
        type=float,
        default=0.0,
        help="Optional simple slippage proxy in basis points, applied on turnover.",
    )
    parser.add_argument(
        "--primary-baseline",
        default=primary_symbol(),
        help="Single-asset baseline symbol used in the comparison section.",
    )
    parser.add_argument(
        "--factor-mean-model",
        choices=["ar1", "auto-arima-family"],
        default="auto-arima-family",
        help="Mean model used for each rolling PCA factor forecast.",
    )
    parser.add_argument(
        "--factor-vol-model",
        choices=["none", "arch", "garch", "auto-arch-family"],
        default="auto-arch-family",
        help="Residual volatility model used for each rolling PCA factor.",
    )
    parser.add_argument(
        "--allocation-mode",
        choices=["positive", "risk-adjusted"],
        default="risk-adjusted",
        help="Portfolio weighting rule: positive-only scores or volatility-adjusted positive scores.",
    )
    parser.add_argument(
        "--selection-criterion",
        choices=["aic", "bic", "aicc"],
        default="bic",
        help="Information criterion used for rolling mean and volatility model selection.",
    )
    parser.add_argument(
        "--allow-differencing",
        dest="allow_differencing",
        action="store_true",
        help="Allow ARIMA candidates with one order of differencing when ADF suggests non-stationarity.",
    )
    parser.add_argument(
        "--no-allow-differencing",
        dest="allow_differencing",
        action="store_false",
        help="Restrict factor mean model selection to stationary AR/ARMA-style candidates.",
    )
    parser.set_defaults(allow_differencing=True)
    parser.add_argument(
        "--max-ar-order",
        type=int,
        default=1,
        help="Maximum AR order considered in rolling factor mean-model selection.",
    )
    parser.add_argument(
        "--max-ma-order",
        type=int,
        default=1,
        help="Maximum MA order considered in rolling factor mean-model selection.",
    )
    parser.add_argument(
        "--output-tag",
        default=None,
        help="Optional tag appended to the generated portfolio output filenames.",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the portfolio markdown report into reports/.",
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
        print("")
        print(f"Default portfolio symbols: {', '.join(default_portfolio_symbols())}")
        return 0

    try:
        summary = run_multi_asset_factor_backtest(
            symbols=args.symbols,
            n_factors=args.n_factors,
            train_window=args.train_window,
            transaction_cost_bps=args.transaction_cost_bps,
            cost_model=args.cost_model,
            initial_capital=args.initial_capital,
            annual_risk_free_rate=args.annual_risk_free_rate,
            slippage_bps=args.slippage_bps,
            primary_baseline=args.primary_baseline,
            output_tag=args.output_tag,
            factor_mean_model=args.factor_mean_model,
            factor_vol_model=args.factor_vol_model,
            allocation_mode=args.allocation_mode,
            selection_criterion=args.selection_criterion,
            allow_differencing=args.allow_differencing,
            max_ar_order=args.max_ar_order,
            max_ma_order=args.max_ma_order,
        )
        print(format_multi_asset_factor_summary(summary))
        if args.write_report:
            report_path = write_multi_asset_factor_report(summary)
            print(f"\nSaved multi-asset factor report to: {report_path}")
        return 0
    except Exception as exc:
        print(f"Multi-asset factor pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
