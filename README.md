# ELEC4545 Group Project

## Project Status

This repository contains the current ELEC4545 project pipeline from data download through diagnostics, single-asset time-series modelling, transaction-cost-aware backtesting, multi-asset factor modelling, benchmark comparison, friction sensitivity, ablation study, and Streamlit demo support.

The main single-asset baseline is now course-native:

- **Main single-asset baseline:** classical `AR / MA / ARMA / ARIMA`-family forecasting on `2800.HK` next-day log returns.
- **Optional ML comparison:** Ridge regression on lag-feature inputs, retained as a Chapter 8 machine-learning comparison only.
- **Main empirical result:** multi-asset PCA factor model with rolling ARIMA-family factor forecasts, an `ARCH / GARCH` residual-risk layer, risk-adjusted long-only allocation, and the Futu fixed-fee transaction-cost model.

The project should not be read as claiming that every added layer mechanically improves raw return. The later layers improve the course narrative, risk modelling, implementation realism, and auditability, while benchmark and ablation outputs make performance tradeoffs explicit.

For full operating instructions, see `RUNBOOK.md`. For a map of folders, scripts, and generated artifacts, see `FILE_GUIDE.md`.

## Current Symbol Universe

- **Primary single-asset classical baseline:** `2800.HK` (Tracker Fund of Hong Kong)
- **Hong Kong watchlist:** `0700.HK` (Tencent), `3690.HK` (Meituan), `9988.HK` (Alibaba)
- **U.S. watchlist:** `TSLA` (Tesla), `NVDA` (NVIDIA), `AAPL` (Apple)
- **Forecast target:** next-day log return
- **Signal interpretation:** go `long` when predicted next-day return is positive, otherwise stay in `cash`
- **Forecast benchmarks:** naive zero-return, mean-return fallback, and selected classical ARIMA-family model comparison
- **Trading benchmarks:** buy-and-hold, equal-weight buy-and-hold, equal-weight rebalanced, earlier PCA + AR(1) portfolio, and friction-adjusted sensitivity rows where turnover data exists

This design keeps one interpretable course-native single-asset baseline while making the data, diagnostics, and modelling layers reusable across the multi-asset factor portfolio.

## Repository Layout

```text
.
├── app/                            # Read-only Streamlit dashboard
├── configs/                        # Scope contract and symbol universe
├── data/
│   ├── raw/                        # Raw daily OHLCV CSV files
│   └── processed/                  # Generated features, forecasts, curves, comparisons
├── reports/
│   └── figures/                    # Markdown reports and generated plots
├── src/
│   └── elec4545_project/           # Main project package
├── transaction_costs/              # Futu-style fee reference data
├── download_market_data.py         # Watchlist downloader
├── run_*.py                        # Reproducible pipeline entry points
├── RUNBOOK.md                      # Command runbook
├── FILE_GUIDE.md                   # Folder/script guide
└── requirements.txt                # Full dependency list
```

## Main Components

- `src/elec4545_project/diagnostics.py`: log returns, target returns, ADF/basic diagnostics, ACF/PACF, and squared-return ACF.
- `src/elec4545_project/classical_forecasting.py`: main course-native AR/MA/ARMA/ARIMA-family single-asset forecast baseline.
- `src/elec4545_project/forecasting.py`: optional Ridge lag-feature ML comparison.
- `src/elec4545_project/backtesting.py`: long/flat strategy conversion, cash handling, risk-free rate, Futu/simple transaction costs, and forecast-source selection.
- `src/elec4545_project/multi_asset_factor.py`: aligned multi-asset return panel, PCA factors, ARIMA-family factor forecasts, ARCH/GARCH risk layer, and risk-adjusted allocation.
- `run_benchmark_comparison.py`: same-sample benchmark comparison from existing generated curves.
- `run_friction_sensitivity.py`: assumption-based one-way spread/slippage sensitivity using existing curves.
- `run_ablation_study.py`: model-layer contribution summary for final report/demo support.
- `app/streamlit_app.py`: read-only dashboard including trading results, risk audit, artifact guide, and time-series diagnostics.

## Planned End-To-End Workflow

1. Download raw daily data.
2. Build returns and diagnostics.
3. Run ADF, ACF/PACF, and squared-return ACF diagnostics.
4. Run classical `AR / MA / ARMA / ARIMA`-family forecast.
5. Convert the classical forecast into a long/flat trading signal.
6. Run transaction-cost and risk-aware single-asset backtest.
7. Optionally run Ridge ML comparison.
8. Run multi-asset PCA factor model.
9. Run ARIMA-family factor forecasts and ARCH/GARCH risk layer.
10. Run benchmark comparison, friction sensitivity, ablation study, and Streamlit dashboard.

## Run Instructions

Use your local Python interpreter for the commands below. If `python` is not on your `PATH`, replace it with the full path to your interpreter.

Install dependencies:

```bash
pip install -r requirements.txt
```

Download raw market data:

```bash
python download_market_data.py
```

Run diagnostics and save ACF/PACF artifacts:

```bash
python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20
```

Run the main course-native single-asset forecast:

```bash
python run_classical_forecast.py --symbol 2800.HK --write-report
```

Backtest the main single-asset classical baseline:

```bash
python run_backtest.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_costfutufixed --write-report
```

Run the main multi-asset PCA + ARIMA-family + ARCH/GARCH + risk-adjusted portfolio:

```bash
python run_multi_asset_factor.py --cost-model futu-fixed --write-report
```

Build the main benchmark comparison:

```bash
python run_benchmark_comparison.py --write-report
```

Run post-backtest friction sensitivity:

```bash
python run_friction_sensitivity.py --write-report
```

Run the model-layer ablation summary:

```bash
python run_ablation_study.py --write-report
```

Launch the read-only dashboard:

```bash
python -m streamlit run app/streamlit_app.py
```

### Optional Ridge ML Comparison

Ridge is retained as an optional Chapter 8 machine-learning comparison, separate from the course-native classical baseline.

```bash
python run_forecast.py --symbol 2800.HK --write-reports
python run_backtest.py --symbol 2800.HK --forecast-source ridge --cost-model futu-fixed --output-tag costfutufixed --write-report
```

## Current Main Artifacts

The current multi-asset default artifact tag is:

```text
7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj
```

Important generated outputs include:

- `data/processed/2800_HK_classical_forecast_eval.csv`
- `data/processed/2800_HK_classical_costfutufixed_backtest_curve.csv`
- `data/processed/2800_HK_acf_pacf_diagnostics.csv`
- `data/processed/multi_asset_portfolio_curve_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv`
- `data/processed/benchmark_comparison_main.csv`
- `data/processed/friction_sensitivity_main.csv`
- `data/processed/ablation_study_main.csv`
- `reports/classical_forecast_metrics_2800_HK.md`
- `reports/backtest_results_2800_HK_classical_costfutufixed.md`
- `reports/benchmark_comparison_main.md`
- `reports/friction_sensitivity_main.md`
- `reports/ablation_study_main.md`

Exact numerical results should be read from the generated CSV/report artifacts in the current working tree, because they depend on the locally generated data window and chosen cost settings.

## Current Boundaries

- The dashboard is read-only and does not run models.
- Friction sensitivity is assumption-based in basis points; the project does not observe real bid/ask quotes from the daily OHLCV artifacts.
- The Futu fee model is an approximation based on local fee tables, not a full broker cash ledger or FX ledger.
- Cross-market daily alignment across Hong Kong and U.S. assets ignores close-time mismatch.
- The rolling ARIMA/GARCH search grid is intentionally small to keep the project computationally tractable.
- Ridge is still available for optional ML comparison. The course-native single-asset baseline is classical ARIMA-family modelling.

## Existing Materials Kept In Place

- `Ch2/`, `Ch4/`, and `Ch8/` remain as course references.
- `ELEC4545_Mean_variance_portfolio.ipynb` remains as a portfolio-related reference notebook.
- `time_series_test.py` is kept as an earlier standalone prototype and is not the official project pipeline.

## Final Narrative

The final report should present the project as a progression from course-native single-asset time-series diagnostics and ARIMA-family forecasting to a richer multi-asset factor model. The main empirical contribution is the PCA factor portfolio with ARIMA-family factor forecasts, ARCH/GARCH risk layer, risk-adjusted allocation, benchmark comparison, friction sensitivity, and ablation summary.
