# ELEC4545 Project File Guide

This guide summarizes the major folders and scripts in the repository.

## Root Configuration and Documentation

- `README.md`: high-level project overview and usage notes.
- `RUNBOOK.md`: operational commands for setup, data, diagnostics, modelling, reports, and dashboard launch.
- `FILE_GUIDE.md`: this file.
- `requirements.txt`: full dependency list, including dashboard dependencies.
- `requirements-phase2.txt`: core modelling dependency list.
- `.gitignore`: excludes generated caches, local environments, and other non-source files.

## configs/

- `configs/baseline_scope.json`: central project configuration for symbol universe, raw data contract, target price-column priority, and primary symbol.

## data/raw/

Raw downloaded OHLCV CSVs, one file per symbol, for example `2800_HK_daily.csv`. These are source market-data artifacts and should be regenerated with `download_market_data.py` rather than edited manually.

## data/processed/

Generated feature, forecast, backtest, portfolio, risk, diagnostics, comparison, friction, and ablation CSVs. Important examples:

- `*_features.csv`: engineered return features from diagnostics.
- `*_forecast_eval.csv`: optional single-asset Ridge ML forecast evaluation.
- `*_classical_forecast_eval.csv`: main course-native AR/MA/ARMA/ARIMA-family forecast evaluation.
- `*_backtest_curve.csv`: single-asset backtest curves.
- `*_phase4_sweep.csv`: Phase 4 threshold/cost/risk sweep outputs.
- `multi_asset_*_{tag}.csv`: aligned panels, factor histories, model selections, risk estimates, weights, and portfolio curves.
- `benchmark_comparison_main.csv`: same-sample benchmark comparison table.
- `friction_sensitivity_main.csv`: post-backtest spread/slippage sensitivity table.
- `ablation_study_main.csv`: model-layer ablation summary.

## reports/

Generated Markdown reports and figures for final-report and demo support.

- `reports/figures/`: generated plots such as ACF/PACF diagnostics.
- `benchmark_comparison_main.md`: benchmark comparison report.
- `friction_sensitivity_main.md`: assumption-based friction sensitivity report.
- `ablation_study_main.md`: model-layer ablation report.
- `classical_forecast_metrics_*.md`: classical forecast selection and metric reports.
- `multi_asset_factor_portfolio_*.md`: multi-asset factor portfolio reports.
- `backtest_results_*.md`, `phase4_*.md`: single-asset backtest and sweep reports.

## transaction_costs/

Local transaction-cost reference data and JSON fee schedules used by the Futu-style cost model. The modelling code reads these assumptions through `src/elec4545_project/transaction_costs.py`.

## src/elec4545_project/

Package code used by the root scripts.

- `project_setup.py`: loads project configuration from `configs/baseline_scope.json`.
- `market_data.py`: resolves configured symbols, raw/processed paths, downloads market history, loads CSVs, and selects the price column.
- `diagnostics.py`: builds log-return features, ADF/basic diagnostics, ACF/PACF diagnostics, squared-return ACF, and diagnostic plots.
- `forecasting.py`: optional single-asset Ridge ML comparison pipeline and basic forecast/backtest preview report writing.
- `classical_forecasting.py`: main course-native single-asset AR/MA/ARMA/ARIMA-family baseline model selection, forecast evaluation, and report writing.
- `backtesting.py`: single-asset backtest engine, risk-free handling, transaction-cost integration, Phase 4 sweeps, validation-aware sweeps, and related reports.
- `multi_asset_factor.py`: multi-asset aligned return panel, rolling PCA factor model, ARIMA-family factor mean forecasts, ARCH/GARCH-style risk layer, risk-adjusted allocation, transaction-cost handling, and multi-asset reports.
- `phase4_analysis.py`: cross-symbol Phase 4 review table/report generation.
- `transaction_costs.py`: transaction-cost model normalization and fee estimation logic.
- `__init__.py`: package marker.

## run_*.py Scripts

- `download_market_data.py`: downloads configured raw OHLCV market data.
- `run_project.py`: basic project setup/data workflow entry point.
- `run_diagnostics.py`: runs diagnostics, saves features, ACF/PACF CSV, and ACF/PACF figures.
- `run_forecast.py`: runs the optional single-asset Ridge ML comparison forecast pipeline.
- `run_classical_forecast.py`: runs the main course-native classical ARIMA-family forecast benchmark.
- `run_backtest.py`: runs a single-asset backtest with selected forecast source, transaction-cost, and risk settings.
- `run_phase4_experiments.py`: runs Phase 4 sweeps and validation-aware selected-test outputs.
- `run_phase4_review.py`: summarizes Phase 4 sweep outputs across symbols.
- `run_multi_asset_factor.py`: runs the multi-asset PCA factor portfolio model and writes related artifacts.
- `run_benchmark_comparison.py`: builds the main benchmark comparison from existing generated curves.
- `run_friction_sensitivity.py`: applies post-hoc one-way spread/slippage sensitivity to existing curves.
- `run_ablation_study.py`: builds the model-layer ablation summary from existing artifacts.
- `run_smoke_checks.py`: lightweight import, data-contract, CLI, and compile checks.

## app/streamlit_app.py

Read-only Streamlit dashboard for demo support. It displays local generated artifacts and does not run modelling scripts. Current pages include:

- Overview
- Data Universe
- Single-Asset Classical Baseline
- Time-Series Diagnostics
- Validation-Aware Phase 4
- Multi-Asset Portfolio
- Benchmark Comparison
- Risk Audit
- Artifact Guide

Launch with:

```powershell
python -m streamlit run app/streamlit_app.py
```
