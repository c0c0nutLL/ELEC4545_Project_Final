# ELEC4545 Project Runbook

This runbook uses project-relative commands from the repository root. The dashboard and report scripts read generated artifacts; they do not download data or rerun models unless the command explicitly says so.

## Environment Setup

Use Python 3.11+ or 3.12. On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If `python` is not on `PATH`, use the full path to the intended Python executable.

## Install Dependencies

```powershell
pip install -r requirements.txt
```

`requirements-phase2.txt` lists the core modelling stack used by the time-series and backtest scripts. `requirements.txt` also includes dashboard support.

## Download Data

Download the configured watchlist:

```powershell
python download_market_data.py
```

The raw CSVs are written to `data/raw/`. Existing files are reused unless the download script is run with its overwrite option.

## Run Diagnostics

Generate 2800.HK engineered features, ACF/PACF diagnostics, and plots:

```powershell
python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20
```

Outputs include:
- `data/processed/2800_HK_features.csv`
- `data/processed/2800_HK_acf_pacf_diagnostics.csv`
- `reports/figures/2800_HK_return_acf.png`
- `reports/figures/2800_HK_return_pacf.png`
- `reports/figures/2800_HK_squared_return_acf.png`

## Run Classical Single-Asset Forecast

```powershell
python run_classical_forecast.py --symbol 2800.HK --write-report
```

This is the main course-native single-asset classical baseline. Outputs include:
- `data/processed/2800_HK_classical_forecast_eval.csv`
- `reports/classical_forecast_metrics_2800_HK.md`

## Run Classical Single-Asset Backtest

```powershell
python run_backtest.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_costfutufixed --write-report
```

Outputs include:
- `data/processed/2800_HK_classical_costfutufixed_backtest_curve.csv`
- `reports/backtest_results_2800_HK_classical_costfutufixed.md`

## Optional Ridge ML Comparison

The Ridge workflow is retained as a Chapter 8 machine-learning comparison, not as the main course-native baseline.

```powershell
python run_forecast.py --symbol 2800.HK --write-reports
python run_backtest.py --symbol 2800.HK --forecast-source ridge --cost-model futu-fixed --output-tag costfutufixed --write-report
```

The optional Ridge curve is:
- `data/processed/2800_HK_costfutufixed_backtest_curve.csv`

## Run Phase 4 Sweep

Run the validation-aware Phase 4 sweep:

```powershell
python run_phase4_experiments.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_futu_fixed --validation-aware --write-report
```

Outputs include validation sweep and selected held-out curve CSVs under `data/processed/`.

## Run Multi-Asset Factor Model

Run the current PCA + ARIMA-family + ARCH/GARCH + risk-adjusted portfolio:

```powershell
python run_multi_asset_factor.py --cost-model futu-fixed --write-report
```

Outputs include:
- `data/processed/multi_asset_portfolio_curve_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv`
- `data/processed/multi_asset_portfolio_weights_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv`
- `data/processed/multi_asset_factor_model_selection_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.csv`
- `reports/multi_asset_factor_portfolio_7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj.md`

## Run Benchmark Comparison

```powershell
python run_benchmark_comparison.py --write-report
```

Outputs:
- `data/processed/benchmark_comparison_main.csv`
- `reports/benchmark_comparison_main.md`

## Run Friction Sensitivity

```powershell
python run_friction_sensitivity.py --write-report
```

This is a post-backtest daily-data sensitivity analysis. It does not use observed bid/ask quotes. Outputs:
- `data/processed/friction_sensitivity_main.csv`
- `reports/friction_sensitivity_main.md`

## Run Ablation Study

```powershell
python run_ablation_study.py --write-report
```

Outputs:
- `data/processed/ablation_study_main.csv`
- `reports/ablation_study_main.md`

## Launch Streamlit

```powershell
python -m streamlit run app/streamlit_app.py
```

The dashboard is read-only. It displays generated artifacts and does not run model scripts from the UI.

## Validation

```powershell
python -m py_compile run_diagnostics.py run_classical_forecast.py run_backtest.py run_phase4_experiments.py run_multi_asset_factor.py run_benchmark_comparison.py run_friction_sensitivity.py run_ablation_study.py app/streamlit_app.py
python run_smoke_checks.py
```

## Troubleshooting

- Missing raw data: run `python download_market_data.py`, then rerun diagnostics and downstream scripts.
- Missing feature or ACF/PACF artifacts: run `python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20`.
- Missing classical forecast artifacts: run `python run_classical_forecast.py --symbol 2800.HK --write-report`.
- Missing single-asset classical backtest curve: run `python run_backtest.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_costfutufixed --write-report`.
- Missing optional Ridge ML comparison curve: run the Ridge forecast first, then `python run_backtest.py --symbol 2800.HK --forecast-source ridge --cost-model futu-fixed --output-tag costfutufixed --write-report`.
- Missing multi-asset artifacts: run `python run_multi_asset_factor.py --cost-model futu-fixed --write-report`.
- Missing benchmark comparison: run `python run_benchmark_comparison.py --write-report`.
- Missing friction or ablation summaries: run `python run_friction_sensitivity.py --write-report` and `python run_ablation_study.py --write-report`.
- Missing dependency: run `pip install -r requirements.txt` in the active environment.
- `No module named streamlit`: install dependencies with `pip install -r requirements.txt` or run the dashboard with the Python environment where Streamlit is installed.
