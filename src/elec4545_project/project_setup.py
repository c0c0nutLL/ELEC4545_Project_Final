from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_scope.json"


def load_scope() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def workflow_steps() -> list[str]:
    return [
        "Download or export raw daily data for the configured watchlist into data/raw/.",
        "Load one selected symbol, sort by date, and choose Adj Close or Close.",
        "Run diagnostics for missing values, stationarity, and autocorrelation.",
        "Transform the target into next-day log return and build lag features.",
        "Fit classical baselines such as naive, AR, or ARIMA-style models.",
        "Convert forecasts into a long-or-cash trading signal.",
        "Evaluate forecast metrics and compare strategy performance with buy-and-hold.",
        "Stress-test the signal with transaction costs, decision thresholds, and risk-aware sizing.",
        "Summarize cross-symbol Phase 4 outcomes and decide whether to improve features, models, or portfolio logic.",
        "Build a multi-asset return panel, extract PCA factors, forecast them, and backtest a long-only factor portfolio.",
    ]


def required_phase_1_paths() -> list[Path]:
    return [
        PROJECT_ROOT / "app",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "configs" / "baseline_scope.json",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "demo",
        PROJECT_ROOT / "demo" / "assets",
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "reports",
        PROJECT_ROOT / "reports" / "figures",
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "src" / "elec4545_project",
        PROJECT_ROOT / "src" / "elec4545_project" / "__init__.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "project_setup.py",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "Project_Development_Plan.md",
        PROJECT_ROOT / "Chain_of_thought.md",
        PROJECT_ROOT / "download_market_data.py",
        PROJECT_ROOT / "run_diagnostics.py",
        PROJECT_ROOT / "run_forecast.py",
        PROJECT_ROOT / "run_backtest.py",
        PROJECT_ROOT / "run_phase4_experiments.py",
        PROJECT_ROOT / "run_phase4_review.py",
        PROJECT_ROOT / "run_multi_asset_factor.py",
        PROJECT_ROOT / "run_project.py",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "requirements-phase2.txt",
        PROJECT_ROOT / "src" / "elec4545_project" / "market_data.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "diagnostics.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "forecasting.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "backtesting.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "phase4_analysis.py",
        PROJECT_ROOT / "src" / "elec4545_project" / "multi_asset_factor.py",
    ]


def phase_2_pending_inputs() -> list[Path]:
    scope = load_scope()
    raw_dir = PROJECT_ROOT / scope["data_contract"]["raw_dir"]
    suffix = scope["data_contract"]["raw_file_suffix"]
    return [
        raw_dir / f"{item['symbol'].replace('.', '_')}{suffix}"
        for item in scope["asset_universe"]["symbols"]
    ]


def format_scope_summary() -> str:
    scope = load_scope()
    asset_universe = scope["asset_universe"]
    target = scope["forecast_target"]
    strategy = scope["strategy_interpretation"]
    symbols = ", ".join(item["symbol"] for item in asset_universe["symbols"])

    lines = [
        "Project Scope Summary",
        "---------------------",
        f"Primary symbol: {asset_universe['primary_symbol']}",
        f"Universe structure: {asset_universe['structure']}",
        f"Configured symbols: {symbols}",
        f"Target: {target['type']}",
        f"Horizon: {target['horizon_days']} trading day",
        f"Signal rule: {strategy['signal_rule']}",
        f"Forecast benchmark: {strategy['forecast_benchmark']}",
        f"Trading benchmark: {strategy['trading_benchmark']}",
    ]
    return "\n".join(lines)


def format_workflow_summary() -> str:
    lines = ["Planned Workflow", "----------------"]
    for idx, step in enumerate(workflow_steps(), start=1):
        lines.append(f"{idx}. {step}")
    return "\n".join(lines)


def validate_phase_1_layout() -> str:
    lines = ["Project Layout Check", "--------------------"]
    missing_required: list[str] = []
    for path in required_phase_1_paths():
        if path.exists():
            lines.append(f"[OK] {path.relative_to(PROJECT_ROOT)}")
        else:
            lines.append(f"[MISSING] {path.relative_to(PROJECT_ROOT)}")
            missing_required.append(str(path))

    lines.append("")
    lines.append("Phase 2 Pending Inputs")
    lines.append("----------------------")
    for path in phase_2_pending_inputs():
        if path.exists():
            lines.append(f"[READY] {path.relative_to(PROJECT_ROOT)}")
        else:
            lines.append(f"[PENDING] {path.relative_to(PROJECT_ROOT)}")

    lines.append("")
    if missing_required:
        lines.append("Result: Phase 1 scaffold is incomplete.")
    else:
        lines.append("Result: Phase 1 scaffold is complete.")

    return "\n".join(lines)
