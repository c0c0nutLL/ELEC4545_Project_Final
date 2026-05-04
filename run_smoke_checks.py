from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _ok(message: str) -> None:
    print(f"[OK] {message}")


def _failures_header() -> None:
    print("")
    print("Smoke check failures")
    print("--------------------")


def _check(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        _ok(message)
    else:
        failures.append(message)
        print(f"[FAIL] {message}")


def _import_module(module_name: str, failures: list[str]):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        failures.append(f"Import failed for {module_name}: {exc}")
        print(f"[FAIL] import {module_name}: {exc}")
        return None
    _ok(f"import {module_name}")
    return module


def _check_runtime_dependencies(failures: list[str]) -> dict[str, object]:
    modules = {
        "numpy": "numpy",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "yfinance": "yfinance",
        "statsmodels": "statsmodels",
        "sklearn": "sklearn",
        "arch": "arch",
    }
    return {key: _import_module(module_name, failures) for key, module_name in modules.items()}


def _check_project_imports(failures: list[str]) -> None:
    modules = [
        "elec4545_project.project_setup",
        "elec4545_project.market_data",
        "elec4545_project.diagnostics",
        "elec4545_project.forecasting",
        "elec4545_project.classical_forecasting",
        "elec4545_project.backtesting",
        "elec4545_project.phase4_analysis",
        "elec4545_project.multi_asset_factor",
        "download_market_data",
        "run_project",
        "run_diagnostics",
        "run_forecast",
        "run_classical_forecast",
        "run_backtest",
        "run_phase4_experiments",
        "run_phase4_review",
        "run_multi_asset_factor",
        "run_friction_sensitivity",
        "run_ablation_study",
    ]
    for module_name in modules:
        _import_module(module_name, failures)


def _check_scope_and_raw_data(failures: list[str]) -> None:
    from elec4545_project.market_data import load_market_csv, raw_data_path, resolve_price_column, scope_symbols
    from elec4545_project.project_setup import load_scope

    scope = load_scope()
    symbols = scope_symbols()
    configured = [item["symbol"] for item in symbols]
    primary = scope["asset_universe"]["primary_symbol"]

    _check(bool(configured), "configured symbol list is not empty", failures)
    _check(primary in configured, f"primary symbol {primary} is in configured universe", failures)

    required_columns = set(scope["data_contract"]["required_columns"])
    minimum_columns = {"Date", "Close"}

    for symbol in configured:
        path = raw_data_path(symbol)
        _check(path.exists(), f"raw CSV exists for {symbol}: {path.relative_to(PROJECT_ROOT)}", failures)
        if not path.exists():
            continue

        try:
            df = load_market_csv(symbol)
            price_column = resolve_price_column(df)
        except Exception as exc:
            failures.append(f"raw CSV load failed for {symbol}: {exc}")
            print(f"[FAIL] raw CSV load failed for {symbol}: {exc}")
            continue

        _check(not df.empty, f"raw CSV for {symbol} has rows", failures)
        _check("Date" in df.columns and df["Date"].notna().any(), f"raw CSV for {symbol} has usable Date values", failures)
        _check(price_column in df.columns, f"raw CSV for {symbol} has price column {price_column}", failures)
        _check(df[price_column].notna().any(), f"raw CSV for {symbol} has non-null {price_column} prices", failures)

        missing_required = sorted(required_columns.difference(df.columns))
        missing_minimum = sorted(minimum_columns.difference(df.columns))
        _check(not missing_minimum, f"raw CSV for {symbol} has minimum OHLC columns", failures)
        if missing_required:
            print(f"[WARN] raw CSV for {symbol} is missing configured columns: {missing_required}")


def _check_feature_engineering(failures: list[str]) -> None:
    from elec4545_project.diagnostics import build_return_features, feature_columns
    from elec4545_project.market_data import primary_symbol

    symbol = primary_symbol()
    try:
        features = build_return_features(symbol)
    except Exception as exc:
        failures.append(f"feature engineering failed for {symbol}: {exc}")
        print(f"[FAIL] feature engineering failed for {symbol}: {exc}")
        return

    required_columns = ["Date", "price", "log_return", "target_log_return"] + feature_columns()
    missing = [column for column in required_columns if column not in features.columns]
    clean = features.dropna(subset=required_columns)
    _check(not missing, f"feature engineering for {symbol} produced required columns", failures)
    _check(len(clean) >= 50, f"feature engineering for {symbol} has at least 50 complete rows", failures)


def _check_existing_forecast_eval(failures: list[str]) -> None:
    import pandas as pd

    from elec4545_project.market_data import primary_symbol

    symbol = primary_symbol()
    path = PROJECT_ROOT / "data" / "processed" / f"{symbol.replace('.', '_')}_forecast_eval.csv"
    if not path.exists():
        print(f"[WARN] forecast evaluation CSV is absent for {symbol}; skipping optional artifact check")
        return

    required_columns = [
        "Date",
        "price",
        "target_log_return",
        "predicted_log_return",
        "naive_predicted_log_return",
        "strategy_signal",
        "actual_simple_return",
        "strategy_simple_return",
        "buy_hold_simple_return",
    ]
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        failures.append(f"forecast evaluation CSV could not be read for {symbol}: {exc}")
        print(f"[FAIL] forecast evaluation CSV could not be read for {symbol}: {exc}")
        return

    missing = [column for column in required_columns if column not in df.columns]
    _check(not missing, f"forecast evaluation CSV for {symbol} has required columns", failures)
    _check(not df.empty, f"forecast evaluation CSV for {symbol} has rows", failures)


def _check_list_symbols_cli(script_name: str, expected_text: str, failures: list[str]) -> None:
    command = [sys.executable, script_name, "--list-symbols"]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        failures.append(f"{script_name} --list-symbols failed to start: {exc}")
        print(f"[FAIL] {script_name} --list-symbols failed to start: {exc}")
        return

    if result.returncode == 0 and expected_text in result.stdout:
        _ok(f"{script_name} --list-symbols")
        return

    details = (result.stderr or result.stdout).strip()
    failures.append(f"{script_name} --list-symbols failed with exit {result.returncode}: {details}")
    print(f"[FAIL] {script_name} --list-symbols failed with exit {result.returncode}: {details}")


def _check_help_cli(script_name: str, expected_text: str, failures: list[str]) -> None:
    command = [sys.executable, script_name, "--help"]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        failures.append(f"{script_name} --help failed to start: {exc}")
        print(f"[FAIL] {script_name} --help failed to start: {exc}")
        return

    output = f"{result.stdout}\n{result.stderr}"
    if result.returncode == 0 and expected_text in output:
        _ok(f"{script_name} --help")
        return

    details = (result.stderr or result.stdout).strip()
    failures.append(f"{script_name} --help failed with exit {result.returncode}: {details}")
    print(f"[FAIL] {script_name} --help failed with exit {result.returncode}: {details}")


def _check_py_compile(failures: list[str]) -> None:
    scripts = [
        "run_friction_sensitivity.py",
        "run_ablation_study.py",
        "app/streamlit_app.py",
    ]
    command = [sys.executable, "-m", "py_compile", *scripts]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        failures.append(f"py_compile failed to start: {exc}")
        print(f"[FAIL] py_compile failed to start: {exc}")
        return

    if result.returncode == 0:
        _ok("py_compile friction sensitivity, ablation study, and Streamlit app")
        return

    details = (result.stderr or result.stdout).strip()
    failures.append(f"py_compile failed with exit {result.returncode}: {details}")
    print(f"[FAIL] py_compile failed with exit {result.returncode}: {details}")


def _check_lightweight_clis(failures: list[str]) -> None:
    checks = [
        ("run_diagnostics.py", "Configured symbols:"),
        ("run_classical_forecast.py", "Configured symbols:"),
        ("run_backtest.py", "Configured symbols:"),
        ("run_multi_asset_factor.py", "Default portfolio symbols:"),
    ]
    for script_name, expected_text in checks:
        _check_list_symbols_cli(script_name=script_name, expected_text=expected_text, failures=failures)

    help_checks = [
        ("run_friction_sensitivity.py", "spread/slippage sensitivity"),
        ("run_ablation_study.py", "ablation-study summary"),
    ]
    for script_name, expected_text in help_checks:
        _check_help_cli(script_name=script_name, expected_text=expected_text, failures=failures)


def main() -> int:
    failures: list[str] = []

    _check_runtime_dependencies(failures)
    _check_project_imports(failures)

    contract_checks = [
        ("scope and raw data", _check_scope_and_raw_data),
        ("feature engineering", _check_feature_engineering),
        ("existing forecast evaluation artifact", _check_existing_forecast_eval),
        ("py_compile validation", _check_py_compile),
        ("lightweight list-symbols CLIs", _check_lightweight_clis),
    ]
    for check_name, check_func in contract_checks:
        try:
            check_func(failures)
        except Exception as exc:
            failures.append(f"{check_name} check crashed: {exc}")
            print(f"[FAIL] {check_name} check crashed: {exc}")

    if failures:
        _failures_header()
        for item in failures:
            print(f"- {item}")
        return 1

    print("")
    print("Smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
