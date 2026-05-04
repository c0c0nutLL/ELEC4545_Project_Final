from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CURRENT_TAG = "7assets_pca3_win252_costfutufixed_slip0_meanarimafamp1q1_volarchfam_allocriskadj"


PATHS = {
    "scope": PROJECT_ROOT / "configs" / "baseline_scope.json",
    "benchmark": PROJECT_ROOT / "data" / "processed" / "benchmark_comparison_main.csv",
    "single_classical_backtest": PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_costfutufixed_backtest_curve.csv",
    "single_ridge_backtest": PROJECT_ROOT / "data" / "processed" / "2800_HK_costfutufixed_backtest_curve.csv",
    "features": PROJECT_ROOT / "data" / "processed" / "2800_HK_features.csv",
    "acf_pacf": PROJECT_ROOT / "data" / "processed" / "2800_HK_acf_pacf_diagnostics.csv",
    "phase4_validation": PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_futu_fixed_valtest_phase4_sweep.csv",
    "phase4_selected_curve": PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_futu_fixed_valtest_selected_test_curve.csv",
    "multi_curve": PROJECT_ROOT / "data" / "processed" / f"multi_asset_portfolio_curve_{CURRENT_TAG}.csv",
    "multi_weights": PROJECT_ROOT / "data" / "processed" / f"multi_asset_portfolio_weights_{CURRENT_TAG}.csv",
    "factor_selection": PROJECT_ROOT / "data" / "processed" / f"multi_asset_factor_model_selection_{CURRENT_TAG}.csv",
    "benchmark_report": PROJECT_ROOT / "reports" / "benchmark_comparison_main.md",
    "classical_report": PROJECT_ROOT / "reports" / "classical_forecast_metrics_2800_HK.md",
    "classical_eval": PROJECT_ROOT / "data" / "processed" / "2800_HK_classical_forecast_eval.csv",
    "return_acf_plot": PROJECT_ROOT / "reports" / "figures" / "2800_HK_return_acf.png",
    "return_pacf_plot": PROJECT_ROOT / "reports" / "figures" / "2800_HK_return_pacf.png",
    "squared_return_acf_plot": PROJECT_ROOT / "reports" / "figures" / "2800_HK_squared_return_acf.png",
}


st.set_page_config(
    page_title="ELEC4545 Portfolio Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path: str, parse_dates: tuple[str, ...] = ("Date",)) -> pd.DataFrame | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    df = pd.read_csv(file_path)
    for column in parse_dates:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_text(path: str) -> str | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return file_path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_raw_summary(scope: dict | None) -> pd.DataFrame:
    if not scope:
        return pd.DataFrame()
    raw_dir = PROJECT_ROOT / scope["data_contract"]["raw_dir"]
    suffix = scope["data_contract"]["raw_file_suffix"]
    price_priority = scope["forecast_target"]["price_field_priority"]
    rows: list[dict] = []
    for item in scope["asset_universe"]["symbols"]:
        symbol = item["symbol"]
        path = raw_dir / f"{symbol.replace('.', '_')}{suffix}"
        row = {
            "symbol": symbol,
            "name": item["name"],
            "market": item["market"],
            "role": item["role"],
            "file": str(path.relative_to(PROJECT_ROOT)),
            "available": path.exists(),
            "rows": 0,
            "start": "",
            "end": "",
            "price_column": "",
        }
        if path.exists():
            try:
                df = pd.read_csv(path)
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                    valid_dates = df["Date"].dropna()
                    if not valid_dates.empty:
                        row["start"] = valid_dates.min().strftime("%Y-%m-%d")
                        row["end"] = valid_dates.max().strftime("%Y-%m-%d")
                row["rows"] = int(len(df))
                row["price_column"] = next((col for col in price_priority if col in df.columns), "")
            except Exception as exc:  # pragma: no cover - visible UI fallback
                row["price_column"] = f"read error: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def warn_missing(label: str, path: Path) -> None:
    st.warning(f"{label} is missing: `{path.relative_to(PROJECT_ROOT)}`")


def warn_missing_with_command(label: str, path: Path, command: str) -> None:
    st.warning(f"{label} is missing: `{path.relative_to(PROJECT_ROOT)}`")
    st.code(command, language="powershell")


def fmt_pct(value) -> str:
    if pd.isna(value) or value == "":
        return "n/a"
    return f"{float(value):.2%}"


def fmt_num(value) -> str:
    if pd.isna(value) or value == "":
        return "n/a"
    return f"{float(value):.3f}"


def sample_label(df: pd.DataFrame | None) -> str:
    if df is None or df.empty or "Date" not in df.columns:
        return "sample unavailable"
    dates = df["Date"].dropna()
    if dates.empty:
        return "sample unavailable"
    return f"{dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')} ({len(df)} rows)"


def current_row(benchmark: pd.DataFrame | None, name: str) -> pd.Series | None:
    if benchmark is None or benchmark.empty or "strategy" not in benchmark.columns:
        return None
    match = benchmark.loc[benchmark["strategy"] == name]
    if match.empty:
        return None
    return match.iloc[0]


def metric_card(label: str, value, help_text: str | None = None, percent: bool = True) -> None:
    text = fmt_pct(value) if percent else fmt_num(value)
    st.metric(label, text, help=help_text)


def numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def drawdown_from_returns(returns: pd.Series) -> pd.Series:
    values = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    equity = (1.0 + values).cumprod()
    peak = equity.cummax()
    return equity / peak - 1.0


def line_chart(df: pd.DataFrame, x: str, y_columns: list[str], title: str) -> None:
    available = [column for column in y_columns if column in df.columns]
    if not available:
        st.info(f"No chart columns available for {title}.")
        return
    chart_df = df[[x] + available].dropna(subset=[x]).set_index(x)
    if chart_df.empty:
        st.info(f"No rows available for {title}.")
        return
    st.line_chart(chart_df, height=280)


def bar_chart(df: pd.DataFrame, value_column: str, label_column: str = "strategy") -> None:
    if df.empty or value_column not in df.columns:
        st.info(f"No data for {value_column}.")
        return
    chart_df = df[[label_column, value_column]].copy()
    chart_df[value_column] = pd.to_numeric(chart_df[value_column], errors="coerce")
    chart_df = chart_df.dropna().set_index(label_column)
    if chart_df.empty:
        st.info(f"No numeric data for {value_column}.")
        return
    st.bar_chart(chart_df, height=260)


def display_benchmark_statement(benchmark: pd.DataFrame | None) -> None:
    if benchmark is None or benchmark.empty:
        return
    current = current_row(benchmark, "Current ARIMA/GARCH risk-adjusted PCA portfolio")
    buy_hold = current_row(benchmark, "Equal-weight buy-and-hold")
    rebalanced = current_row(benchmark, "Equal-weight rebalanced")
    earlier = current_row(benchmark, "Earlier PCA + AR(1) portfolio")
    if current is None:
        return
    lines = []
    for label, row in [
        ("equal-weight buy-and-hold", buy_hold),
        ("equal-weight rebalanced", rebalanced),
        ("earlier PCA + AR(1)", earlier),
    ]:
        if row is None:
            continue
        delta = float(current["total_return"]) - float(row["total_return"])
        if delta >= 0:
            lines.append(f"Beats {label} by {delta:.2%} percentage points of total return.")
        else:
            lines.append(f"Trails {label} by {abs(delta):.2%} percentage points of total return.")
    st.info(" ".join(lines))


def page_overview(scope: dict | None, benchmark: pd.DataFrame | None) -> None:
    st.title("ELEC4545 Financial Time-Series Dashboard")
    st.caption("Read-only demo dashboard. It summarizes generated artifacts; it does not run trading models.")
    st.subheader("Workflow")
    st.write(
        "Raw market CSVs -> single-asset classical baseline -> validation-aware Phase 4 risk checks -> "
        "multi-asset PCA factor portfolio -> benchmark comparison and risk audit."
    )
    if scope:
        symbols = ", ".join(item["symbol"] for item in scope["asset_universe"]["symbols"])
        st.write(f"Configured universe: `{symbols}`. Primary baseline: `{scope['asset_universe']['primary_symbol']}`.")
    else:
        warn_missing("Scope config", PATHS["scope"])

    if benchmark is None:
        warn_missing("Benchmark comparison CSV", PATHS["benchmark"])
        return

    current = current_row(benchmark, "Current ARIMA/GARCH risk-adjusted PCA portfolio")
    buy_hold = current_row(benchmark, "Equal-weight buy-and-hold")
    earlier = current_row(benchmark, "Earlier PCA + AR(1) portfolio")
    cols = st.columns(5)
    with cols[0]:
        metric_card("Current return", current["total_return"] if current is not None else np.nan)
    with cols[1]:
        metric_card("Current Sharpe", current["sharpe"] if current is not None else np.nan, percent=False)
    with cols[2]:
        metric_card("Current max drawdown", current["max_drawdown"] if current is not None else np.nan)
    with cols[3]:
        metric_card("EW buy-hold return", buy_hold["total_return"] if buy_hold is not None else np.nan)
    with cols[4]:
        metric_card("Earlier AR(1) return", earlier["total_return"] if earlier is not None else np.nan)
    display_benchmark_statement(benchmark)
    st.dataframe(
        benchmark[["strategy", "sample_start", "sample_end", "total_return", "sharpe", "max_drawdown"]],
        width="stretch",
        hide_index=True,
    )


def page_data_universe(scope: dict | None) -> None:
    st.title("Data Universe")
    if not scope:
        warn_missing("Scope config", PATHS["scope"])
        return
    assets = pd.DataFrame(scope["asset_universe"]["symbols"])
    st.subheader("Configured Assets")
    st.dataframe(assets, width="stretch", hide_index=True)
    st.subheader("Raw CSV Availability")
    raw_summary = load_raw_summary(scope)
    st.dataframe(raw_summary, width="stretch", hide_index=True)


def page_single_asset() -> None:
    st.title("Single-Asset Classical Baseline: 2800.HK")
    st.caption("Main course-native baseline: AR/MA/ARMA/ARIMA-family forecast source with Futu fixed-cost backtest.")
    df = load_csv(str(PATHS["single_classical_backtest"]))
    if df is None:
        warn_missing_with_command(
            "2800.HK classical forecast report",
            PATHS["classical_report"],
            "python run_classical_forecast.py --symbol 2800.HK --write-report",
        )
        warn_missing_with_command(
            "2800.HK classical backtest curve",
            PATHS["single_classical_backtest"],
            "python run_backtest.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_costfutufixed --write-report",
        )
        return
    st.caption(sample_label(df))

    classical_eval = load_csv(str(PATHS["classical_eval"]))
    st.subheader("Signal Diagnostics")
    if classical_eval is None:
        warn_missing_with_command(
            "2800.HK classical forecast evaluation CSV",
            PATHS["classical_eval"],
            "python run_classical_forecast.py --symbol 2800.HK --write-report",
        )
    elif "predicted_log_return_classical" not in classical_eval.columns:
        st.warning("Classical forecast evaluation CSV is present but missing `predicted_log_return_classical`.")
    else:
        predictions = pd.to_numeric(classical_eval["predicted_log_return_classical"], errors="coerce").dropna()
        strategy_weight = pd.to_numeric(df.get("strategy_weight", pd.Series(dtype=float)), errors="coerce")
        positive_prediction_days = int((predictions > 0).sum())
        total_forecast_rows = int(len(predictions))
        active_trading_days = int((strategy_weight > 0).sum())
        average_strategy_weight = strategy_weight.mean()
        selected_model_label = "n/a"
        if "selected_model_label" in classical_eval.columns:
            label_counts = classical_eval["selected_model_label"].dropna().astype(str)
            if not label_counts.empty:
                selected_model_label = label_counts.mode().iloc[0]
        metric_rows = [
            [
                ("Prediction min", predictions.min() if not predictions.empty else np.nan, True),
                ("Prediction median", predictions.median() if not predictions.empty else np.nan, True),
                ("Prediction max", predictions.max() if not predictions.empty else np.nan, True),
                ("Positive prediction days", positive_prediction_days, False),
            ],
            [
                ("Total forecast rows", total_forecast_rows, False),
                ("Active trading days", active_trading_days, False),
                ("Average strategy weight", average_strategy_weight, True),
                ("Selected model", selected_model_label, False),
            ],
        ]
        for metric_row in metric_rows:
            cols = st.columns(len(metric_row))
            for col, (label, value, as_percent) in zip(cols, metric_row):
                with col:
                    if isinstance(value, str):
                        st.metric(label, value)
                    else:
                        metric_card(label, value, percent=as_percent)
        if positive_prediction_days == 0 or active_trading_days == 0:
            st.warning(
                "The classical baseline generated no positive predicted returns under the current long/flat rule, "
                "so the strategy stayed in cash. This is a valid but weak baseline result, not a charting error."
            )

    strategy_equity = pd.to_numeric(df.get("strategy_equity", pd.Series(dtype=float)), errors="coerce").dropna()
    strategy_net_return = pd.to_numeric(df.get("strategy_net_return", pd.Series(dtype=float)), errors="coerce").dropna()
    flat_cash_strategy = (
        not strategy_equity.empty
        and not strategy_net_return.empty
        and np.isclose(strategy_equity, 1.0).all()
        and np.isclose(strategy_net_return, 0.0).all()
    )
    st.subheader("Strategy vs Buy-and-Hold Equity")
    if flat_cash_strategy:
        st.info("Strategy equity, return, and drawdown are flat because the model stayed in cash for the full test period.")
    line_chart(df, "Date", ["strategy_equity", "buy_hold_equity"], "single-asset equity")
    if "strategy_net_return" in df.columns and "buy_hold_simple_return" in df.columns:
        drawdown = pd.DataFrame(
            {
                "Date": df["Date"],
                "Strategy drawdown": drawdown_from_returns(df["strategy_net_return"]),
                "Buy-and-hold drawdown": drawdown_from_returns(df["buy_hold_simple_return"]),
            }
        )
        st.subheader("Drawdown")
        line_chart(drawdown, "Date", ["Strategy drawdown", "Buy-and-hold drawdown"], "single-asset drawdown")
    metrics = {
        "Strategy total return": df["strategy_equity"].iloc[-1] - 1.0 if "strategy_equity" in df else np.nan,
        "Buy-hold total return": df["buy_hold_equity"].iloc[-1] - 1.0 if "buy_hold_equity" in df else np.nan,
        "Average exposure": pd.to_numeric(df.get("strategy_weight", pd.Series(dtype=float)), errors="coerce").mean(),
        "Total turnover": pd.to_numeric(df.get("position_change", pd.Series(dtype=float)), errors="coerce").sum(),
        "Transaction cost paid": pd.to_numeric(df.get("transaction_cost", pd.Series(dtype=float)), errors="coerce").sum(),
    }
    cols = st.columns(5)
    for col, (label, value) in zip(cols, metrics.items()):
        with col:
            metric_card(label, value, percent="turnover" not in label.lower())
    ridge = load_csv(str(PATHS["single_ridge_backtest"]))
    if ridge is not None:
        st.subheader("Optional Ridge ML Comparison")
        comparison = pd.DataFrame(
            [
                {
                    "variant": "Classical ARIMA-family baseline",
                    "total_return": df["strategy_equity"].iloc[-1] - 1.0 if "strategy_equity" in df else np.nan,
                    "buy_hold_total_return": df["buy_hold_equity"].iloc[-1] - 1.0 if "buy_hold_equity" in df else np.nan,
                    "total_turnover": pd.to_numeric(df.get("position_change", pd.Series(dtype=float)), errors="coerce").sum(),
                    "transaction_cost_paid": pd.to_numeric(df.get("transaction_cost", pd.Series(dtype=float)), errors="coerce").sum(),
                },
                {
                    "variant": "Ridge ML comparison",
                    "total_return": ridge["strategy_equity"].iloc[-1] - 1.0 if "strategy_equity" in ridge else np.nan,
                    "buy_hold_total_return": ridge["buy_hold_equity"].iloc[-1] - 1.0 if "buy_hold_equity" in ridge else np.nan,
                    "total_turnover": pd.to_numeric(ridge.get("position_change", pd.Series(dtype=float)), errors="coerce").sum(),
                    "transaction_cost_paid": pd.to_numeric(ridge.get("transaction_cost", pd.Series(dtype=float)), errors="coerce").sum(),
                },
            ]
        )
        st.dataframe(comparison, width="stretch", hide_index=True)


def page_validation_phase4() -> None:
    st.title("Validation-Aware Phase 4")
    sweep = load_csv(str(PATHS["phase4_validation"]), parse_dates=())
    if sweep is None:
        warn_missing_with_command(
            "Validation-aware Phase 4 sweep",
            PATHS["phase4_validation"],
            "python run_phase4_experiments.py --symbol 2800.HK --forecast-source classical --cost-model futu-fixed --output-tag classical_futu_fixed --validation-aware --write-report",
        )
        return
    selected = sweep.loc[sweep["selected"].astype(str).str.lower() == "true"]
    selected_row = selected.iloc[0] if not selected.empty else sweep.iloc[0]
    st.caption(
        f"Validation: {selected_row.get('validation_start_date', 'n/a')} to {selected_row.get('validation_end_date', 'n/a')} | "
        f"Held-out: {selected_row.get('test_start_date', 'n/a')} to {selected_row.get('test_end_date', 'n/a')}"
    )
    cols = st.columns(4)
    with cols[0]:
        metric_card("Selected threshold", selected_row["signal_threshold_bps"], percent=False)
    with cols[1]:
        metric_card("Selected cost", selected_row["transaction_cost_bps"], percent=False)
    with cols[2]:
        metric_card("Validation Sharpe", selected_row["validation_strategy_sharpe"], percent=False)
    with cols[3]:
        metric_card("Held-out Sharpe", selected_row["test_strategy_sharpe"], percent=False)
    selected_curve = load_csv(str(PATHS["phase4_selected_curve"]))
    test_returns = (
        pd.to_numeric(sweep["test_strategy_total_return"], errors="coerce").dropna()
        if "test_strategy_total_return" in sweep.columns
        else pd.Series(dtype=float)
    )
    test_sharpes = (
        pd.to_numeric(sweep["test_strategy_sharpe"], errors="coerce").dropna()
        if "test_strategy_sharpe" in sweep.columns
        else pd.Series(dtype=float)
    )
    all_candidate_test_metrics_zero = (
        not test_returns.empty
        and not test_sharpes.empty
        and np.isclose(test_returns, 0.0).all()
        and np.isclose(test_sharpes, 0.0).all()
    )
    selected_curve_all_cash = False
    if selected_curve is not None and "strategy_weight" in selected_curve.columns:
        selected_weights = pd.to_numeric(selected_curve["strategy_weight"], errors="coerce").dropna()
        selected_curve_all_cash = not selected_weights.empty and np.isclose(selected_weights, 0.0).all()
    if all_candidate_test_metrics_zero or selected_curve_all_cash:
        st.warning(
            "All Phase 4 candidates stayed in cash because the selected classical forecast produced no positive "
            "trading signals under the tested thresholds. This means the validation sweep did not find an active "
            "single-asset trading rule for this baseline."
        )
    metric_cols = [
        "signal_threshold_bps",
        "transaction_cost_bps",
        "validation_strategy_total_return",
        "validation_strategy_sharpe",
        "test_strategy_total_return",
        "test_strategy_sharpe",
        "test_buy_hold_total_return",
        "test_return_delta_vs_buy_hold",
    ]
    st.subheader("Candidate Sweep")
    st.dataframe(sweep[[c for c in metric_cols if c in sweep.columns]], width="stretch", hide_index=True)
    if selected_curve is not None:
        st.subheader("Held-Out Selected Strategy Curve")
        line_chart(selected_curve, "Date", ["strategy_equity", "buy_hold_equity"], "held-out selected curve")


def page_multi_asset() -> None:
    st.title("Multi-Asset PCA Factor Portfolio")
    curve = load_csv(str(PATHS["multi_curve"]))
    weights = load_csv(str(PATHS["multi_weights"]))
    if curve is None:
        warn_missing("Current multi-asset portfolio curve", PATHS["multi_curve"])
        return
    st.caption(sample_label(curve))
    st.subheader("Equity Curves")
    line_chart(
        curve,
        "Date",
        ["strategy_equity", "equal_weight_buy_hold_equity", "equal_weight_rebalanced_equity"],
        "multi-asset equity",
    )
    st.subheader("Drawdowns")
    drawdown = pd.DataFrame(
        {
            "Date": curve["Date"],
            "Current portfolio": drawdown_from_returns(curve["portfolio_net_return"]),
            "EW buy-hold": drawdown_from_returns(curve["equal_weight_buy_hold_return"]),
            "EW rebalanced": drawdown_from_returns(curve["equal_weight_rebalanced_return"]),
        }
    )
    line_chart(drawdown, "Date", ["Current portfolio", "EW buy-hold", "EW rebalanced"], "multi-asset drawdown")
    if weights is None:
        warn_missing("Current multi-asset portfolio weights", PATHS["multi_weights"])
        return

    st.subheader("Concentration / Exposure Over Time")
    st.write(
        "`exposure` is the sum of asset weights, and `cash_weight` is `1 - exposure`. Under the current "
        "long-only normalization rule, exposure can jump between 0 and 1: the strategy allocates fully across "
        "assets with positive risk-adjusted scores, or holds cash when all scores are non-positive."
    )
    line_chart(weights, "Date", ["max_asset_weight", "cash_weight", "exposure"], "concentration / exposure")

    st.subheader("How Weights Are Calculated")
    st.write(
        "The PCA factor model extracts common latent return factors. ARIMA-family models forecast factor means, "
        "and ARCH/GARCH-family models estimate factor and residual risk. Expected asset returns are reconstructed "
        "through PCA loadings, then converted into risk-adjusted long-only scores. Positive scores are normalized "
        "into portfolio weights. This final allocation rule is a project implementation choice, not a direct "
        "mean-variance optimizer."
    )

    weight_columns = [column for column in weights.columns if column.startswith("weight_")]
    st.subheader("Latest Weights Snapshot")
    if weight_columns and not weights.empty:
        latest = weights.sort_values("Date").iloc[-1] if "Date" in weights.columns else weights.iloc[-1]
        audit_cols = ["cash_weight", "exposure", "max_asset_weight", "positive_asset_count"]
        available_audit_cols = [column for column in audit_cols if column in weights.columns]
        if available_audit_cols:
            cols = st.columns(len(available_audit_cols))
            for col, column in zip(cols, available_audit_cols):
                with col:
                    metric_card(
                        column.replace("_", " "),
                        latest[column],
                        percent=column != "positive_asset_count",
                    )
        holdings = pd.DataFrame(
            {
                "asset": [column.replace("weight_", "") for column in weight_columns],
                "weight": [pd.to_numeric(pd.Series([latest[column]]), errors="coerce").iloc[0] for column in weight_columns],
            }
        ).sort_values("weight", ascending=False)
        st.dataframe(holdings, width="stretch", hide_index=True)
    else:
        st.info("No asset weight columns are available in the weights artifact.")

    if weight_columns:
        st.subheader("Asset Weights")
        st.area_chart(weights[["Date"] + weight_columns].set_index("Date"), height=280)


def page_benchmark(benchmark: pd.DataFrame | None) -> None:
    st.title("Benchmark Comparison")
    if benchmark is None:
        warn_missing("Benchmark comparison CSV", PATHS["benchmark"])
        return
    display_benchmark_statement(benchmark)
    st.subheader("Strategy Table")
    table_cols = [
        "strategy",
        "sample_start",
        "sample_end",
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
    ]
    st.dataframe(benchmark[[c for c in table_cols if c in benchmark.columns]], width="stretch", hide_index=True)
    cols = st.columns(3)
    with cols[0]:
        st.subheader("Total Return")
        bar_chart(benchmark, "total_return")
    with cols[1]:
        st.subheader("Sharpe")
        bar_chart(benchmark, "sharpe")
    with cols[2]:
        st.subheader("Max Drawdown")
        bar_chart(benchmark, "max_drawdown")


def page_risk_audit(benchmark: pd.DataFrame | None) -> None:
    st.title("Risk Audit")
    if benchmark is None:
        warn_missing("Benchmark comparison CSV", PATHS["benchmark"])
        return
    st.subheader("Tail Risk")
    risk_cols = ["strategy", "var_95", "cvar_95", "var_99", "cvar_99", "max_drawdown"]
    st.dataframe(benchmark[[c for c in risk_cols if c in benchmark.columns]], width="stretch", hide_index=True)
    st.subheader("Turnover and Cost")
    turnover_cols = ["strategy", "average_turnover", "total_turnover", "transaction_cost_paid", "average_exposure", "average_cash_weight"]
    st.dataframe(benchmark[[c for c in turnover_cols if c in benchmark.columns]], width="stretch", hide_index=True)
    st.subheader("Concentration")
    concentration_cols = [
        "strategy",
        "average_max_asset_weight",
        "maximum_observed_max_asset_weight",
        "average_positive_asset_count",
    ]
    st.dataframe(benchmark[[c for c in concentration_cols if c in benchmark.columns]], width="stretch", hide_index=True)
    weights = load_csv(str(PATHS["multi_weights"]))
    if weights is not None:
        st.subheader("Current Portfolio Audit Series")
        line_chart(weights, "Date", ["max_asset_weight", "cash_weight", "positive_asset_count"], "audit series")


def page_time_series_diagnostics() -> None:
    st.title("Time-Series Diagnostics")
    st.caption("Read-only diagnostics page. It displays generated artifacts and does not run model scripts.")
    st.write(
        "The project models returns instead of price levels because return series are closer to stationary inputs for "
        "the ADF, ACF/PACF, and ARIMA-family tools used in the course. Squared-return ACF is included as a compact "
        "check for volatility clustering."
    )

    st.subheader("2800.HK Basic Return Diagnostics")
    features = load_csv(str(PATHS["features"]))
    classical_report = load_text(str(PATHS["classical_report"]))
    if features is None:
        warn_missing_with_command(
            "Feature diagnostics",
            PATHS["features"],
            "python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20",
        )
    elif "log_return" not in features.columns:
        st.warning("Feature file is present but does not contain `log_return`.")
    else:
        returns = pd.to_numeric(features["log_return"], errors="coerce").dropna()
        cols = st.columns(5)
        with cols[0]:
            metric_card("Rows", len(returns), percent=False)
        with cols[1]:
            metric_card("Mean return", returns.mean())
        with cols[2]:
            metric_card("Return std", returns.std())
        with cols[3]:
            metric_card("Lag-1 autocorr", returns.autocorr(lag=1), percent=False)
        with cols[4]:
            metric_card("Lag-5 autocorr", returns.autocorr(lag=5), percent=False)
        if classical_report and "ADF p-value" in classical_report:
            adf_line = next((line for line in classical_report.splitlines() if "ADF p-value" in line), "")
            if adf_line:
                st.info(f"Classical report {adf_line.strip('- ')}")
        else:
            st.info("ADF summary is unavailable in generated report artifacts.")

    st.subheader("ACF / PACF Diagnostics")
    acf_pacf = load_csv(str(PATHS["acf_pacf"]), parse_dates=())
    if acf_pacf is None:
        warn_missing_with_command(
            "ACF/PACF diagnostic CSV",
            PATHS["acf_pacf"],
            "python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20",
        )
    else:
        preview_cols = ["lag", "return_acf", "return_pacf", "squared_return_acf"]
        st.dataframe(acf_pacf[[c for c in preview_cols if c in acf_pacf.columns]].head(21), width="stretch", hide_index=True)

    plot_specs = [
        ("Log Return ACF", PATHS["return_acf_plot"]),
        ("Log Return PACF", PATHS["return_pacf_plot"]),
        ("Squared Log Return ACF", PATHS["squared_return_acf_plot"]),
    ]
    plot_cols = st.columns(3)
    for col, (label, path) in zip(plot_cols, plot_specs):
        with col:
            st.markdown(f"**{label}**")
            if path.exists():
                st.image(str(path), use_container_width=True)
            else:
                warn_missing_with_command(
                    label,
                    path,
                    "python run_diagnostics.py --symbol 2800.HK --save-features --save-acf-pacf --max-lags 20",
                )

    st.subheader("Classical ARIMA-Family Selection")
    if classical_report is not None:
        st.markdown(classical_report)
    else:
        warn_missing_with_command(
            "Classical forecast report",
            PATHS["classical_report"],
            "python run_classical_forecast.py --symbol 2800.HK --write-report",
        )
        classical_eval = load_csv(str(PATHS["classical_eval"]))
        if classical_eval is not None:
            preview_cols = [
                "Date",
                "selected_model_label",
                "selected_order_p",
                "selected_order_d",
                "selected_order_q",
                "selection_criterion",
                "criterion_value",
            ]
            st.dataframe(classical_eval[[c for c in preview_cols if c in classical_eval.columns]].head(10), width="stretch", hide_index=True)
        else:
            warn_missing_with_command(
                "Classical forecast evaluation CSV",
                PATHS["classical_eval"],
                "python run_classical_forecast.py --symbol 2800.HK --write-report",
            )

    st.subheader("Factor Model Selection")
    factor_selection = load_csv(str(PATHS["factor_selection"]))
    if factor_selection is None:
        warn_missing_with_command(
            "Current factor model selection CSV",
            PATHS["factor_selection"],
            "python run_multi_asset_factor.py --cost-model futu-fixed --write-report",
        )
    else:
        summary_cols = [
            "factor",
            "selected_mean_model",
            "order_p",
            "diff_d",
            "order_q",
            "selection_criterion",
            "adf_pvalue",
        ]
        latest = factor_selection.copy()
        if "Date" in latest.columns:
            max_date = latest["Date"].dropna().max()
            latest = latest.loc[latest["Date"] == max_date] if pd.notna(max_date) else latest
            st.caption(f"Latest selection snapshot: {max_date.strftime('%Y-%m-%d') if pd.notna(max_date) else 'n/a'}")
        st.dataframe(latest[[c for c in summary_cols if c in latest.columns]].head(10), width="stretch", hide_index=True)
        if {"factor", "selected_mean_model"}.issubset(factor_selection.columns):
            counts = (
                factor_selection.groupby(["factor", "selected_mean_model"])
                .size()
                .reset_index(name="count")
                .sort_values(["factor", "count"], ascending=[True, False])
            )
            st.caption("Selection frequency across rolling factor-model artifacts")
            st.dataframe(counts, width="stretch", hide_index=True)


def page_artifact_guide() -> None:
    st.title("Artifact Guide")
    st.write("This dashboard is read-only and uses local CSV/JSON/report artifacts.")
    st.subheader("Demo Path")
    st.write("Overview -> Benchmark Comparison -> Multi-Asset Portfolio -> Risk Audit -> Artifact Guide.")
    st.subheader("Key Commands")
    st.code(
        "python -m streamlit run app\\streamlit_app.py\n"
        "python run_smoke_checks.py",
        language="powershell",
    )
    st.subheader("Key Inputs")
    for label, path in PATHS.items():
        exists = path.exists()
        st.write(f"- `{label}`: `{path.relative_to(PROJECT_ROOT)}` {'OK' if exists else 'missing'}")
    st.subheader("Scope")
    st.write("The UI does not run model scripts, download data, or update generated portfolio outputs.")


def main() -> None:
    scope = load_json(str(PATHS["scope"]))
    benchmark = load_csv(str(PATHS["benchmark"]), parse_dates=())
    if benchmark is not None:
        benchmark = numeric_columns(
            benchmark,
            [
                "total_return",
                "annual_return",
                "annual_volatility",
                "sharpe",
                "max_drawdown",
                "var_95",
                "cvar_95",
                "var_99",
                "cvar_99",
                "average_turnover",
                "total_turnover",
                "transaction_cost_paid",
                "average_exposure",
                "average_cash_weight",
                "average_max_asset_weight",
                "maximum_observed_max_asset_weight",
                "average_positive_asset_count",
            ],
        )

    pages = {
        "Overview": lambda: page_overview(scope, benchmark),
        "Data Universe": lambda: page_data_universe(scope),
        "Single-Asset Classical Baseline": page_single_asset,
        "Time-Series Diagnostics": page_time_series_diagnostics,
        "Validation-Aware Phase 4": page_validation_phase4,
        "Multi-Asset Portfolio": page_multi_asset,
        "Benchmark Comparison": lambda: page_benchmark(benchmark),
        "Risk Audit": lambda: page_risk_audit(benchmark),
        "Artifact Guide": page_artifact_guide,
    }

    st.sidebar.title("ELEC4545 Demo")
    page_name = st.sidebar.radio("Page", list(pages), index=0)
    st.sidebar.caption("Read-only artifact dashboard")
    pages[page_name]()


if __name__ == "__main__":
    main()
