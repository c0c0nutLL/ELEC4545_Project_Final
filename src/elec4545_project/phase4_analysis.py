from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _project_relative_path(path: Path | str | None) -> str:
    if path is None:
        return ""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _symbol_key(symbol: str) -> str:
    return symbol.replace(".", "_")


def phase4_sweep_path(symbol: str, output_tag: str | None = None) -> Path:
    suffix = f"_{output_tag}" if output_tag else ""
    return PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}{suffix}_phase4_sweep.csv"


def load_phase4_sweep(symbol: str, output_tag: str | None = None):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = phase4_sweep_path(symbol, output_tag=output_tag)
    if not path.exists():
        raise FileNotFoundError(f"Phase 4 sweep file not found for {symbol}: {path}")
    df = pd.read_csv(path)
    return df, path


def _selected_validation_row(df):
    if "selected" not in df.columns:
        return df.iloc[0]
    selected_mask = df["selected"].astype(str).str.lower() == "true"
    if selected_mask.any():
        return df.loc[selected_mask].iloc[0]
    return df.iloc[0]


def build_phase4_review(symbols: list[str], output_tag: str | None = None) -> dict:
    pd = _require_module("pandas", "pip install -r requirements.txt")
    np = _require_module("numpy", "pip install -r requirements.txt")

    rows: list[dict] = []
    missing: list[str] = []
    for symbol in symbols:
        try:
            df, path = load_phase4_sweep(symbol, output_tag=output_tag)
        except FileNotFoundError:
            missing.append(symbol)
            continue

        if df.empty:
            missing.append(symbol)
            continue

        validation_aware = "validation_strategy_sharpe" in df.columns and "test_strategy_sharpe" in df.columns
        if validation_aware:
            best = _selected_validation_row(df)
            rows.append(
                {
                    "review_mode": "validation_aware",
                    "symbol": symbol,
                    "sweep_path": _project_relative_path(path),
                    "best_threshold_bps": float(best["signal_threshold_bps"]),
                    "best_cost_bps": float(best["transaction_cost_bps"]),
                    "best_strategy_total_return": float(best["test_strategy_total_return"]),
                    "best_strategy_sharpe": float(best["test_strategy_sharpe"]),
                    "best_strategy_max_drawdown": float(best["test_strategy_max_drawdown"]),
                    "best_exposure_ratio": float(best["test_exposure_ratio"]),
                    "buy_hold_total_return": float(best["test_buy_hold_total_return"]),
                    "buy_hold_sharpe": float(best["test_buy_hold_sharpe"]),
                    "buy_hold_max_drawdown": float(best["test_buy_hold_max_drawdown"]),
                    "baseline_total_return": np.nan,
                    "baseline_sharpe": np.nan,
                    "baseline_max_drawdown": np.nan,
                    "sharpe_improvement_vs_baseline": np.nan,
                    "return_improvement_vs_baseline": np.nan,
                    "sharpe_delta_vs_buy_hold": float(best["test_sharpe_delta_vs_buy_hold"]),
                    "return_delta_vs_buy_hold": float(best["test_return_delta_vs_buy_hold"]),
                    "validation_start_date": best.get("validation_start_date"),
                    "validation_end_date": best.get("validation_end_date"),
                    "test_start_date": best.get("test_start_date"),
                    "test_end_date": best.get("test_end_date"),
                }
            )
            continue

        best = df.iloc[0]
        baseline_mask = (df["transaction_cost_bps"] == 0.0) & (df["signal_threshold_bps"] == 0.0)
        baseline = df.loc[baseline_mask].iloc[0] if baseline_mask.any() else best

        rows.append(
            {
                "review_mode": "full_sample",
                "symbol": symbol,
                "sweep_path": _project_relative_path(path),
                "best_threshold_bps": float(best["signal_threshold_bps"]),
                "best_cost_bps": float(best["transaction_cost_bps"]),
                "best_strategy_total_return": float(best["strategy_total_return"]),
                "best_strategy_sharpe": float(best["strategy_sharpe"]),
                "best_strategy_max_drawdown": float(best["strategy_max_drawdown"]),
                "best_exposure_ratio": float(best["exposure_ratio"]),
                "buy_hold_total_return": float(best["buy_hold_total_return"]),
                "buy_hold_sharpe": float(best["buy_hold_sharpe"]),
                "buy_hold_max_drawdown": float(best["buy_hold_max_drawdown"]),
                "baseline_total_return": float(baseline["strategy_total_return"]),
                "baseline_sharpe": float(baseline["strategy_sharpe"]),
                "baseline_max_drawdown": float(baseline["strategy_max_drawdown"]),
                "sharpe_improvement_vs_baseline": float(best["strategy_sharpe"] - baseline["strategy_sharpe"]),
                "return_improvement_vs_baseline": float(
                    best["strategy_total_return"] - baseline["strategy_total_return"]
                ),
                "sharpe_delta_vs_buy_hold": float(best["strategy_sharpe"] - best["buy_hold_sharpe"]),
                "return_delta_vs_buy_hold": float(best["strategy_total_return"] - best["buy_hold_total_return"]),
            }
        )

    review_df = pd.DataFrame(rows)
    if not review_df.empty:
        review_df = review_df.sort_values(
            by=["best_strategy_sharpe", "sharpe_improvement_vs_baseline", "best_strategy_total_return"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    recommended_symbol = review_df.iloc[0]["symbol"] if not review_df.empty else None
    return {
        "symbols": symbols,
        "output_tag": output_tag,
        "missing_symbols": missing,
        "review_table": review_df,
        "recommended_symbol": recommended_symbol,
    }


def format_phase4_review(review: dict) -> str:
    table = review["review_table"]
    lines = [
        "Phase 4 review",
        "--------------",
        f"Output tag: {review['output_tag']}" if review["output_tag"] else "Output tag: baseline",
    ]

    if review["missing_symbols"]:
        lines.append(f"Missing sweep inputs: {', '.join(review['missing_symbols'])}")

    if table.empty:
        lines.append("No sweep results available.")
        return "\n".join(lines)

    lines.extend(
        [
            f"Reviewed symbols: {', '.join(table['symbol'])}",
            f"Recommended report example: {review['recommended_symbol']}",
            "",
            "Per-symbol summary:",
        ]
    )
    for _, row in table.iterrows():
        if row.get("review_mode") == "validation_aware":
            lines.extend(
                [
                    f"- {row['symbol']}: validation-selected threshold={row['best_threshold_bps']:.2f}bps, "
                    f"cost={row['best_cost_bps']:.2f}bps, "
                    f"held-out Sharpe={row['best_strategy_sharpe']:.6f}, "
                    f"held-out Sharpe delta vs buy-hold={row['sharpe_delta_vs_buy_hold']:.6f}",
                    f"  held-out return={row['best_strategy_total_return']:.6%}, "
                    f"buy-hold return={row['buy_hold_total_return']:.6%}, "
                    f"held-out max drawdown={row['best_strategy_max_drawdown']:.6%}",
                ]
            )
            continue
        lines.extend(
            [
                f"- {row['symbol']}: best threshold={row['best_threshold_bps']:.2f}bps, "
                f"best cost={row['best_cost_bps']:.2f}bps, "
                f"best Sharpe={row['best_strategy_sharpe']:.6f}, "
                f"Sharpe improvement vs baseline={row['sharpe_improvement_vs_baseline']:.6f}, "
                f"Sharpe delta vs buy-hold={row['sharpe_delta_vs_buy_hold']:.6f}",
                f"  best return={row['best_strategy_total_return']:.6%}, "
                f"baseline return={row['baseline_total_return']:.6%}, "
                f"buy-hold return={row['buy_hold_total_return']:.6%}, "
                f"best max drawdown={row['best_strategy_max_drawdown']:.6%}",
            ]
        )
    return "\n".join(lines)


def write_phase4_review_report(review: dict) -> tuple[Path, Path]:
    table = review["review_table"]
    suffix = f"_{review['output_tag']}" if review["output_tag"] else ""
    csv_path = PROJECT_ROOT / "data" / "processed" / f"phase4_review{suffix}.csv"
    report_path = PROJECT_ROOT / "reports" / f"phase4_review{suffix}.md"

    if not table.empty:
        table.to_csv(csv_path, index=False)
    else:
        csv_path.write_text("", encoding="utf-8")

    lines = [
        "# Phase 4 Review",
        "",
        f"- Output tag: `{review['output_tag']}`" if review["output_tag"] else "- Output tag: `baseline`",
        f"- Reviewed symbols: `{', '.join(review['symbols'])}`",
        f"- Missing sweep inputs: `{', '.join(review['missing_symbols'])}`"
        if review["missing_symbols"]
        else "- Missing sweep inputs: `none`",
        f"- Recommended report example: `{review['recommended_symbol']}`"
        if review["recommended_symbol"]
        else "- Recommended report example: `none`",
        f"- Review CSV: `{_project_relative_path(csv_path)}`",
        "",
    ]

    if table.empty:
        lines.append("No sweep results available.")
    else:
        lines.extend(["## Cross-Symbol Summary", ""])
        for _, row in table.iterrows():
            lines.extend([f"### {row['symbol']}", "", f"- Sweep CSV: `{_project_relative_path(row['sweep_path'])}`"])
            if row.get("review_mode") == "validation_aware":
                lines.extend(
                    [
                        "- Review mode: `validation_aware`",
                        f"- Validation-selected threshold (bps): `{row['best_threshold_bps']:.2f}`",
                        f"- Validation-selected cost (bps): `{row['best_cost_bps']:.2f}`",
                        f"- Held-out strategy total return: `{row['best_strategy_total_return']:.6%}`",
                        f"- Held-out strategy Sharpe: `{row['best_strategy_sharpe']:.6f}`",
                        f"- Held-out strategy max drawdown: `{row['best_strategy_max_drawdown']:.6%}`",
                        f"- Held-out buy-and-hold total return: `{row['buy_hold_total_return']:.6%}`",
                        f"- Held-out buy-and-hold Sharpe: `{row['buy_hold_sharpe']:.6f}`",
                        f"- Held-out Sharpe delta vs buy-and-hold: `{row['sharpe_delta_vs_buy_hold']:.6f}`",
                        f"- Held-out return delta vs buy-and-hold: `{row['return_delta_vs_buy_hold']:.6%}`",
                        "",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"- Best threshold (bps): `{row['best_threshold_bps']:.2f}`",
                        f"- Best cost (bps): `{row['best_cost_bps']:.2f}`",
                        f"- Best strategy total return: `{row['best_strategy_total_return']:.6%}`",
                        f"- Best strategy Sharpe: `{row['best_strategy_sharpe']:.6f}`",
                        f"- Best strategy max drawdown: `{row['best_strategy_max_drawdown']:.6%}`",
                        f"- Exposure ratio: `{row['best_exposure_ratio']:.6f}`",
                        f"- Baseline total return: `{row['baseline_total_return']:.6%}`",
                        f"- Baseline Sharpe: `{row['baseline_sharpe']:.6f}`",
                        f"- Sharpe improvement vs baseline: `{row['sharpe_improvement_vs_baseline']:.6f}`",
                        f"- Return improvement vs baseline: `{row['return_improvement_vs_baseline']:.6%}`",
                        f"- Buy-and-hold total return: `{row['buy_hold_total_return']:.6%}`",
                        f"- Buy-and-hold Sharpe: `{row['buy_hold_sharpe']:.6f}`",
                        f"- Sharpe delta vs buy-and-hold: `{row['sharpe_delta_vs_buy_hold']:.6f}`",
                        f"- Return delta vs buy-and-hold: `{row['return_delta_vs_buy_hold']:.6%}`",
                        "",
                    ]
                )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path, csv_path
