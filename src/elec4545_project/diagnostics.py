from __future__ import annotations

import math
from pathlib import Path

from elec4545_project.market_data import load_market_csv, processed_data_path, resolve_price_column


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def _require_from_module(module_name: str, names: list[str], install_hint: str):
    try:
        return __import__(module_name, fromlist=names)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def feature_columns() -> list[str]:
    return [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_5",
        "ma_5",
        "ma_20",
        "vol_10",
        "mom_5",
    ]


def build_return_features(symbol: str):
    np = _require_module("numpy", "pip install -r requirements.txt")
    df = load_market_csv(symbol)
    price_column = resolve_price_column(df)

    work = df.copy()
    work["price"] = work[price_column]
    work["log_return"] = np.log(work["price"] / work["price"].shift(1))
    work["squared_log_return"] = work["log_return"] ** 2
    work["target_log_return"] = work["log_return"].shift(-1)
    work["lag_1"] = work["log_return"].shift(1)
    work["lag_2"] = work["log_return"].shift(2)
    work["lag_3"] = work["log_return"].shift(3)
    work["lag_5"] = work["log_return"].shift(5)
    work["ma_5"] = work["price"].rolling(5).mean()
    work["ma_20"] = work["price"].rolling(20).mean()
    work["vol_10"] = work["log_return"].rolling(10).std()
    work["mom_5"] = work["price"].pct_change(5)
    return work


def _symbol_key(symbol: str) -> str:
    return symbol.replace(".", "_")


def acf_pacf_diagnostics_path(symbol: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / f"{_symbol_key(symbol)}_acf_pacf_diagnostics.csv"


def _effective_acf_pacf_lags(sample_size: int, requested_max_lags: int) -> int:
    if requested_max_lags < 0:
        raise ValueError("max_lags must be non-negative.")
    if sample_size < 2:
        raise ValueError("At least two clean log_return observations are required for ACF/PACF diagnostics.")
    acf_limit = sample_size - 1
    pacf_limit = max(0, sample_size // 2 - 1)
    return min(int(requested_max_lags), acf_limit, pacf_limit)


def compute_acf_pacf_diagnostics(symbol: str, max_lags: int = 20):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    stattools = _require_from_module(
        "statsmodels.tsa.stattools",
        ["acf", "pacf"],
        "pip install -r requirements.txt",
    )

    work = build_return_features(symbol)
    clean_returns = work["log_return"].dropna()
    effective_max_lags = _effective_acf_pacf_lags(len(clean_returns), int(max_lags))

    return_acf = stattools.acf(clean_returns, nlags=effective_max_lags, fft=False)
    return_pacf = stattools.pacf(clean_returns, nlags=effective_max_lags, method="ywm")
    squared_return_acf = stattools.acf(clean_returns**2, nlags=effective_max_lags, fft=False)

    diagnostics = pd.DataFrame(
        {
            "lag": range(effective_max_lags + 1),
            "return_acf": return_acf,
            "return_pacf": return_pacf,
            "squared_return_acf": squared_return_acf,
        }
    )
    diagnostics.attrs["requested_max_lags"] = int(max_lags)
    diagnostics.attrs["effective_max_lags"] = int(effective_max_lags)
    diagnostics.attrs["max_lags_reduced"] = int(effective_max_lags) < int(max_lags)

    path = acf_pacf_diagnostics_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(path, index=False)
    diagnostics.attrs["output_path"] = str(path)
    return diagnostics


def save_acf_pacf_plots(symbol: str, max_lags: int = 20) -> list[Path]:
    matplotlib = _require_module("matplotlib", "pip install -r requirements.txt")
    matplotlib.use("Agg")
    plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
    tsaplots = _require_from_module(
        "statsmodels.graphics.tsaplots",
        ["plot_acf", "plot_pacf"],
        "pip install -r requirements.txt",
    )

    work = build_return_features(symbol)
    clean_returns = work["log_return"].dropna()
    effective_max_lags = _effective_acf_pacf_lags(len(clean_returns), int(max_lags))
    symbol_key = _symbol_key(symbol)
    output_dir = PROJECT_ROOT / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_specs = [
        (
            clean_returns,
            tsaplots.plot_acf,
            output_dir / f"{symbol_key}_return_acf.png",
            f"{symbol} Log Return ACF",
            "Autocorrelation",
        ),
        (
            clean_returns,
            tsaplots.plot_pacf,
            output_dir / f"{symbol_key}_return_pacf.png",
            f"{symbol} Log Return PACF",
            "Partial autocorrelation",
        ),
        (
            clean_returns**2,
            tsaplots.plot_acf,
            output_dir / f"{symbol_key}_squared_return_acf.png",
            f"{symbol} Squared Log Return ACF",
            "Autocorrelation",
        ),
    ]

    saved_paths: list[Path] = []
    for series, plot_func, path, title, ylabel in plot_specs:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        plot_func(series, lags=effective_max_lags, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Lag")
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_paths.append(path)
    return saved_paths


def run_symbol_diagnostics(symbol: str) -> dict:
    np = _require_module("numpy", "pip install -r requirements.txt")
    work = build_return_features(symbol)
    price_column = resolve_price_column(work)

    clean_returns = work["log_return"].dropna()
    summary = {
        "symbol": symbol,
        "rows": int(len(work)),
        "start_date": work["Date"].min().strftime("%Y-%m-%d"),
        "end_date": work["Date"].max().strftime("%Y-%m-%d"),
        "price_column": price_column,
        "missing_close_like_values": int(work[price_column].isna().sum()),
        "missing_return_values": int(work["log_return"].isna().sum()),
        "return_mean": float(clean_returns.mean()) if len(clean_returns) else math.nan,
        "return_std": float(clean_returns.std()) if len(clean_returns) else math.nan,
        "lag1_autocorr": float(clean_returns.autocorr(lag=1)) if len(clean_returns) > 2 else math.nan,
        "lag5_autocorr": float(clean_returns.autocorr(lag=5)) if len(clean_returns) > 6 else math.nan,
    }

    try:
        tsa = __import__("statsmodels.tsa.stattools", fromlist=["adfuller"])
        adf_result = tsa.adfuller(clean_returns)
        summary["adf_stat"] = float(adf_result[0])
        summary["adf_pvalue"] = float(adf_result[1])
    except Exception:
        summary["adf_stat"] = None
        summary["adf_pvalue"] = None

    return summary


def save_symbol_features(symbol: str) -> Path:
    _require_module("pandas", "pip install -r requirements.txt")
    features = build_return_features(symbol).dropna().reset_index(drop=True)
    path = processed_data_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(path, index=False)
    return path


def format_diagnostics_report(summary: dict) -> str:
    lines = [
        f"Diagnostics for {summary['symbol']}",
        "-" * (16 + len(summary["symbol"])),
        f"Rows: {summary['rows']}",
        f"Date range: {summary['start_date']} to {summary['end_date']}",
        f"Price column: {summary['price_column']}",
        f"Missing price values: {summary['missing_close_like_values']}",
        f"Missing return values: {summary['missing_return_values']}",
        f"Mean log return: {summary['return_mean']:.6f}",
        f"Std log return: {summary['return_std']:.6f}",
        f"Lag-1 autocorr: {summary['lag1_autocorr']:.6f}",
        f"Lag-5 autocorr: {summary['lag5_autocorr']:.6f}",
    ]
    if summary["adf_pvalue"] is None:
        lines.append("ADF test: unavailable (statsmodels not installed)")
    else:
        lines.append(f"ADF statistic: {summary['adf_stat']:.6f}")
        lines.append(f"ADF p-value: {summary['adf_pvalue']:.6f}")
    return "\n".join(lines)
