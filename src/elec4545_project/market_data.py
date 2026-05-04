from __future__ import annotations

from pathlib import Path
from typing import Iterable

from elec4545_project.project_setup import load_scope


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _require_module(module_name: str, install_hint: str):
    try:
        return __import__(module_name)
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(f"Missing dependency '{module_name}'. Install with: {install_hint}") from exc


def scope_symbols() -> list[dict]:
    scope = load_scope()
    return list(scope["asset_universe"]["symbols"])


def primary_symbol() -> str:
    scope = load_scope()
    return scope["asset_universe"]["primary_symbol"]


def symbol_to_filename(symbol: str) -> str:
    safe_symbol = symbol.replace(".", "_")
    suffix = load_scope()["data_contract"]["raw_file_suffix"]
    return f"{safe_symbol}{suffix}"


def raw_data_path(symbol: str) -> Path:
    raw_dir = PROJECT_ROOT / load_scope()["data_contract"]["raw_dir"]
    return raw_dir / symbol_to_filename(symbol)


def processed_data_path(symbol: str) -> Path:
    processed_dir = PROJECT_ROOT / load_scope()["data_contract"]["processed_dir"]
    safe_symbol = symbol.replace(".", "_")
    return processed_dir / f"{safe_symbol}_features.csv"


def download_symbol_history(
    symbol: str,
    period: str = "5y",
    interval: str = "1d",
    overwrite: bool = False,
) -> Path:
    yf = _require_module("yfinance", "pip install -r requirements.txt")
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = raw_data_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        return path

    data = yf.download(symbol, period=period, interval=interval, auto_adjust=False, progress=False)
    if data.empty:
        raise RuntimeError(f"No data downloaded for symbol '{symbol}'.")

    if getattr(data.columns, "nlevels", 1) > 1:
        flattened = []
        for first, second in data.columns.to_flat_index():
            if first in ("Date", "Datetime"):
                flattened.append("Date")
            elif isinstance(first, str) and first:
                flattened.append(first)
            else:
                flattened.append(second)
        data.columns = flattened

    data = data.reset_index()
    if "index" in data.columns and "Date" not in data.columns:
        data = data.rename(columns={"index": "Date"})

    ordered_columns = ["Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"]
    existing_columns = [column for column in ordered_columns if column in data.columns]
    other_columns = [column for column in data.columns if column not in existing_columns]
    data = data[existing_columns + other_columns]

    for column in data.columns:
        if column != "Date":
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data.to_csv(path, index=False)
    return path


def download_watchlist(
    symbols: Iterable[str] | None = None,
    period: str = "5y",
    interval: str = "1d",
    overwrite: bool = False,
) -> list[Path]:
    if symbols is None:
        symbols = [item["symbol"] for item in scope_symbols()]
    return [
        download_symbol_history(symbol=symbol, period=period, interval=interval, overwrite=overwrite)
        for symbol in symbols
    ]


def load_market_csv(symbol: str):
    pd = _require_module("pandas", "pip install -r requirements.txt")
    path = raw_data_path(symbol)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"CSV for {symbol} must contain a Date column.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["Date"].notna()].copy()

    for column in df.columns:
        if column != "Date":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.sort_values("Date").reset_index(drop=True)
    return df


def resolve_price_column(df) -> str:
    price_priority = load_scope()["forecast_target"]["price_field_priority"]
    for column in price_priority:
        if column in df.columns:
            return column
    raise ValueError(f"None of the configured price columns were found: {price_priority}")
