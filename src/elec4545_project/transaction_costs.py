from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from elec4545_project.market_data import scope_symbols


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_COST_MODELS = ("simple-bps", "futu-fixed", "futu-tiered")


@dataclass
class FeeEstimate:
    symbol: str
    market: str
    currency: str
    direction: str
    cost_model: str
    trade_notional: float
    shares: float
    estimated_fee_local: float
    fee_drag: float
    components: dict[str, float]


def normalize_cost_model(cost_model: str | None) -> str:
    normalized = (cost_model or "futu-fixed").strip().lower()
    aliases = {
        "bps": "simple-bps",
        "simple": "simple-bps",
        "simple_bps": "simple-bps",
        "fixed": "futu-fixed",
        "futu_fixed": "futu-fixed",
        "tiered": "futu-tiered",
        "futu_tiered": "futu-tiered",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in VALID_COST_MODELS:
        raise ValueError(f"cost_model must be one of: {', '.join(VALID_COST_MODELS)}")
    return normalized


def cost_model_slug(cost_model: str | None) -> str:
    return normalize_cost_model(cost_model).replace("-", "")


def cost_model_label(cost_model: str | None) -> str:
    model = normalize_cost_model(cost_model)
    if model == "simple-bps":
        return "simple bps cost"
    if model == "futu-fixed":
        return "Futu realistic fee model (fixed platform fee)"
    return "Futu realistic fee model (tiered platform fee)"


def fee_drag_convention(cost_model: str | None) -> str:
    model = normalize_cost_model(cost_model)
    if model == "simple-bps":
        return "transaction_cost = absolute weight change * transaction_cost_bps / 10000."
    return (
        "Fees are estimated in each asset's local currency from trade notional and shares, "
        "then mapped to return drag as estimated_fee_local / initial_capital."
    )


def fee_model_limitations(cost_model: str | None, mixed_markets: bool = False) -> list[str]:
    model = normalize_cost_model(cost_model)
    if model == "simple-bps":
        return ["simple-bps is the legacy proportional turnover model and does not include minimum or fixed fees."]

    limitations = [
        "This is a Futu fee approximation based on the JSON fee tables, not a full broker cash-ledger backtest.",
        "HK stamp duty is applied conservatively to all HK sell trades because the backtest cannot reliably classify ETF versus stock for every symbol.",
        "Tiered mode uses a per-run monthly approximation: HK tiers use monthly order count and U.S. tiers use monthly cumulative shares.",
    ]
    if mixed_markets:
        limitations.append(
            "Mixed HK/US portfolios use local-currency fee approximation and do not maintain a true FX cash ledger."
        )
    return limitations


@lru_cache(maxsize=1)
def load_fee_tables() -> dict[str, dict[str, Any]]:
    hk_path = PROJECT_ROOT / "transaction_costs" / "HK" / "收费标准.json"
    us_path = PROJECT_ROOT / "transaction_costs" / "US" / "收费标准.json"
    with hk_path.open("r", encoding="utf-8-sig") as handle:
        hk_rules = json.load(handle)
    with us_path.open("r", encoding="utf-8-sig") as handle:
        us_rules = json.load(handle)
    return {"HK": hk_rules, "US": us_rules}


@lru_cache(maxsize=1)
def _scope_market_map() -> dict[str, str]:
    return {item["symbol"]: item.get("market", "") for item in scope_symbols()}


def market_for_symbol(symbol: str) -> str:
    raw_market = _scope_market_map().get(symbol, "")
    text = raw_market.lower()
    if symbol.upper().endswith(".HK") or "hong" in text or text in {"hk", "hkg"}:
        return "HK"
    if "united states" in text or "us" == text or "usa" == text:
        return "US"
    return "HK" if symbol.upper().endswith(".HK") else "US"


def currency_for_market(market: str) -> str:
    return "HKD" if market == "HK" else "USD"


def _month_key(date_value: Any) -> str:
    if hasattr(date_value, "strftime"):
        return date_value.strftime("%Y-%m")
    return str(date_value)[:7]


def _cap_with_min(raw: float, minimum: float, maximum: float | None = None, min_overrides_max: bool = False) -> float:
    if raw < minimum:
        return float(minimum)
    if maximum is not None:
        if min_overrides_max and minimum > maximum:
            return float(minimum)
        return float(min(raw, maximum))
    return float(raw)


def _tier_by_order(tiers: list[dict[str, Any]], order_number: int) -> dict[str, Any]:
    for tier in tiers:
        upper = tier.get("to_order")
        if order_number >= int(tier["from_order"]) and (upper is None or order_number <= int(upper)):
            return tier
    return tiers[-1]


def _tier_by_shares(tiers: list[dict[str, Any]], cumulative_shares: float) -> dict[str, Any]:
    shares = max(1, int(math.ceil(cumulative_shares)))
    for tier in tiers:
        upper = tier.get("to_shares")
        if shares >= int(tier["from_shares"]) and (upper is None or shares <= int(upper)):
            return tier
    return tiers[-1]


class TransactionCostCalculator:
    def __init__(
        self,
        cost_model: str = "futu-fixed",
        transaction_cost_bps: float = 0.0,
        initial_capital: float = 1_000_000.0,
    ) -> None:
        self.cost_model = normalize_cost_model(cost_model)
        self.transaction_cost_bps = float(transaction_cost_bps)
        self.initial_capital = float(initial_capital)
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        self.fee_tables = None if self.cost_model == "simple-bps" else load_fee_tables()
        self.monthly_hk_order_counts: dict[str, int] = {}
        self.monthly_us_share_counts: dict[str, float] = {}

    def estimate(
        self,
        symbol: str,
        date_value: Any,
        direction: str,
        trade_notional: float,
        price: float | None = None,
        shares: float | None = None,
    ) -> FeeEstimate:
        notional = abs(float(trade_notional))
        direction = (direction or "").lower()
        market = market_for_symbol(symbol)
        currency = currency_for_market(market)
        clean_price = float(price) if price is not None and not math.isnan(float(price)) else 0.0
        clean_shares = abs(float(shares)) if shares is not None else 0.0
        if clean_shares <= 0.0 and clean_price > 0.0:
            clean_shares = notional / clean_price

        if notional <= 0.0 or direction not in {"buy", "sell"}:
            return FeeEstimate(
                symbol=symbol,
                market=market,
                currency=currency,
                direction=direction or "none",
                cost_model=self.cost_model,
                trade_notional=0.0,
                shares=0.0,
                estimated_fee_local=0.0,
                fee_drag=0.0,
                components={},
            )

        if self.cost_model == "simple-bps":
            fee = notional * self.transaction_cost_bps / 10000.0
            return self._result(symbol, market, currency, direction, notional, clean_shares, {"simple_bps": fee})

        if market == "HK":
            components = self._estimate_hk(date_value=date_value, direction=direction, notional=notional)
        else:
            components = self._estimate_us(
                date_value=date_value,
                direction=direction,
                notional=notional,
                shares=clean_shares,
            )
        return self._result(symbol, market, currency, direction, notional, clean_shares, components)

    def _result(
        self,
        symbol: str,
        market: str,
        currency: str,
        direction: str,
        notional: float,
        shares: float,
        components: dict[str, float],
    ) -> FeeEstimate:
        fee = float(sum(components.values()))
        return FeeEstimate(
            symbol=symbol,
            market=market,
            currency=currency,
            direction=direction,
            cost_model=self.cost_model,
            trade_notional=float(notional),
            shares=float(shares),
            estimated_fee_local=fee,
            fee_drag=fee / self.initial_capital,
            components={key: float(value) for key, value in components.items()},
        )

    def _estimate_hk(self, date_value: Any, direction: str, notional: float) -> dict[str, float]:
        if self.fee_tables is None:
            raise RuntimeError("Futu HK fee tables are unavailable for the selected cost model.")
        rules = self.fee_tables["HK"]["stock_etf_warrant_cbbc"]
        commission_rule = rules["commission"]
        trading_fee_rule = rules["trading_fee"]
        sfc_rule = rules["sfc_transaction_levy"]
        afrc_rule = rules["afrc_transaction_levy"]
        settlement_rule = rules["settlement_fee"]
        stamp_rule = rules["stamp_duty"]

        if self.cost_model == "futu-tiered":
            month = _month_key(date_value)
            order_number = self.monthly_hk_order_counts.get(month, 0) + 1
            self.monthly_hk_order_counts[month] = order_number
            platform_fee = float(_tier_by_order(rules["platform_fee_tiered"], order_number)["amount"])
        else:
            platform_fee = float(rules["platform_fee_fixed"]["amount"])

        stamp_duty = 0.0
        if direction == "sell":
            stamp_duty = float(max(1, math.ceil(notional * float(stamp_rule["rate"]))))

        return {
            "commission": max(notional * float(commission_rule["rate"]), float(commission_rule["min"])),
            "platform_fee": platform_fee,
            "settlement_fee": notional * float(settlement_rule["rate"]),
            "trading_fee": max(notional * float(trading_fee_rule["rate"]), float(trading_fee_rule["min"])),
            "sfc_transaction_levy": max(notional * float(sfc_rule["rate"]), float(sfc_rule["min"])),
            "afrc_transaction_levy": notional * float(afrc_rule["rate"]),
            "stamp_duty": stamp_duty,
        }

    def _estimate_us(self, date_value: Any, direction: str, notional: float, shares: float) -> dict[str, float]:
        if self.fee_tables is None:
            raise RuntimeError("Futu US fee tables are unavailable for the selected cost model.")
        rules = self.fee_tables["US"]["stock_etf"]
        commission_rule = rules["commission"]
        platform_fixed_rule = rules["platform_fee_fixed"]
        settlement_rule = rules["settlement_fee"]
        sec_rule = rules["sec_fee"]
        taf_rule = rules["trading_activity_fee"]
        cat_rule = rules["cat_fee"]

        commission = _cap_with_min(
            raw=shares * float(commission_rule["amount_per_share"]),
            minimum=float(commission_rule["min"]),
            maximum=notional * float(commission_rule["max_rate_of_trade_value"]),
            min_overrides_max=bool(commission_rule.get("min_overrides_max")),
        )

        if self.cost_model == "futu-tiered":
            month = _month_key(date_value)
            cumulative_shares = self.monthly_us_share_counts.get(month, 0.0) + shares
            self.monthly_us_share_counts[month] = cumulative_shares
            tier = _tier_by_shares(rules["platform_fee_tiered"], cumulative_shares)
            platform_fee = max(shares * float(tier["amount_per_share"]), 1.0)
        else:
            platform_fee = _cap_with_min(
                raw=shares * float(platform_fixed_rule["amount_per_share"]),
                minimum=float(platform_fixed_rule["min"]),
                maximum=notional * float(platform_fixed_rule["max_rate_of_trade_value"]),
                min_overrides_max=bool(platform_fixed_rule.get("min_overrides_max")),
            )

        sec_fee = 0.0
        trading_activity_fee = 0.0
        if direction == "sell":
            sec_fee = max(notional * float(sec_rule["rate"]), float(sec_rule["min"]))
            trading_activity_fee = min(
                max(shares * float(taf_rule["amount_per_share"]), float(taf_rule["min"])),
                float(taf_rule["max"]),
            )

        return {
            "commission": commission,
            "platform_fee": platform_fee,
            "settlement_fee": shares * float(settlement_rule["amount_per_share"]),
            "sec_fee": sec_fee,
            "trading_activity_fee": trading_activity_fee,
            "cat_fee": shares * float(cat_rule["nms_amount_per_share"]),
        }
