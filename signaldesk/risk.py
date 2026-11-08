import math
from dataclasses import dataclass

from .config import RiskParams


def liq_price(side: str, entry: float, lev: float, mmr: float) -> float:
    if side == "LONG":
        return entry * (1 - 1 / lev) / (1 - mmr)
    return entry * (1 + 1 / lev) / (1 + mmr)


def max_safe_leverage(side: str, sl_dist: float, mmr: float, buffer: float, cap: int) -> int:
    d = sl_dist * buffer
    inv = 1 - (1 - d) * (1 - mmr) if side == "LONG" else (1 + d) * (1 + mmr) - 1
    lev = 1 / inv if inv > 0 else cap
    return int(max(1, min(cap, math.floor(lev))))


def snap_down(x: float, steps) -> int:
    best = 0
    for s in steps:
        if s <= x + 1e-9:
            best = s
    return best


def pnl(side: str, entry: float, exit_: float, notional: float, fee: float) -> float:
    qty = notional / entry
    gross = (exit_ - entry) * qty if side == "LONG" else (entry - exit_) * qty
    fees = fee * (notional + exit_ * qty)
    return gross - fees


@dataclass
class Scenario:
    lev: int
    margin: float
    notional: float
    liq: float
    liq_dist: float
    sl_dist: float
    liq_before_sl: bool
    tight: bool
    at_sl: float
    at_tps: list
    fees_round_trip: float
    sl_pct_balance: float

    def roe(self, value: float) -> float:
        return value / self.margin * 100 if self.margin else float("nan")


def scenario(side: str, entry: float, sl: float, tps: list, lev: int, margin: float, rp: RiskParams) -> Scenario:
    mmr = rp.mmr_pct / 100
    fee = rp.taker_fee_pct / 100
    notional = margin * lev
    liq = liq_price(side, entry, lev, mmr)
    sl_dist = abs(entry - sl) / entry
    liq_dist = (entry - liq) / entry if side == "LONG" else (liq - entry) / entry
    liq_before_sl = liq_dist <= sl_dist
    at_sl = -margin if liq_before_sl else pnl(side, entry, sl, notional, fee)
    return Scenario(
        lev=lev,
        margin=margin,
        notional=notional,
        liq=liq,
        liq_dist=liq_dist,
        sl_dist=sl_dist,
        liq_before_sl=liq_before_sl,
        tight=not liq_before_sl and liq_dist < sl_dist * rp.liq_buffer,
        at_sl=at_sl,
        at_tps=[pnl(side, entry, tp, notional, fee) for tp in tps],
        fees_round_trip=fee * notional * 2,
        sl_pct_balance=-at_sl / rp.balance * 100 if rp.balance else float("nan"),
    )


@dataclass
class Suggestion:
    max_safe: int
    strength: float
    risk_amount: float
    risk_notional: float
    risk_cap: float
    leverage: int
    limited_by: str


def strength_factor(confidence: int, has_setup: bool, rp: RiskParams) -> float:
    if not has_setup:
        return rp.no_setup_factor
    for min_conf, factor in rp.strength:
        if confidence >= min_conf:
            return factor
    return rp.no_setup_factor


def suggest(side: str, entry: float, sl: float, confidence: int, has_setup: bool, rp: RiskParams) -> Suggestion:
    sl_dist = abs(entry - sl) / entry
    fee = rp.taker_fee_pct / 100
    max_safe = max_safe_leverage(side, sl_dist, rp.mmr_pct / 100, rp.liq_buffer, 125)
    strength = strength_factor(confidence, has_setup, rp)
    risk_amount = rp.balance * rp.risk_pct / 100 * strength
    risk_notional = risk_amount / (sl_dist + 2 * fee)
    risk_cap = risk_notional / rp.margin if rp.margin > 0 else 0.0
    limits = {"your risk rule": risk_cap, "liquidation safety": max_safe, "your max leverage": rp.max_leverage}
    limited_by = min(limits, key=limits.get)
    return Suggestion(
        max_safe=max_safe,
        strength=strength,
        risk_amount=risk_amount,
        risk_notional=risk_notional,
        risk_cap=risk_cap,
        leverage=snap_down(min(limits.values()), rp.nice_leverages),
        limited_by=limited_by,
    )
