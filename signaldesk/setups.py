from dataclasses import dataclass, field

import numpy as np

from . import candles as cdl
from .levels import Zone, nearest
from .regime import MIXED, RANGING, TRENDING_DOWN, TRENDING_UP, VOLATILE


@dataclass
class Setup:
    kind: str
    side: str
    index: int
    entry: float
    sl: float
    tps: list
    risk: float
    confidence: int
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def direction(self) -> int:
        return 1 if self.side == "LONG" else -1

    @property
    def tp_half(self) -> float:
        return self.entry + self.direction * 0.5 * self.risk

    @property
    def all_targets(self) -> list:
        return [self.tp_half, *self.tps]


def _levels(side: str, entry: float, raw_risk: float, atr: float, sp):
    risk = min(max(raw_risk, sp.sl_min_atr * atr), sp.sl_max_atr * atr)
    d = 1 if side == "LONG" else -1
    return entry - d * risk, [entry + d * r * risk for r in sp.tp_r], risk


def _confidence(a, i, d, *, fit, trigger, level, volume) -> int:
    pts = 25 * fit
    htf = a.htf[i]
    pts += 20 * max(0.0, d * htf) if np.isfinite(htf) and htf != 0 else 8
    tv = a.trend_v[i]
    pts += 15 * max(0.0, d * tv) if np.isfinite(tv) else 0
    sc = a.score[i]
    pts += 15 * max(0.0, d * sc) / 100 if np.isfinite(sc) else 0
    pts += 15 if trigger == "candle" else 8 if trigger == "momentum" else 0
    pts += 5 if level else 0
    pts += 5 if volume else 0
    return int(min(100, round(pts)))


def _htf_note(a, i, d):
    htf = a.htf[i]
    if not np.isfinite(htf):
        return None, False
    if d * htf > 0:
        return f"{a.htf_tf} trend agrees", False
    if htf == 0:
        return None, False
    return None, True


def _room_warning(a, i, side, entry, risk, zones):
    support, resistance, _ = nearest(zones, entry)
    if side == "LONG" and resistance and resistance.low - entry < risk:
        return f"Resistance {a.fmt(resistance.low)} is closer than TP1 — expect a fight there"
    if side == "SHORT" and support and entry - support.high < risk:
        return f"Support {a.fmt(support.high)} is closer than TP1 — expect a bounce there"
    return None


def trend_pullback(a, i, zones: list[Zone]):
    reg = a.regime[i]
    if reg not in (TRENDING_UP, TRENDING_DOWN):
        return None
    d = 1 if reg == TRENDING_UP else -1
    side = "LONG" if d > 0 else "SHORT"
    htf_note, htf_against = _htf_note(a, i, d)
    if htf_against:
        return None
    atr = a.atr[i]
    band = a.cfg.setup.pullback_band_atr * atr
    lo = max(0, i - 2)
    if d > 0:
        touched = bool((a.l[lo:i + 1] <= a.ema_slow[lo:i + 1] + band).any()) and a.c[i] > a.ema_trend[i]
        momentum = a.c[i] > a.h[i - 1] and a.c[i] > a.o[i]
    else:
        touched = bool((a.h[lo:i + 1] >= a.ema_slow[lo:i + 1] - band).any()) and a.c[i] < a.ema_trend[i]
        momentum = a.c[i] < a.l[i - 1] and a.c[i] < a.o[i]
    if not touched:
        return None
    candle = cdl.has(a.candles, i, d)
    if not (candle or momentum):
        return None
    r = a.rsi[i]
    if (d > 0 and not 40 <= r <= 70) or (d < 0 and not 30 <= r <= 60):
        return None

    entry = a.c[i]
    swing = a.l[max(0, i - 4):i + 1].min() - 0.2 * atr if d > 0 else a.h[max(0, i - 4):i + 1].max() + 0.2 * atr
    sl, tps, risk = _levels(side, entry, abs(entry - swing), atr, a.cfg.setup)
    reasons = [
        f"Regime {reg.lower()} (ADX {a.adx[i]:.0f})",
        f"Pulled back to EMA{a.cfg.ind.ema_slow}, held {'above' if d > 0 else 'below'} EMA{a.cfg.ind.ema_trend}",
        f"Trigger: {candle or ('close above previous high' if d > 0 else 'close below previous low')}",
        f"RSI {r:.0f} — room to run",
    ]
    if htf_note:
        reasons.append(htf_note)
    warnings = [w for w in [_room_warning(a, i, side, entry, risk, zones)] if w]
    conf = _confidence(a, i, d, fit=1.0, trigger="candle" if candle else "momentum", level=False, volume=False)
    return Setup("Trend pullback", side, i, entry, sl, tps, risk, conf, reasons, warnings)


def breakout(a, i, zones: list[Zone], patterns):
    if a.regime[i] == VOLATILE:
        return None
    atr = a.atr[i]
    vol_ratio = a.v[i] / a.vol_sma[i] if a.vol_sma[i] else 0
    strong_volume = vol_ratio >= a.cfg.pattern.breakout_volume
    strong_body = abs(a.c[i] - a.o[i]) >= 0.5 * (a.h[i] - a.l[i])

    candidates = []
    for pt in patterns:
        if pt.confirmed and pt.end == i and pt.direction != 0:
            target = f", target ≈ {a.fmt(pt.target)}" if pt.target else ""
            candidates.append((pt.direction, pt.trigger, f"{pt.name} {pt.note} {a.fmt(pt.trigger)}{target}", True))
    if strong_volume and strong_body:
        for z in zones:
            if z.touches < 3:
                continue
            if a.c[i - 1] <= z.high and a.c[i] > z.high + 0.1 * atr:
                candidates.append((1, z.high, f"Closed above resistance {a.fmt(z.low)}–{a.fmt(z.high)} ({z.touches} touches)", False))
            if a.c[i - 1] >= z.low and a.c[i] < z.low - 0.1 * atr:
                candidates.append((-1, z.low, f"Closed below support {a.fmt(z.low)}–{a.fmt(z.high)} ({z.touches} touches)", False))
    if not candidates:
        return None

    candidates.sort(key=lambda x: x[3], reverse=True)
    d, level, why, is_pattern = candidates[0]
    htf_note, htf_against = _htf_note(a, i, d)
    if htf_against:
        return None
    side = "LONG" if d > 0 else "SHORT"
    entry = a.c[i]
    raw_risk = entry - (level - 0.5 * atr) if d > 0 else (level + 0.5 * atr) - entry
    sl, tps, risk = _levels(side, entry, raw_risk, atr, a.cfg.setup)
    reasons = [why]
    if strong_volume:
        reasons.append(f"Volume {vol_ratio:.1f}× average")
    if htf_note:
        reasons.append(htf_note)
    warnings = []
    if not strong_volume:
        warnings.append("Breakout volume is weak — higher chance of a fake-out")
    if abs(entry - level) > 1.5 * atr:
        warnings.append("Price already ran far from the breakout level — wait for a retest")
    room = _room_warning(a, i, side, entry, risk, zones)
    if room:
        warnings.append(room)
    tv = a.trend_v[i]
    with_trend = a.regime[i] in (RANGING, MIXED) or (np.isfinite(tv) and d * tv > 0)
    if not with_trend:
        warnings.append("Breakout is against the trend — counter-trend trades fail more often")
    conf = _confidence(a, i, d, fit=1.0 if with_trend else 0.4, trigger="momentum" if strong_body else None,
                       level=True, volume=strong_volume)
    return Setup("Breakout", side, i, entry, sl, tps, risk, conf, reasons, warnings)


def range_reversal(a, i, zones: list[Zone]):
    if a.regime[i] != RANGING:
        return None
    atr = a.atr[i]
    for d in (1, -1):
        candle = cdl.has(a.candles, i, d)
        if not candle:
            continue
        r = a.rsi[i]
        if (d > 0 and r >= 45) or (d < 0 and r <= 55):
            continue
        for z in zones:
            if d > 0:
                hit = z.low - 0.5 * atr <= a.l[i] <= z.high + 0.1 * atr and a.c[i] >= z.mid
            else:
                hit = z.low - 0.1 * atr <= a.h[i] <= z.high + 0.5 * atr and a.c[i] <= z.mid
            if not hit:
                continue
            side = "LONG" if d > 0 else "SHORT"
            entry = a.c[i]
            raw_risk = entry - (z.low - 0.4 * atr) if d > 0 else (z.high + 0.4 * atr) - entry
            sl, tps, risk = _levels(side, entry, raw_risk, atr, a.cfg.setup)
            label = "support" if d > 0 else "resistance"
            reasons = [
                f"Regime ranging (ADX {a.adx[i]:.0f})",
                f"Rejected {label} {a.fmt(z.low)}–{a.fmt(z.high)} ({z.touches} touches)",
                f"Trigger: {candle}",
                f"RSI {r:.0f} — {'oversold side' if d > 0 else 'overbought side'} of the range",
            ]
            others = [x for x in zones if x is not z]
            support, resistance, _ = nearest(others, entry)
            opposite = resistance if d > 0 else support
            warnings = []
            if opposite:
                edge = opposite.low if d > 0 else opposite.high
                reasons.append(f"Range {'top' if d > 0 else 'bottom'} ≈ {a.fmt(edge)}")
                if (d > 0 and tps[1] > edge) or (d < 0 and tps[1] < edge):
                    warnings.append(f"TP2/TP3 are beyond the range edge — consider taking profit near {a.fmt(edge)}")
            conf = _confidence(a, i, d, fit=1.0, trigger="candle", level=True, volume=False)
            return Setup("Range reversal", side, i, entry, sl, tps, risk, conf, reasons, warnings)
    return None


def tradeable(s: Setup, max_stop_pct: float) -> bool:
    return s.risk / s.entry * 100 <= max_stop_pct and min(s.all_targets) > 0


def find(a, i, zones, patterns) -> list[Setup]:
    if i < 5 or not np.isfinite(a.atr[i]) or not np.isfinite(a.score[i]):
        return []
    cap = a.cfg.setup.max_stop_pct.get(a.cfg.timeframe, 30.0)
    candidates = (trend_pullback(a, i, zones), breakout(a, i, zones, patterns), range_reversal(a, i, zones))
    found = [s for s in candidates if s and tradeable(s, cap)]
    return sorted(found, key=lambda s: s.confidence, reverse=True)
