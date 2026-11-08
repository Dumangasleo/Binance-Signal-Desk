import numpy as np
import pandas as pd

from .backtest import Signal, first_index
from .orderflow import divergence


def _dir(side: str) -> int:
    return 1 if side == "LONG" else -1


def flow_filter(a, signals: list[Signal]) -> list[Signal]:
    return [s for s in signals if np.isfinite(a.flow_imb[s.idx]) and a.flow_imb[s.idx] * _dir(s.side) > 0]


def donchian_flow(a, n: int = 20) -> list[Signal]:
    p = a.cfg.flow
    out = []
    for s in donchian(a, n):
        d = _dir(s.side)
        imb, br = a.flow_imb[s.idx], a.buy_ratio[s.idx]
        if not (np.isfinite(imb) and np.isfinite(br)):
            continue
        candle_ok = br >= p.breakout_buy_ratio if d > 0 else br <= 1 - p.breakout_buy_ratio
        if imb * d > 0 and candle_ok:
            out.append(Signal(s.idx, s.side, s.sl, s.tps, f"Donchian {n} + flow", 0))
    return out


def flow_divergence(a) -> list[Signal]:
    p = a.cfg.flow
    tp_r = a.cfg.setup.tp_r
    out = []
    prev = 0
    for i in range(first_index(a), a.last_closed):
        div = divergence(a.flow_imb[i], a.price_move_atr[i], p)
        fresh = div != 0 and div != prev
        prev = div
        if not fresh or not np.isfinite(a.atr[i]):
            continue
        side = "LONG" if div > 0 else "SHORT"
        c = a.c[i]
        risk = p.sl_atr * a.atr[i]
        out.append(Signal(i, side, c - div * risk, [c + div * r * risk for r in tp_r], "Flow divergence", 0))
    return out


def donchian(a, n: int = 20, sl_atr: float = 2.0) -> list[Signal]:
    upper = pd.Series(a.h).rolling(n).max().shift(1).to_numpy()
    lower = pd.Series(a.l).rolling(n).min().shift(1).to_numpy()
    tp_r = a.cfg.setup.tp_r
    out = []
    for i in range(max(first_index(a), n + 1), a.last_closed):
        atr = a.atr[i]
        if not np.isfinite(atr) or not np.isfinite(upper[i - 1]):
            continue
        htf = a.htf[i]
        c = a.c[i]
        broke_up = c > upper[i] and a.c[i - 1] <= upper[i - 1]
        broke_down = c < lower[i] and a.c[i - 1] >= lower[i - 1]
        if broke_up and c > a.ema_long[i] and not (np.isfinite(htf) and htf < 0):
            d, side = 1, "LONG"
        elif broke_down and c < a.ema_long[i] and not (np.isfinite(htf) and htf > 0):
            d, side = -1, "SHORT"
        else:
            continue
        risk = sl_atr * atr
        out.append(Signal(i, side, c - d * risk, [c + d * r * risk for r in tp_r], f"Donchian {n}", 0))
    return out
