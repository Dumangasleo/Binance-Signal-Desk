from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PatternParams


@dataclass(frozen=True)
class Pivot:
    idx: int
    price: float
    kind: str
    confirmed: int


@dataclass
class Zone:
    low: float
    high: float
    touches: int
    last_idx: int

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2


class PivotBook:
    def __init__(self, df: pd.DataFrame, n: int):
        h = df["high"].to_numpy()
        l = df["low"].to_numpy()
        win = 2 * n + 1
        hmax = pd.Series(h).rolling(win, center=True).max().to_numpy()
        lmin = pd.Series(l).rolling(win, center=True).min().to_numpy()
        pivots = []
        for i in range(n, len(h) - n):
            if h[i] == hmax[i] and h[i] > h[i - n:i].max():
                pivots.append(Pivot(i, float(h[i]), "H", i + n))
            if l[i] == lmin[i] and l[i] < l[i - n:i].min():
                pivots.append(Pivot(i, float(l[i]), "L", i + n))
        self.pivots = pivots
        self._confirmed = [p.confirmed for p in pivots]

    def upto(self, i: int, lookback: int) -> list[Pivot]:
        end = bisect_right(self._confirmed, i)
        start_idx = i - lookback
        return [p for p in self.pivots[:end] if p.idx >= start_idx]


def zigzag(pivots: list[Pivot]) -> list[Pivot]:
    out: list[Pivot] = []
    for p in sorted(pivots, key=lambda x: (x.idx, x.kind)):
        if out and out[-1].kind == p.kind:
            better = p.price > out[-1].price if p.kind == "H" else p.price < out[-1].price
            if better:
                out[-1] = p
            continue
        out.append(p)
    return out


def build_zones(pivots: list[Pivot], atr: float, p: PatternParams) -> list[Zone]:
    if not pivots or not np.isfinite(atr):
        return []
    tol = atr * p.zone_tol_atr
    clusters: list[list[Pivot]] = []
    for pv in sorted(pivots, key=lambda x: x.price):
        if clusters and pv.price - np.mean([x.price for x in clusters[-1]]) <= tol:
            clusters[-1].append(pv)
        else:
            clusters.append([pv])
    zones = []
    pad = 0.1 * atr
    for cl in clusters:
        if len(cl) < p.zone_min_touches:
            continue
        prices = [x.price for x in cl]
        zones.append(Zone(min(prices) - pad, max(prices) + pad, len(cl), max(x.idx for x in cl)))
    return zones


def nearest(zones: list[Zone], price: float):
    below = sorted([z for z in zones if z.high < price], key=lambda z: price - z.high)
    above = sorted([z for z in zones if z.low > price], key=lambda z: z.low - price)
    inside = [z for z in zones if z.low <= price <= z.high]
    return (below[0] if below else None), (above[0] if above else None), (inside[0] if inside else None)
