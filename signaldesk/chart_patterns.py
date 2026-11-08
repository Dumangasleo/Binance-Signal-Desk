from dataclasses import dataclass, field

import numpy as np

from .config import PatternParams
from .levels import Pivot, PivotBook, zigzag


@dataclass
class Pattern:
    name: str
    direction: int
    status: str
    trigger: float
    target: float | None
    start: int
    end: int
    note: str = ""
    lines: list = field(default_factory=list)
    alt_trigger: float | None = None

    @property
    def confirmed(self) -> bool:
        return self.status == "confirmed"


def _first_break(c, start, i, level_at, direction):
    for j in range(start + 1, i + 1):
        lv = level_at(j)
        if (direction > 0 and c[j] > lv) or (direction < 0 and c[j] < lv):
            return j
    return None


def _status(b, i, fresh):
    if b is None:
        return "forming", i
    if i - b <= fresh:
        return "confirmed", b
    return None, None


def _double(zz: list[Pivot], c, i, atr, p: PatternParams, kind: str):
    peaks = [k for k, pv in enumerate(zz) if pv.kind == kind]
    if len(peaks) < 2:
        return None
    k1, k2 = peaks[-2], peaks[-1]
    a, b = zz[k1], zz[k2]
    between = [pv for pv in zz[k1 + 1:k2] if pv.kind != kind]
    if not between or b.idx - a.idx < 2 * p.pivot_bars:
        return None
    is_top = kind == "H"
    neck_pv = min(between, key=lambda x: x.price) if is_top else max(between, key=lambda x: x.price)
    extreme = max(a.price, b.price) if is_top else min(a.price, b.price)
    depth = abs(extreme - neck_pv.price)
    if abs(a.price - b.price) > p.equal_tol_atr * atr or depth < 1.5 * atr:
        return None
    for j in range(b.idx + 1, i + 1):
        if (is_top and c[j] > extreme + 0.2 * atr) or (not is_top and c[j] < extreme - 0.2 * atr):
            return None
    neck = neck_pv.price
    direction = -1 if is_top else 1
    brk = _first_break(c, b.idx, i, lambda j: neck, direction)
    status, end = _status(brk, i, p.fresh_bars)
    if status is None:
        return None
    return Pattern(
        name="Double top" if is_top else "Double bottom",
        direction=direction,
        status=status,
        trigger=neck,
        target=neck + direction * depth,
        start=a.idx,
        end=end,
        note=f"neckline {'break' if status == 'confirmed' else 'trigger'} at",
        lines=[(a.idx, a.price, b.idx, b.price), (neck_pv.idx, neck, i, neck)],
    )


def _head_shoulders(zz: list[Pivot], c, i, atr, p: PatternParams, kind: str):
    peaks = [k for k, pv in enumerate(zz) if pv.kind == kind]
    if len(peaks) < 3:
        return None
    kl, kh, kr = peaks[-3], peaks[-2], peaks[-1]
    ls, hd, rs = zz[kl], zz[kh], zz[kr]
    is_top = kind == "H"
    pick = min if is_top else max
    t1s = [pv for pv in zz[kl + 1:kh] if pv.kind != kind]
    t2s = [pv for pv in zz[kh + 1:kr] if pv.kind != kind]
    if not t1s or not t2s:
        return None
    t1 = pick(t1s, key=lambda x: x.price)
    t2 = pick(t2s, key=lambda x: x.price)
    prominence = hd.price - max(ls.price, rs.price) if is_top else min(ls.price, rs.price) - hd.price
    if prominence < 0.5 * atr:
        return None
    if abs(ls.price - rs.price) > 1.0 * atr:
        return None
    slope = (t2.price - t1.price) / (t2.idx - t1.idx)
    neck_at = lambda j: t1.price + slope * (j - t1.idx)
    for j in range(rs.idx + 1, i + 1):
        if (is_top and c[j] > hd.price) or (not is_top and c[j] < hd.price):
            return None
    direction = -1 if is_top else 1
    brk = _first_break(c, rs.idx, i, neck_at, direction)
    status, end = _status(brk, i, p.fresh_bars)
    if status is None:
        return None
    height = abs(hd.price - neck_at(hd.idx))
    level = neck_at(end)
    return Pattern(
        name="Head & shoulders" if is_top else "Inverse head & shoulders",
        direction=direction,
        status=status,
        trigger=level,
        target=level + direction * height,
        start=ls.idx,
        end=end,
        note=f"neckline {'break' if status == 'confirmed' else 'trigger'} at",
        lines=[(ls.idx, ls.price, hd.idx, hd.price), (hd.idx, hd.price, rs.idx, rs.price), (t1.idx, t1.price, i, neck_at(i))],
    )


def _fit(points: list[Pivot]):
    x = np.array([pv.idx for pv in points], dtype=float)
    y = np.array([pv.price for pv in points], dtype=float)
    m, b = np.polyfit(x, y, 1)
    resid = float(np.abs(y - (m * x + b)).max())
    return m, b, resid


def _triangle(zz: list[Pivot], c, i, atr, p: PatternParams):
    highs = [pv for pv in zz if pv.kind == "H"][-3:]
    lows = [pv for pv in zz if pv.kind == "L"][-3:]
    if len(highs) < 2 or len(lows) < 2 or len(highs) + len(lows) < 5:
        return None
    start = min(highs[0].idx, lows[0].idx)
    if i - start < 20:
        return None
    mh, bh, rh = _fit(highs)
    ml, bl, rl = _fit(lows)
    if max(rh, rl) > 0.5 * atr:
        return None
    upper = lambda j: mh * j + bh
    lower = lambda j: ml * j + bl
    width0 = upper(start) - lower(start)
    if width0 <= 0 or upper(i) - lower(i) <= 0:
        return None

    sh, sl, flat = mh * 10 / atr, ml * 10 / atr, p.flat_slope_atr
    if abs(sh) <= flat and sl > flat:
        name, bias = "Ascending triangle", 1
    elif abs(sl) <= flat and sh < -flat:
        name, bias = "Descending triangle", -1
    elif sh < -flat and sl > flat:
        name, bias = "Symmetrical triangle", 0
    elif sh > flat and sl > flat and sl > sh * 1.1:
        name, bias = "Rising wedge", -1
    elif sh < -flat and sl < -flat and sh < sl * 1.1:
        name, bias = "Falling wedge", 1
    elif abs(sh) <= flat and abs(sl) <= flat:
        name, bias = "Range / rectangle", 0
    else:
        return None

    last_pivot = max(highs[-1].idx, lows[-1].idx)
    brk, side = None, 0
    for j in range(last_pivot + 1, i + 1):
        if c[j] > upper(j) + 0.1 * atr:
            brk, side = j, 1
            break
        if c[j] < lower(j) - 0.1 * atr:
            brk, side = j, -1
            break
    check_to = brk if brk is not None else i + 1
    window = range(start, check_to)
    outside = sum(1 for j in window if c[j] > upper(j) + 0.3 * atr or c[j] < lower(j) - 0.3 * atr)
    if window and outside / len(window) > 0.1:
        return None
    status, end = _status(brk, i, p.fresh_bars)
    if status is None:
        return None

    lines = [(highs[0].idx, upper(highs[0].idx), i, upper(i)), (lows[0].idx, lower(lows[0].idx), i, lower(i))]
    if status == "confirmed":
        level = upper(end) if side > 0 else lower(end)
        return Pattern(name, side, status, level, level + side * width0, start, end,
                       f"{'breakout above' if side > 0 else 'breakdown below'}", lines)
    if bias == 0:
        return Pattern(name, 0, "forming", upper(i), None, start, i, "watch breakout above", lines, alt_trigger=lower(i))
    trig = upper(i) if bias > 0 else lower(i)
    note = "watch breakout above" if bias > 0 else "watch breakdown below"
    return Pattern(name, bias, "forming", trig, None, start, i, note, lines)


def _flag_at(h, l, c, i, atr, p: PatternParams, direction: int):
    for m in range(5, 21):
        cs = i - m + 1
        pe = cs - 1
        ps = pe - 11
        if ps < 0:
            return None
        seg_h, seg_l = h[ps:pe + 1], l[ps:pe + 1]
        lo_k, hi_k = int(seg_l.argmin()), int(seg_h.argmax())
        if direction > 0 and not (lo_k < hi_k and hi_k >= len(seg_h) - 4):
            continue
        if direction < 0 and not (hi_k < lo_k and lo_k >= len(seg_l) - 4):
            continue
        pole = seg_h[hi_k] - seg_l[lo_k]
        if pole < p.flag_pole_atr * atr:
            continue
        cons_h, cons_l = h[cs:i].max(), l[cs:i].min()
        if cons_h - cons_l > 0.5 * pole:
            continue
        if direction > 0:
            top = seg_h[hi_k]
            if cons_l < top - 0.5 * pole or cons_h > top + 0.2 * atr:
                continue
            level = cons_h
            broke = c[i] > cons_h
            inside = cons_l <= c[i] <= cons_h
        else:
            bottom = seg_l[lo_k]
            if cons_h > bottom + 0.5 * pole or cons_l < bottom - 0.2 * atr:
                continue
            level = cons_l
            broke = c[i] < cons_l
            inside = cons_l <= c[i] <= cons_h
        if not (broke or inside):
            continue
        name = "Bull flag" if direction > 0 else "Bear flag"
        lines = [
            (ps + lo_k, seg_l[lo_k], ps + hi_k, seg_h[hi_k]) if direction > 0 else (ps + hi_k, seg_h[hi_k], ps + lo_k, seg_l[lo_k]),
            (cs, cons_h, i, cons_h),
            (cs, cons_l, i, cons_l),
        ]
        if broke:
            return Pattern(name, direction, "confirmed", level, level + direction * pole, ps, i,
                           "breakout above" if direction > 0 else "breakdown below", lines)
        return Pattern(name, direction, "forming", level, level + direction * pole, ps, i,
                       "watch breakout above" if direction > 0 else "watch breakdown below", lines)
    return None


def detect_all(book: PivotBook, h, l, c, atr_arr, i: int, p: PatternParams, include_recent: bool = False) -> list[Pattern]:
    atr = atr_arr[i]
    if not np.isfinite(atr) or atr <= 0:
        return []
    zz = zigzag(book.upto(i, p.pattern_lookback))
    out = []
    for kind in ("H", "L"):
        for fn in (_double, _head_shoulders):
            r = fn(zz, c, i, atr, p, kind)
            if r:
                out.append(r)
    r = _triangle(zz, c, i, atr, p)
    if r:
        out.append(r)
    for direction in (1, -1):
        lags = range(p.fresh_bars + 1) if include_recent else range(1)
        for k in lags:
            j = i - k
            if j < 0 or not np.isfinite(atr_arr[j]):
                continue
            r = _flag_at(h, l, c, j, atr_arr[j], p, direction)
            if r and (k == 0 or r.confirmed):
                out.append(r)
                break
    return out
