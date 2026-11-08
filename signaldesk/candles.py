import numpy as np
import pandas as pd

PATTERNS = {
    "bull_engulfing": ("Bullish engulfing", 1),
    "bear_engulfing": ("Bearish engulfing", -1),
    "hammer": ("Hammer / bullish pin bar", 1),
    "shooting_star": ("Shooting star / bearish pin bar", -1),
    "morning_star": ("Morning star", 1),
    "evening_star": ("Evening star", -1),
    "doji": ("Doji (indecision)", 0),
}
BULLISH = [k for k, (_, d) in PATTERNS.items() if d > 0]
BEARISH = [k for k, (_, d) in PATTERNS.items() if d < 0]


def detect(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, atr = df["open"], df["high"], df["low"], df["close"], df["atr"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    green = c > o
    red = c < o
    po, pc, pbody = o.shift(1), c.shift(1), body.shift(1)
    o2, c2, b2 = o.shift(2), c.shift(2), body.shift(2)
    sized = rng >= 0.5 * atr
    small_body = body / rng <= 0.4

    out = pd.DataFrame(index=df.index)
    out["bull_engulfing"] = green & (pc < po) & (c >= po) & (o <= pc) & (body > pbody) & sized
    out["bear_engulfing"] = red & (pc > po) & (c <= po) & (o >= pc) & (body > pbody) & sized
    out["hammer"] = (lower >= 2 * body) & (upper <= 0.25 * rng) & small_body & sized
    out["shooting_star"] = (upper >= 2 * body) & (lower <= 0.25 * rng) & small_body & sized
    out["morning_star"] = (c2 < o2) & (b2 >= 0.6 * atr) & (body.shift(1) <= 0.35 * b2) & green & (c >= (o2 + c2) / 2)
    out["evening_star"] = (c2 > o2) & (b2 >= 0.6 * atr) & (body.shift(1) <= 0.35 * b2) & red & (c <= (o2 + c2) / 2)
    out["doji"] = (body <= 0.1 * rng) & sized
    return out.fillna(False).astype(bool)


def names_at(flags: pd.DataFrame, i: int) -> list[tuple[str, int]]:
    row = flags.iloc[i]
    return [PATTERNS[k] for k in PATTERNS if row[k]]


def has(flags: pd.DataFrame, i: int, direction: int) -> str | None:
    keys = BULLISH if direction > 0 else BEARISH
    row = flags.iloc[i]
    for k in keys:
        if row[k]:
            return PATTERNS[k][0]
    return None
