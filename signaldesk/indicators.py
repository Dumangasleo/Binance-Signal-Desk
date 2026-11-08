import numpy as np
import pandas as pd

from .config import IndicatorParams


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    gain = rma(d.clip(lower=0), n)
    loss = rma(-d.clip(upper=0), n)
    out = 100 - 100 / (1 + gain / loss)
    return out.mask((gain == 0) & (loss == 0), 50.0)


def adx(df: pd.DataFrame, n: int):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_ = rma(true_range(df), n)
    pdi = 100 * rma(plus_dm, n) / atr_
    mdi = 100 * rma(minus_dm, n) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n), pdi, mdi


def supertrend(df: pd.DataFrame, period: int, mult: float):
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    a = rma(true_range(df), period).to_numpy()
    n = len(c)
    direction = np.full(n, np.nan)
    line = np.full(n, np.nan)
    prev_up = prev_dn = np.nan
    trend = 1
    for i in range(n):
        if np.isnan(a[i]):
            continue
        hl2 = (h[i] + l[i]) / 2
        up = hl2 - mult * a[i]
        dn = hl2 + mult * a[i]
        if not np.isnan(prev_up):
            if c[i - 1] > prev_up:
                up = max(up, prev_up)
            if c[i - 1] < prev_dn:
                dn = min(dn, prev_dn)
            if trend == -1 and c[i] > prev_dn:
                trend = 1
            elif trend == 1 and c[i] < prev_up:
                trend = -1
        direction[i] = trend
        line[i] = up if trend == 1 else dn
        prev_up, prev_dn = up, dn
    return pd.Series(direction, index=df.index), pd.Series(line, index=df.index)


def add_indicators(df: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    out = df.copy()
    c = out["close"]
    out["ema_fast"] = ema(c, p.ema_fast)
    out["ema_slow"] = ema(c, p.ema_slow)
    out["ema_trend"] = ema(c, p.ema_trend)
    out["ema_long"] = ema(c, p.ema_long)
    out["rsi"] = rsi(c, p.rsi)
    macd_line = ema(c, p.macd_fast) - ema(c, p.macd_slow)
    out["macd"] = macd_line
    out["macd_signal"] = ema(macd_line, p.macd_signal)
    out["macd_hist"] = macd_line - out["macd_signal"]
    out["atr"] = rma(true_range(out), p.atr)
    out["atr_pct"] = out["atr"] / c * 100
    out["st_dir"], out["st_line"] = supertrend(out, p.st_period, p.st_mult)
    out["adx"], out["pdi"], out["mdi"] = adx(out, p.adx)
    mid = sma(c, p.bb_period)
    std = c.rolling(p.bb_period, min_periods=p.bb_period).std(ddof=0)
    out["bb_mid"] = mid
    out["bb_up"] = mid + p.bb_std * std
    out["bb_low"] = mid - p.bb_std * std
    out["vol_sma"] = sma(out["volume"], p.vol_sma)
    return out
