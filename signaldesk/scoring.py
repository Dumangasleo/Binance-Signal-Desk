import numpy as np
import pandas as pd

from .config import ScoreWeights

PART_LABELS = {
    "htf": "HTF trend",
    "trend": "EMA 50/200",
    "supertrend": "Supertrend",
    "ema_momentum": "EMA 9/21",
    "macd": "MACD",
    "rsi": "RSI",
    "volume": "Volume",
}


def htf_trend_values(htf: pd.DataFrame) -> pd.Series:
    return (htf["st_dir"] + np.sign(htf["close"] - htf["ema_trend"])) / 2


def align_htf(ltf: pd.DataFrame, htf: pd.DataFrame, values: pd.Series) -> pd.Series:
    h = pd.DataFrame({"close_time": htf["close_time"], "v": values})[htf["closed"]].dropna()
    m = pd.merge_asof(ltf[["close_time"]], h, on="close_time", direction="backward")
    return pd.Series(m["v"].to_numpy(), index=ltf.index)


def confluence(df: pd.DataFrame, htf_trend: pd.Series | None, w: ScoreWeights):
    c = df["close"]
    parts = {}
    if htf_trend is not None:
        parts["htf"] = htf_trend

    parts["trend"] = (np.sign(df["ema_trend"] - df["ema_long"]) + np.sign(c - df["ema_long"])) / 2
    parts["supertrend"] = df["st_dir"]
    parts["ema_momentum"] = np.sign(df["ema_fast"] - df["ema_slow"])

    hist = df["macd_hist"]
    rising = hist >= hist.shift(1)
    macd_v = pd.Series(
        np.select([(hist > 0) & rising, hist > 0, (hist < 0) & ~rising, hist < 0], [1.0, 0.5, -1.0, -0.5], 0.0),
        index=df.index,
    )
    parts["macd"] = macd_v.where(hist.notna() & hist.shift(1).notna())

    r = df["rsi"]
    rsi_v = pd.Series(np.select([r >= 75, r >= 55, r >= 50, r > 45, r > 25], [0.25, 1.0, 0.5, -0.5, -1.0], -0.25), index=df.index)
    parts["rsi"] = rsi_v.where(r.notna())

    spike = df["volume"] > df["vol_sma"] * w.volume_spike
    vol_v = pd.Series(np.where(spike, np.sign(c - df["open"]), 0.0), index=df.index)
    parts["volume"] = vol_v.where(df["vol_sma"].notna())

    P = pd.DataFrame(parts, index=df.index)
    W = pd.Series({k: getattr(w, k) for k in P.columns})
    den = (P.notna() * W).sum(axis=1).replace(0, np.nan)
    contrib = (P.fillna(0) * W).div(den, axis=0) * 100
    raw = contrib.sum(axis=1)

    core = [k for k in P.columns if k != "htf"]
    ready = P[core].notna().all(axis=1) & df["adx"].notna()
    choppy = df["adx"] < w.chop_adx
    score = raw.where(~choppy, raw * w.chop_dampen).where(ready)
    return score, contrib.where(ready), choppy
