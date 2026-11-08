import numpy as np
import pandas as pd

from .config import RegimeParams

TRENDING_UP = "TRENDING UP"
TRENDING_DOWN = "TRENDING DOWN"
RANGING = "RANGING"
VOLATILE = "VOLATILE"
MIXED = "MIXED"


def classify(df: pd.DataFrame, p: RegimeParams):
    atr_ratio = df["atr"] / df["atr"].rolling(p.atr_baseline, min_periods=20).mean()
    slope = df["ema_trend"] - df["ema_trend"].shift(p.slope_lookback)
    up = (df["close"] > df["ema_trend"]) & (df["ema_trend"] > df["ema_long"]) & (slope > 0)
    down = (df["close"] < df["ema_trend"]) & (df["ema_trend"] < df["ema_long"]) & (slope < 0)
    adx = df["adx"]
    regime = np.select(
        [
            atr_ratio > p.volatile_ratio,
            (adx >= p.adx_trend) & up,
            (adx >= p.adx_trend) & down,
            adx < p.adx_range,
        ],
        [VOLATILE, TRENDING_UP, TRENDING_DOWN, RANGING],
        MIXED,
    )
    return pd.Series(regime, index=df.index), atr_ratio


def describe(regime: str) -> str:
    return {
        TRENDING_UP: "Trend-following longs: buy pullbacks to EMA21/50, buy breakouts.",
        TRENDING_DOWN: "Trend-following shorts: sell rallies to EMA21/50, sell breakdowns.",
        RANGING: "Mean reversion: buy support, sell resistance; fade the edges, not the middle.",
        VOLATILE: "Volatility spike (news / liquidation cascade). Stand aside or size way down.",
        MIXED: "No clear structure. Wait for a breakout or a clean trend.",
    }[regime]
