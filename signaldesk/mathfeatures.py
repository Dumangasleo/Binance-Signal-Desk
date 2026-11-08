import math

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 20
VR_WINDOW = 100
VR_LAG = 4
VOL_LONG = 100

LABELS = {
    "velocity": "Trend speed (1st derivative of fitted curve)",
    "acceleration": "Trend acceleration (2nd derivative)",
    "momentum": "20-candle momentum (σ-normalised)",
    "ou_z": "Stretch from mean (OU z-score)",
    "flow_imb": "Net buy/sell volume, 20 candles",
    "buy_tilt": "Last candle buy share",
    "trend_v": "EMA 50/200 trend",
    "htf": "Higher-timeframe trend",
    "score": "Rule score",
    "rsi_tilt": "RSI",
    "trendiness": "Trendiness (variance ratio)",
    "reversion_speed": "Mean-reversion speed (OU)",
    "vol_regime": "Volatility regime (short/long σ)",
    "adx": "ADX",
    "atr_pct": "ATR %",
}


def poly_derivatives(y: np.ndarray, n: int):
    t = np.arange(-(n - 1), 1, dtype=float)
    weights = np.linalg.pinv(np.column_stack([np.ones(n), t, t * t]))
    velocity = np.full(len(y), np.nan)
    acceleration = np.full(len(y), np.nan)
    if len(y) >= n:
        windows = sliding_window_view(y, n)
        velocity[n - 1:] = windows @ weights[1]
        acceleration[n - 1:] = 2 * (windows @ weights[2])
    return velocity, acceleration


def compute(df: pd.DataFrame) -> pd.DataFrame:
    x = np.log(df["close"])
    r = x.diff()
    sigma = r.rolling(WINDOW).std()
    velocity, acceleration = poly_derivatives(x.to_numpy(), WINDOW)

    out = pd.DataFrame(index=df.index)
    out["velocity"] = velocity / sigma
    out["acceleration"] = acceleration * WINDOW / sigma
    out["momentum"] = (x - x.shift(WINDOW)) / (sigma * math.sqrt(WINDOW))
    out["ou_z"] = (x - x.rolling(WINDOW).mean()) / x.rolling(WINDOW).std()
    lagged = x.shift(1)
    lam = r.rolling(WINDOW).cov(lagged) / lagged.rolling(WINDOW).var()
    out["reversion_speed"] = (-lam * WINDOW).clip(-5, 5)
    variance_ratio = (x - x.shift(VR_LAG)).rolling(VR_WINDOW).var() / (VR_LAG * r.rolling(VR_WINDOW).var())
    out["trendiness"] = np.log(variance_ratio)
    out["vol_regime"] = np.log(sigma / r.rolling(VOL_LONG).std())
    return out.replace([np.inf, -np.inf], np.nan)
