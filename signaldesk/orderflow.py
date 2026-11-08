import numpy as np
import pandas as pd

from .config import FlowParams


def add_flow(df: pd.DataFrame, p: FlowParams) -> pd.DataFrame:
    out = df.copy()
    if "taker_buy" not in out:
        for col in ("buy_ratio", "delta", "flow_imb", "cvd", "price_move_atr"):
            out[col] = np.nan
        return out
    volume = out["volume"].replace(0, np.nan)
    delta = 2 * out["taker_buy"] - out["volume"]
    out["buy_ratio"] = out["taker_buy"] / volume
    out["delta"] = delta
    out["flow_imb"] = delta.rolling(p.window).sum() / out["volume"].rolling(p.window).sum().replace(0, np.nan)
    out["cvd"] = delta.cumsum()
    out["price_move_atr"] = (out["close"] - out["close"].shift(p.window)) / out["atr"]
    return out


def divergence(flow_imb: float, price_move_atr: float, p: FlowParams) -> int:
    if not (np.isfinite(flow_imb) and np.isfinite(price_move_atr)):
        return 0
    if price_move_atr <= -p.div_move_atr and flow_imb >= p.div_imb:
        return 1
    if price_move_atr >= p.div_move_atr and flow_imb <= -p.div_imb:
        return -1
    return 0
