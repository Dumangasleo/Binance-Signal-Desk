import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import mathfeatures

DIRECTIONAL = ["velocity", "acceleration", "momentum", "ou_z", "flow_imb", "buy_tilt", "trend_v", "htf", "score", "rsi_tilt"]
NEUTRAL = ["trendiness", "reversion_speed", "vol_regime", "adx", "atr_pct"]
INTERACTIONS = [("momentum", "trendiness"), ("ou_z", "trendiness"), ("velocity", "trendiness")]
FEATURE_NAMES = DIRECTIONAL + NEUTRAL + [f"{a}×{b}" for a, b in INTERACTIONS]

TP_MULTIPLES = (0.5, 1.0, 2.0)
SL_ATR = 1.5
HORIZON = {"5m": 96, "15m": 96, "1h": 72, "4h": 42, "1d": 20}


def p_tp_first(mu: float, sigma: float, tp: float, sl: float) -> float:
    if sigma <= 0:
        return float("nan")
    if abs(mu) < 1e-12:
        return sl / (tp + sl)
    a = 2 * mu / sigma ** 2
    return (math.exp(a * sl) - 1) / (math.exp(a * sl) - math.exp(-a * tp))


def expected_r(p, k, fee_r):
    return p * (k - fee_r) - (1 - p) * (1 + fee_r)


def feature_frame(a) -> pd.DataFrame:
    f = mathfeatures.compute(a.df)
    f["flow_imb"] = a.df["flow_imb"]
    f["buy_tilt"] = a.df["buy_ratio"] - 0.5
    f["trend_v"] = a.trend_v
    f["htf"] = a.df["htf"].fillna(0.0)
    f["score"] = a.df["score"] / 100
    f["rsi_tilt"] = (a.df["rsi"] - 50) / 50
    f["adx"] = a.df["adx"] / 50
    f["atr_pct"] = a.df["atr_pct"]
    return f


def design(f: pd.DataFrame, d: int) -> np.ndarray:
    cols = [d * f[c].to_numpy() for c in DIRECTIONAL]
    cols += [f[c].to_numpy() for c in NEUTRAL]
    cols += [d * f[x].to_numpy() * f[y].to_numpy() for x, y in INTERACTIONS]
    return np.column_stack(cols).astype(float)


def label(o, h, l, c, atr, d: int, k: float, horizon: int, fee: float):
    n = len(c)
    m = n - horizon
    if m <= 0:
        return None
    idx = np.arange(m)
    entry = o[idx + 1]
    risk = SL_ATR * atr[idx]
    sl = entry - d * risk
    tp = entry + d * k * risk
    hw = sliding_window_view(h[1:], horizon)[:m]
    lw = sliding_window_view(l[1:], horizon)[:m]
    if d > 0:
        hit_sl, hit_tp = lw <= sl[:, None], hw >= tp[:, None]
    else:
        hit_sl, hit_tp = hw >= sl[:, None], lw <= tp[:, None]
    first_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), horizon)
    first_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), horizon)
    win = first_tp < first_sl
    lose = (first_sl <= first_tp) & (first_sl < horizon)
    exit_price = np.where(win, tp, np.where(lose, sl, c[idx + horizon]))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = d * (exit_price - entry) / risk - fee * (entry + exit_price) / risk
    exit_bar = idx + 1 + np.minimum(np.minimum(first_tp, first_sl), horizon - 1)
    return win.astype(float), r, exit_bar


@dataclass
class Logit:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = (X - self.mean) / self.std
        return 1 / (1 + np.exp(-np.clip(self.coef[0] + z @ self.coef[1:], -30, 30)))

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "coef": self.coef.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "Logit":
        return Logit(np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]))


def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 30) -> Logit:
    mean = X.mean(0)
    std = X.std(0)
    std[std == 0] = 1.0
    A = np.column_stack([np.ones(len(X)), (X - mean) / std])
    beta = np.zeros(A.shape[1])
    penalty = np.r_[0.0, np.ones(A.shape[1] - 1)] * l2
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ beta, -30, 30)))
        gradient = A.T @ (p - y) + penalty * beta
        hessian = (A * (p * (1 - p))[:, None]).T @ A + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return Logit(mean, std, beta)


def save_models(path: Path, tf: str, models: dict) -> None:
    payload = {
        "timeframe": tf,
        "features": FEATURE_NAMES,
        "tp_multiples": list(TP_MULTIPLES),
        "sl_atr": SL_ATR,
        "horizon": HORIZON[tf],
        "models": {str(k): m.to_dict() for k, m in models.items()},
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
