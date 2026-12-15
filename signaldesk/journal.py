import json
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TARGET_R, simulate, simulate_trail
from .config import BacktestParams, IndicatorParams
from .data import fetch_ohlcv, normalize_symbol
from .indicators import rma, true_range
from .risk import liq_price

JOURNAL_PATH = Path(__file__).resolve().parent.parent / "journal" / "trades.csv"
PENDING_BARS = 12
WARMUP_BARS = 40
MAX_FETCH = 5000
OPEN_STATES = ("pending", "open")
COLUMNS = [
    "id", "created", "source", "coin", "market", "timeframe", "side", "setup", "confidence",
    "entry", "sl", "tp_half", "tp1", "tp2", "tp3", "plan", "leverage", "margin", "fee_pct", "mmr_pct",
    "signal_time", "start_time", "status", "filled_time", "exit_time", "outcome", "exit_price", "r", "pnl", "notes",
]
NUMERIC = ["created", "confidence", "entry", "sl", "tp_half", "tp1", "tp2", "tp3", "leverage", "margin", "fee_pct", "mmr_pct",
           "signal_time", "start_time", "filled_time", "exit_time", "exit_price", "r", "pnl"]
TEXT = [c for c in COLUMNS if c not in NUMERIC]


def _get_sheet():
    creds_raw = os.environ.get("GOOGLE_CREDENTIALS_JSON")
    sheet_name = os.environ.get("GOOGLE_SHEET_NAME")
    if not creds_raw or not sheet_name:
        return None
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(json.loads(creds_raw), scopes=scopes)
    client = gspread.authorize(creds)
    return client.open(sheet_name).sheet1


def load_journal(path: Path = JOURNAL_PATH) -> pd.DataFrame:
    ws = _get_sheet() if path == JOURNAL_PATH else None
    if ws is not None:
        values = ws.get_all_values()
        if len(values) > 1:
            df = pd.DataFrame(values[1:], columns=values[0]).replace("", np.nan)
        else:
            df = pd.DataFrame(columns=COLUMNS)
    else:
        df = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=COLUMNS)

    for col in COLUMNS:
        if col not in df:
            df[col] = np.nan
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce").astype(float)
    df[TEXT] = df[TEXT].astype(object).where(df[TEXT].notna(), None)
    df["notes"] = df["notes"].fillna("")
    return df[COLUMNS]


def save_journal(df: pd.DataFrame, path: Path = JOURNAL_PATH) -> None:
    ws = _get_sheet() if path == JOURNAL_PATH else None
    if ws is not None:
        clean = df[COLUMNS].copy()
        rows = [COLUMNS]
        for row in clean.itertuples(index=False, name=None):
            rows.append(["" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v) for v in row])
        ws.clear()
        ws.update(range_name="A1", values=rows, value_input_option="RAW")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)


def targets_from(side: str, entry: float, sl: float) -> list:
    d = 1 if side == "LONG" else -1
    risk = abs(entry - sl)
    return [entry + d * TARGET_R[p] * risk for p in ("TPH", "TP1", "TP2", "TP3")]


def add_trade(*, source: str, coin: str, market: str, timeframe: str, side: str, setup: str, confidence,
              entry: float, sl: float, plan: str, leverage: int, margin: float, fee_pct: float, mmr_pct: float,
              start_time: int, signal_time=None, notes: str = "", path: Path = JOURNAL_PATH) -> tuple[bool, str]:
    df = load_journal(path)
    if signal_time is not None:
        dup = df[(df["coin"] == coin) & (df["timeframe"] == timeframe) & (df["side"] == side)
                 & (df["signal_time"] == signal_time) & (df["source"] == source)]
        if len(dup):
            return False, "already in the journal"
    tph, tp1, tp2, tp3 = targets_from(side, entry, sl)
    row = {
        "id": uuid.uuid4().hex[:8], "created": int(time.time() * 1000), "source": source, "coin": coin,
        "market": market, "timeframe": timeframe, "side": side, "setup": setup, "confidence": confidence,
        "entry": entry, "sl": sl, "tp_half": tph, "tp1": tp1, "tp2": tp2, "tp3": tp3, "plan": plan,
        "leverage": leverage, "margin": margin, "fee_pct": fee_pct, "mmr_pct": mmr_pct,
        "signal_time": signal_time, "start_time": start_time, "status": "pending", "notes": notes,
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_journal(df, path)
    return True, row["id"]


def delete_trade(trade_id: str, path: Path = JOURNAL_PATH) -> None:
    df = load_journal(path)
    save_journal(df[df["id"] != trade_id], path)


def _exit_price(d: int, entry: float, risk: float, r: float, fee: float) -> float:
    return (r * risk + entry * (d + fee)) / (d - fee)


def _first_touch(o, h, l, d: int, stop: float, target: float, start: int, last: int):
    for j in range(start, last + 1):
        if j > start and (o[j] <= stop if d > 0 else o[j] >= stop):
            return float(o[j]), "SL", j
        if (l[j] <= stop) if d > 0 else (h[j] >= stop):
            return stop, "SL", j
        if (h[j] >= target) if d > 0 else (l[j] <= target):
            return target, "TP", j
    return None


def evaluate(t: dict, candles: pd.DataFrame) -> dict:
    t = dict(t)
    closed = candles[candles["closed"]]
    if closed.empty:
        return t
    times = closed["time"].to_numpy()
    o, h, l, c = (closed[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = rma(true_range(closed), IndicatorParams().atr).to_numpy()
    start = int(np.searchsorted(times, t["start_time"]))
    last = len(times) - 1
    if start > last:
        return t

    side, entry, sl = t["side"], float(t["entry"]), float(t["sl"])
    d = 1 if side == "LONG" else -1
    fill = next((j for j in range(start, last + 1) if l[j] <= entry <= h[j]), None)
    if fill is None:
        if last - start + 1 >= PENDING_BARS:
            t["status"] = "missed"
        return t
    t["filled_time"] = int(times[fill])

    fee = float(t["fee_pct"]) / 100
    lev = max(1.0, float(t["leverage"]))
    liq = liq_price(side, entry, lev, float(t["mmr_pct"]) / 100)
    liq_first = (d > 0 and liq >= sl) or (d < 0 and liq <= sl)
    stop = liq if liq_first else sl
    stop_risk = abs(entry - stop)
    qty = float(t["margin"]) * lev / entry
    plan = t["plan"]
    if plan in TARGET_R:
        target = {"TPH": t["tp_half"], "TP1": t["tp1"], "TP2": t["tp2"], "TP3": t["tp3"]}[plan]
        hit = _first_touch(o, h, l, d, stop, float(target), fill, last)
        if hit is None:
            t["status"] = "open"
            return t
        exit_px, outcome, idx = hit
        pnl = d * (exit_px - entry) * qty - fee * (entry + exit_px) * qty
    else:
        if plan == "TRAIL":
            r, outcome, idx = simulate_trail(o, h, l, c, atr, d, entry, stop, fill, last, 10**9,
                                             BacktestParams().trail_atr, fee)
        else:
            tps = [float(t["tp1"]), float(t["tp2"]), float(t["tp3"])]
            r, outcome, idx = simulate(o, h, l, c, d, entry, stop, tps, fill, last, False, fee)[plan]
        if outcome == "OPEN":
            t["status"] = "open"
            return t
        pnl = r * qty * stop_risk
        exit_px = _exit_price(d, entry, stop_risk, r, fee)

    if liq_first and outcome == "SL":
        pnl, outcome, exit_px = -float(t["margin"]), "LIQ", liq
    planned = qty * abs(entry - sl)
    t.update(
        status="win" if pnl > 0 else "loss",
        outcome=outcome,
        exit_time=int(times[idx]),
        exit_price=exit_px,
        r=pnl / planned if planned else 0.0,
        pnl=pnl,
    )
    return t


def check_open(get_ex, path: Path = JOURNAL_PATH) -> tuple[int, int]:
    df = load_journal(path)
    active = df[df["status"].isin(OPEN_STATES)]
    if active.empty:
        return 0, 0
    changed = 0
    for (coin, market, tf), group in active.groupby(["coin", "market", "timeframe"]):
        ex = get_ex(market)
        now = ex.milliseconds()
        tf_ms = ex.parse_timeframe(tf) * 1000
        bars = math.ceil((now - group["start_time"].min()) / tf_ms) + WARMUP_BARS
        try:
            candles = fetch_ohlcv(ex, normalize_symbol(coin, market), tf, min(MAX_FETCH, bars), market)
        except Exception:
            continue
        for idx, row in group.iterrows():
            new = evaluate(row.to_dict(), candles)
            if new["status"] != row["status"] or new.get("filled_time") != row["filled_time"]:
                changed += 1
            for k, v in new.items():
                df.at[idx, k] = v
    save_journal(df, path)
    return len(active), changed


def stats(df: pd.DataFrame) -> dict:
    done = df[df["status"].isin(["win", "loss"])]
    n = len(done)
    out = {
        "n": n,
        "open": int(df["status"].isin(OPEN_STATES).sum()),
        "missed": int((df["status"] == "missed").sum()),
    }
    if not n:
        return out
    r = done["r"].astype(float).to_numpy()
    pnl = done["pnl"].astype(float).to_numpy()
    wins = int((pnl > 0).sum())
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    streak = worst = 0
    for p in done.sort_values("exit_time")["pnl"]:
        streak = streak + 1 if p <= 0 else 0
        worst = max(worst, streak)
    targets = done[done["plan"].isin(list(TARGET_R))]
    needed = None
    if len(targets):
        fee = targets["fee_pct"].astype(float) / 100
        fee_r = 2 * fee * targets["entry"] / (targets["entry"] - targets["sl"]).abs()
        k = targets["plan"].map(TARGET_R)
        needed = float(((1 + fee_r) / (k + 1)).mean() * 100)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    out.update(
        wins=wins,
        losses=n - wins,
        liquidated=int((done["outcome"] == "LIQ").sum()),
        win=wins / n * 100,
        needed=needed,
        exp=float(r.mean()),
        t=float(r.mean() / (std / math.sqrt(n))) if n > 1 and std > 0 else float("nan"),
        total_r=float(r.sum()),
        pnl=float(pnl.sum()),
        pf=float(gains / losses) if losses > 0 else float("inf"),
        worst_streak=worst,
    )
    return out
