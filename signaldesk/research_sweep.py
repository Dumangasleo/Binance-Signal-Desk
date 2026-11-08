import argparse
import math
import pickle
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from .backtest import PLANS, TARGET_R, simulate, simulate_trail
from .data import fetch_ohlcv, make_exchange, normalize_symbol
from .indicators import ema, rma, true_range

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
OUT = ROOT / "research"
BASE_MS = 300_000
TF_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
SETUPS = {
    "5m trigger · 15m levels · 1h trend": ("5m", "15m", "1h"),
    "15m trigger · 1h levels · 4h trend": ("15m", "1h", "4h"),
}
VARIANTS = {
    "Sweep only": (False, False),
    "+ trend filter": (True, False),
    "+ CVD divergence": (False, True),
    "+ trend + CVD": (True, True),
}
FEES = (0.05, 0.02)
STOP_STYLES = {"tight stop just beyond the wick": 0.0, "stop at least 0.8 ATR away": 0.8}
STOP_SHORT = {"tight stop just beyond the wick": "tight", "stop at least 0.8 ATR away": "≥0.8 ATR"}
TRAIN_FRACTION = 0.65
MIN_TRAIN = 50
PASS_T = 2.0


@dataclass
class SweepParams:
    pivot_n: int = 3
    level_life: int = 96
    reclaim_bars: int = 3
    min_depth_atr: float = 0.05
    max_depth_atr: float = 1.5
    sl_buffer_atr: float = 0.1
    min_stop_atr: float = 0.0
    cooldown: int = 6
    max_bars: int = 96
    trail_bars: int = 400
    trail_atr: float = 3.0


@dataclass
class Signal:
    idx: int
    side: str
    sl: float
    level: float
    trend_ok: bool
    cvd_ok: bool


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    ms = TF_MS[tf]
    if ms == BASE_MS:
        out = df[["time", "open", "high", "low", "close", "volume", "taker_buy"]].copy()
    else:
        key = df["time"] // ms * ms
        g = df.groupby(key)
        out = pd.DataFrame({
            "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
            "volume": g["volume"].sum(), "taker_buy": g["taker_buy"].sum(), "count": g["open"].size(),
        })
        out = out[out["count"] == ms // BASE_MS].drop(columns="count")
        out["time"] = out.index.astype("int64")
    out = out.reset_index(drop=True)
    out["close_time"] = out["time"] + ms - 1
    return out


def pivots(lv: pd.DataFrame, n: int, kind: str) -> list:
    col = "low" if kind == "L" else "high"
    x = lv[col].to_numpy()
    out = []
    for k in range(n, len(x) - n):
        window = x[k - n:k + n + 1]
        if kind == "L" and x[k] == window.min() and x[k] < x[k - n:k].min():
            out.append((k, x[k]))
        if kind == "H" and x[k] == window.max() and x[k] > x[k - n:k].max():
            out.append((k, x[k]))
    return out


def build(df5: pd.DataFrame, setup: tuple, sp: SweepParams = SweepParams()) -> tuple[pd.DataFrame, list]:
    trig_tf, level_tf, trend_tf = setup
    tr = resample(df5, trig_tf)
    lv = resample(df5, level_tf)
    ht = resample(df5, trend_tf)

    tr["atr"] = rma(true_range(tr), 14)
    tr["cvd"] = (2 * tr["taker_buy"] - tr["volume"]).cumsum()
    ht["trend"] = np.sign(ema(ht["close"], 50) - ema(ht["close"], 200))
    tr["trend"] = pd.merge_asof(tr[["time"]], ht[["close_time", "trend"]], left_on="time", right_on="close_time")["trend"]

    times = tr["time"].to_numpy()
    lows, highs, closes = (tr[k].to_numpy() for k in ("low", "high", "close"))
    atr, cvd, trend = tr["atr"].to_numpy(), tr["cvd"].to_numpy(), tr["trend"].to_numpy()
    level_ms = TF_MS[level_tf]

    levels = []
    for kind in ("L", "H"):
        for k, price in pivots(lv, sp.pivot_n, kind):
            start = int(np.searchsorted(times, lv["time"].iat[k]))
            stop = int(np.searchsorted(times, lv["time"].iat[k] + level_ms))
            if stop <= start:
                continue
            seg = lows[start:stop] if kind == "L" else highs[start:stop]
            at = start + int(np.argmin(seg) if kind == "L" else np.argmax(seg))
            avail = lv["close_time"].iat[k + sp.pivot_n] + 1
            levels.append({"kind": kind, "price": price, "cvd": cvd[at], "avail": avail,
                           "expire": avail + sp.level_life * level_ms})
    levels.sort(key=lambda z: z["avail"])

    signals, active, nxt = [], [], 0
    last_signal = {"LONG": -10**9, "SHORT": -10**9}
    for j in range(len(times)):
        while nxt < len(levels) and levels[nxt]["avail"] <= times[j]:
            active.append(dict(levels[nxt], start=None, extreme=None, ext_idx=None))
            nxt += 1
        if not np.isfinite(atr[j]):
            continue
        keep, fired = [], {}
        for z in active:
            if z["expire"] <= times[j]:
                continue
            long = z["kind"] == "L"
            d = 1 if long else -1
            p = z["price"]
            pierce = lows[j] < p - sp.min_depth_atr * atr[j] if long else highs[j] > p + sp.min_depth_atr * atr[j]
            if z["start"] is None and pierce:
                z["start"], z["extreme"], z["ext_idx"] = j, (lows[j] if long else highs[j]), j
            if z["start"] is not None:
                ext = lows[j] if long else highs[j]
                if (long and ext < z["extreme"]) or (not long and ext > z["extreme"]):
                    z["extreme"], z["ext_idx"] = ext, j
                depth = d * (p - z["extreme"])
                if depth > sp.max_depth_atr * atr[j] or j - z["start"] > sp.reclaim_bars:
                    continue
                if d * (closes[j] - p) > 0:
                    side = "LONG" if long else "SHORT"
                    wick_sl = z["extreme"] - d * sp.sl_buffer_atr * atr[j]
                    floor_sl = closes[j] - d * sp.min_stop_atr * atr[j]
                    sl = min(wick_sl, floor_sl) if long else max(wick_sl, floor_sl)
                    cvd_ok = (cvd[z["ext_idx"]] > z["cvd"]) if long else (cvd[z["ext_idx"]] < z["cvd"])
                    trend_ok = bool(np.isfinite(trend[j]) and d * trend[j] > 0)
                    best = fired.get(side)
                    if best is None or d * (p - best.level) > 0:
                        fired[side] = Signal(j, side, sl, p, trend_ok, cvd_ok)
                    continue
            keep.append(z)
        active = keep
        for side, sg in fired.items():
            if j - last_signal[side] > sp.cooldown:
                signals.append(sg)
                last_signal[side] = j
    return tr, signals


def evaluate(tr: pd.DataFrame, signals: list, fee_pct: float, sp: SweepParams = SweepParams()) -> list:
    o, h, l, c = (tr[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = tr["atr"].to_numpy()
    fee = fee_pct / 100
    last = len(o) - 1
    out = []
    for sg in signals:
        e = sg.idx + 1
        if e > last:
            continue
        d = 1 if sg.side == "LONG" else -1
        entry = o[e]
        risk = d * (entry - sg.sl)
        if risk <= 0:
            continue
        tps = [entry + d * k * risk for k in (1, 2, 3)]
        horizon = e + sp.max_bars - 1
        res = simulate(o, h, l, c, d, entry, sg.sl, tps, e, min(horizon, last), horizon <= last, fee)
        res["TRAIL"] = simulate_trail(o, h, l, c, atr, d, entry, sg.sl, e, last, sp.trail_bars, sp.trail_atr, fee)
        out.append({"idx": sg.idx, "side": sg.side, "trend_ok": sg.trend_ok, "cvd_ok": sg.cvd_ok,
                    "stop_pct": risk / entry * 100, "fee_r": fee * 2 * entry / risk, "results": res})
    return out


def plan_stats(trades: list, plan: str) -> dict:
    rows = [t["results"][plan] for t in trades if t["results"][plan][1] != "OPEN"]
    n = len(rows)
    if not n:
        return {"n": 0}
    r = np.array([x[0] for x in rows])
    hits = int((r > 0).sum()) if plan in ("TRAIL", "SCALE") else sum(1 for x in rows if x[1] == "TP")
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    return {"n": n, "hit": hits / n * 100, "exp": float(r.mean()),
            "t": float(r.mean() / (std / math.sqrt(n))) if n > 1 and std > 0 else float("nan")}


def needed(trades: list, plan: str) -> float | None:
    k = TARGET_R.get(plan)
    if not k or not trades:
        return None
    return float(np.mean([(1 + t["fee_r"]) / (k + 1) for t in trades])) * 100


def pick(trades: list, variant: str) -> list:
    use_trend, use_cvd = VARIANTS[variant]
    return [t for t in trades if (not use_trend or t["trend_ok"]) and (not use_cvd or t["cvd_ok"])]


def load_5m(coin: str, days: int, ex) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"sweep_{coin}_5m_{days}d_{date.today():%Y%m%d}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    df = fetch_ohlcv(ex, normalize_symbol(coin, "futures"), "5m", days * 288, "futures")
    df = df[df["closed"]].reset_index(drop=True)
    path.write_bytes(pickle.dumps(df))
    return df


def fmt_exp(s: dict) -> str:
    if not s.get("n"):
        return "-"
    color = "green" if s["exp"] > 0 else "red"
    return f"[{color}]{s['exp']:+.2f}R[/]"


def report(console: Console, results: dict, coins: list, days: int, spans: dict) -> list:
    console.rule("[bold]Liquidity sweep (stop hunt) research")
    console.print(
        f"Coins: {', '.join(coins)} · {days} days of 5m Binance futures candles · "
        + " · ".join(f"{c}: {a} → {b}" for c, (a, b) in spans.items())
    )
    console.print(
        "[dim]Long: price pierces a confirmed swing low (level timeframe) and closes back above it within "
        f"{SweepParams().reclaim_bars} candles, pierce ≤ {SweepParams().max_depth_atr} ATR deep. Entry next candle open, "
        f"stop {SweepParams().sl_buffer_atr} ATR beyond the wick (or at least 0.8 ATR away in the second style). "
        "Shorts mirrored at swing highs. "
        "Trend filter = 50/200 EMA on the trend timeframe. CVD divergence = price swept lower but cumulative "
        f"volume delta stayed higher than at the swing low. First {TRAIN_FRACTION:.0%} of time = train, rest = test.[/]\n"
    )
    findings = []
    for style, setup in ((st, su) for st in STOP_STYLES for su in SETUPS):
        for fee in FEES:
            t = Table(title=f"{style} · {setup} · fee {fee:.2f}%/side ({'market' if fee == 0.05 else 'limit'} orders)",
                      title_justify="left", header_style="dim")
            for col in ("Variant", "Trades train/test", "Stop", "Fees", "TP1 hit (needs)", *PLANS,
                        "Best on train → test", "t (test)"):
                t.add_column(col, justify="left" if col in ("Variant", "Best on train → test") else "right")
            for variant in VARIANTS:
                train = [x for c in coins for x in pick(results[(c, style, setup, fee)]["train"], variant)]
                test = [x for c in coins for x in pick(results[(c, style, setup, fee)]["test"], variant)]
                if not train:
                    continue
                stop = np.median([x["stop_pct"] for x in train + test])
                fee_r = np.median([x["fee_r"] for x in train + test])
                tr_stats = {p: plan_stats(train, p) for p in PLANS}
                te_stats = {p: plan_stats(test, p) for p in PLANS}
                tp1 = te_stats["TP1"]
                need = needed(test, "TP1")
                tp1_cell = f"{tp1['hit']:.0f}% ({need:.0f}%)" if tp1.get("n") and need else "-"
                valid = [p for p in PLANS if tr_stats[p].get("n", 0) >= MIN_TRAIN]
                best = max(valid, key=lambda p: tr_stats[p]["exp"]) if valid else None
                if best:
                    b_tr, b_te = tr_stats[best], te_stats[best]
                    best_cell = f"{best} {b_tr['exp']:+.2f}R → {fmt_exp(b_te)}"
                    t_cell = f"{b_te['t']:.1f}" if b_te.get("n") and np.isfinite(b_te["t"]) else "-"
                    passed = b_tr["exp"] > 0 and b_te.get("n") and b_te["exp"] > 0 and b_te["t"] >= PASS_T
                    findings.append((f"{style} · {setup}", fee, variant, best, b_tr, b_te, passed))
                else:
                    best_cell, t_cell = "too few trades", "-"
                t.add_row(variant, f"{len(train)}/{len(test)}", f"{stop:.2f}%", f"{fee_r:.2f}R", tp1_cell,
                          *[fmt_exp(te_stats[p]) for p in PLANS], best_cell, t_cell)
            console.print(t)
            console.print("[dim]Plan columns = average R per trade on the TEST period after fees.[/]\n")

    per = Table(title="Per coin · best variant on train (limit-order fees)", title_justify="left", header_style="dim")
    for col in ("Coin", "Stop", "Setup", "Variant", "Plan", "Train", "Test", "Test trades", "t"):
        per.add_column(col, justify="left" if col in ("Coin", "Stop", "Setup", "Variant", "Plan") else "right")
    for style, setup in ((st, su) for st in STOP_STYLES for su in SETUPS):
        for coin in coins:
            r = results[(coin, style, setup, 0.02)]
            best = None
            for variant in VARIANTS:
                train = pick(r["train"], variant)
                for p in PLANS:
                    s = plan_stats(train, p)
                    if s.get("n", 0) >= MIN_TRAIN // 2 and (best is None or s["exp"] > best[2]["exp"]):
                        best = (variant, p, s)
            if best:
                variant, p, s = best
                te = plan_stats(pick(r["test"], variant), p)
                per.add_row(coin, STOP_SHORT[style], setup.split(" · ")[0], variant, p, f"{s['exp']:+.2f}R", fmt_exp(te),
                            str(te.get("n", 0)), f"{te['t']:.1f}" if te.get("n") and np.isfinite(te["t"]) else "-")
    console.print(per)

    passed = [f for f in findings if f[6]]
    console.print()
    if passed:
        for setup, fee, variant, plan, b_tr, b_te, _ in passed:
            console.print(f"[bold green]PASSED out-of-sample:[/] {setup} · {variant} · {plan} · fee {fee}% → "
                          f"test {b_te['exp']:+.2f}R over {b_te['n']} trades (t={b_te['t']:.1f})")
    else:
        console.print("[bold red]Nothing passed the out-of-sample test[/] "
                      f"(needs: positive on train AND on test with t ≥ {PASS_T}).")
    return findings


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="signaldesk.research_sweep", description="Backtest the liquidity-sweep scalping idea.")
    ap.add_argument("--coins", default="BTC,ETH")
    ap.add_argument("--days", type=int, default=365)
    args = ap.parse_args(argv)
    coins = [c.strip().upper() for c in args.coins.split(",") if c.strip()]

    console = Console(record=True, width=170)
    ex = make_exchange("futures")
    ex.load_markets()
    results, spans = {}, {}
    for coin in coins:
        with console.status(f"Loading {args.days} days of {coin} 5m candles…"):
            df5 = load_5m(coin, args.days, ex)
        first, last = (datetime.fromtimestamp(df5["time"].iat[k] / 1000, timezone.utc) for k in (0, -1))
        spans[coin] = (f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}")
        for (style, min_atr), (setup, tfs) in ((a, b) for a in STOP_STYLES.items() for b in SETUPS.items()):
            with console.status(f"{coin}: {style} · {setup}…"):
                sp = SweepParams(min_stop_atr=min_atr)
                tr, signals = build(df5, tfs, sp)
                split = int(len(tr) * TRAIN_FRACTION)
                for fee in FEES:
                    trades = evaluate(tr, signals, fee, sp)
                    results[(coin, style, setup, fee)] = {
                        "train": [t for t in trades if t["idx"] < split],
                        "test": [t for t in trades if t["idx"] >= split],
                    }
    report(console, results, coins, args.days, spans)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{date.today():%Y-%m-%d}-liquidity-sweep.txt"
    path.write_text(console.export_text(), encoding="utf-8")
    console.print(f"\n[dim]Saved to {path}[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
