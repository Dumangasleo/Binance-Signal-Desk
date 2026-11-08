from dataclasses import dataclass

import numpy as np

PLANS = ("TPH", "TP1", "TP2", "TP3", "SCALE", "TRAIL")
TARGET_R = {"TPH": 0.5, "TP1": 1.0, "TP2": 2.0, "TP3": 3.0}
PLAN_LABEL = {
    "TPH": "exit all at TP½ (0.5R)",
    "TP1": "exit all at TP1",
    "TP2": "exit all at TP2",
    "TP3": "exit all at TP3",
    "SCALE": "½ at TP1, SL→breakeven, ½ at TP2",
    "TRAIL": "trailing stop (3×ATR), no fixed target",
}


@dataclass
class Signal:
    idx: int
    side: str
    sl: float
    tps: list
    kind: str
    score: int


@dataclass
class BtTrade:
    kind: str
    side: str
    confidence: int
    signal_idx: int
    entry_idx: int
    entry: float
    sl: float
    tps: list
    results: dict


@dataclass
class BacktestResult:
    trades: list
    first_idx: int
    last_idx: int
    days: float


def _hit_stop(d, h, l, j, stop):
    return l[j] <= stop if d > 0 else h[j] >= stop


def _hit_target(d, h, l, j, target):
    return h[j] >= target if d > 0 else l[j] <= target


def _gapped(d, o, j, stop):
    return o[j] <= stop if d > 0 else o[j] >= stop


def simulate(o, h, l, c, d, entry, sl, tps, start, end, complete, fee) -> dict:
    risk = abs(entry - sl)

    def r_of(price):
        return d * (price - entry) / risk - fee * (entry + price) / risk

    signal_entry = (tps[0] + sl) / 2
    signal_risk = abs(tps[0] - sl) / 2
    targets = {"TPH": signal_entry + d * 0.5 * signal_risk, "TP1": tps[0], "TP2": tps[1], "TP3": tps[2]}

    results = {}
    for name, tp in targets.items():
        out = None
        if d * (tp - entry) <= 0:
            results[name] = (r_of(entry), "TP", start)
            continue
        for j in range(start, end + 1):
            if j > start and _gapped(d, o, j, sl):
                out = (r_of(o[j]), "SL", j)
                break
            if _hit_stop(d, h, l, j, sl):
                out = (r_of(sl), "SL", j)
                break
            if _hit_target(d, h, l, j, tp):
                out = (r_of(tp), "TP", j)
                break
        if out is None:
            out = (r_of(c[end]), "TIME", end) if complete else (0.0, "OPEN", end)
        results[name] = out

    tp1, tp2 = tps[0], tps[1]
    stop, half, out = sl, None, None
    for j in range(start, end + 1):
        gap = j > start and _gapped(d, o, j, stop)
        if gap or _hit_stop(d, h, l, j, stop):
            px = o[j] if gap else stop
            out = (r_of(px), "SL", j) if half is None else (0.5 * half + 0.5 * r_of(px), "TP1+BE", j)
            break
        if half is None:
            if _hit_target(d, h, l, j, tp1):
                half, stop = r_of(tp1), entry
                if _hit_target(d, h, l, j, tp2):
                    out = (0.5 * half + 0.5 * r_of(tp2), "TP", j)
                    break
        elif _hit_target(d, h, l, j, tp2):
            out = (0.5 * half + 0.5 * r_of(tp2), "TP", j)
            break
    if out is None:
        if not complete:
            out = (0.0, "OPEN", end)
        elif half is None:
            out = (r_of(c[end]), "TIME", end)
        else:
            out = (0.5 * half + 0.5 * r_of(c[end]), "TIME", end)
    results["SCALE"] = out
    return results


def simulate_trail(o, h, l, c, atr, d, entry, sl, start, last, max_bars, mult, fee):
    risk = abs(entry - sl)

    def r_of(price):
        return d * (price - entry) / risk - fee * (entry + price) / risk

    horizon = start + max_bars - 1
    end = min(horizon, last)
    stop = sl
    extreme = entry
    for j in range(start, end + 1):
        if j > start:
            extreme = max(extreme, h[j - 1]) if d > 0 else min(extreme, l[j - 1])
            if np.isfinite(atr[j - 1]):
                candidate = extreme - mult * atr[j - 1] if d > 0 else extreme + mult * atr[j - 1]
                stop = max(stop, candidate) if d > 0 else min(stop, candidate)
            if _gapped(d, o, j, stop):
                return (r_of(o[j]), "SL" if stop == sl else "TRAIL", j)
        if _hit_stop(d, h, l, j, stop):
            return (r_of(stop), "SL" if stop == sl else "TRAIL", j)
    return (r_of(c[end]), "TIME", end) if horizon <= last else (0.0, "OPEN", end)


def first_index(a) -> int:
    return a.cfg.ind.ema_long + 20


def collect_setups(a) -> list[Signal]:
    out = []
    for i in range(first_index(a), a.last_closed):
        found = a.setups_at(i)
        if found:
            s = found[0]
            out.append(Signal(i, s.side, s.sl, s.tps, s.kind, s.confidence))
    return out


def evaluate(a, signals: list[Signal]) -> list[BtTrade]:
    bp = a.cfg.backtest
    fee = a.cfg.risk.taker_fee_pct / 100
    last = a.last_closed
    trades = []
    last_signal = {}
    for sg in sorted(signals, key=lambda x: x.idx):
        prev = last_signal.get(sg.side)
        last_signal[sg.side] = sg.idx
        if prev is not None and sg.idx - prev <= bp.cooldown_bars:
            continue
        e = sg.idx + 1
        if e > last:
            continue
        d = 1 if sg.side == "LONG" else -1
        entry = a.o[e]
        if d * (entry - sg.sl) <= 0 or d * (sg.tps[0] - entry) <= 0:
            continue
        horizon = e + bp.max_bars - 1
        results = simulate(a.o, a.h, a.l, a.c, d, entry, sg.sl, sg.tps, e, min(horizon, last), horizon <= last, fee)
        results["TRAIL"] = simulate_trail(a.o, a.h, a.l, a.c, a.atr, d, entry, sg.sl, e, last,
                                          bp.trail_max_bars, bp.trail_atr, fee)
        trades.append(BtTrade(sg.kind, sg.side, sg.score, sg.idx, e, entry, sg.sl, sg.tps, results))
    return trades


def run(a) -> BacktestResult:
    first = first_index(a)
    last = a.last_closed
    trades = evaluate(a, collect_setups(a))
    days = (a.df["time"].iat[last] - a.df["time"].iat[first]) / 86_400_000 if last > first else 0.0
    return BacktestResult(trades, first, last, days)


def plan_stats(trades, plan: str) -> dict:
    rows = [t.results[plan] for t in trades if t.results[plan][1] != "OPEN"]
    n = len(rows)
    if not n:
        return {"n": 0}
    rs = np.array([r for r, _, _ in rows])
    gains = rs[rs > 0].sum()
    losses = -rs[rs <= 0].sum()
    hits = int((rs > 0).sum()) if plan == "TRAIL" else sum(1 for _, outcome, _ in rows if outcome == "TP")
    std = float(rs.std(ddof=1)) if n > 1 else float("nan")
    return {
        "n": n,
        "hit": hits / n * 100,
        "win": float((rs > 0).mean() * 100),
        "exp": float(rs.mean()),
        "t": float(rs.mean() / (std / np.sqrt(n))) if n > 1 and std > 0 else float("nan"),
        "total": float(rs.sum()),
        "pf": float(gains / losses) if losses > 0 else float("inf"),
    }


def group_stats(trades) -> dict:
    stats = {p: plan_stats(trades, p) for p in PLANS}
    valid = [p for p in PLANS if stats[p].get("n")]
    stats["n"] = max((stats[p]["n"] for p in valid), default=0)
    stats["best"] = max(valid, key=lambda p: stats[p]["exp"]) if valid else None
    return stats


def bucket_of(confidence: int, edges: tuple) -> str:
    lo = 0
    for edge in edges:
        if confidence < edge:
            return f"{lo}–{edge - 1}"
        lo = edge
    return f"{lo}+"


def bucket_labels(edges: tuple) -> list:
    labels, lo = [], 0
    for edge in edges:
        labels.append(f"{lo}–{edge - 1}")
        lo = edge
    return labels + [f"{lo}+"]


def account(trades, plan: str, risk_pct: float, min_conf: int) -> dict:
    equity = peak = 1.0
    max_dd = 0.0
    busy_until = -1
    streak = worst = 0
    taken = []
    for t in sorted(trades, key=lambda x: x.entry_idx):
        if t.confidence < min_conf:
            continue
        r, outcome, exit_idx = t.results[plan]
        if outcome == "OPEN" or t.entry_idx <= busy_until:
            continue
        busy_until = exit_idx
        equity *= 1 + r * risk_pct / 100
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        streak = streak + 1 if r <= 0 else 0
        worst = max(worst, streak)
        taken.append((t, r))
    wins = sum(1 for _, r in taken if r > 0)
    return {
        "n": len(taken),
        "win": wins / len(taken) * 100 if taken else 0.0,
        "return_pct": (equity - 1) * 100,
        "max_dd_pct": max_dd * 100,
        "worst_streak": worst,
        "taken": taken,
    }
