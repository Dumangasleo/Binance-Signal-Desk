from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .analyzer import Analyzer
from .config import Config
from .data import load
from .research import STABLES, universe

SCAN_BARS = 1000
STATE_ORDER = {"signal": 0, "late": 1, "weak": 2, "negative": 3, "wait": 4, "error": 5}


def top_coins(ex, market: str, n: int) -> list[str]:
    if market == "futures":
        return universe(ex, n)
    ex.load_markets()
    rows = []
    for sym, t in ex.fetch_tickers().items():
        m = ex.markets.get(sym)
        if not m or not m.get("spot") or m.get("quote") != "USDT" or not m.get("active", True):
            continue
        if m["base"] in STABLES:
            continue
        rows.append((t.get("quoteVolume") or 0, m["base"]))
    return [base for _, base in sorted(rows, reverse=True)[:n]]


def scan_coin(ex, coin: str, market: str, tf: str, fee: float) -> dict:
    cfg = Config(market=market, timeframe=tf, bars=SCAN_BARS)
    cfg.risk.taker_fee_pct = fee
    md = load(coin, tf, market, SCAN_BARS, cfg.htf, cfg.htf_bars, ex=ex)
    a = Analyzer(md, cfg)
    i = a.last_closed
    live = float(a.c[a.last_index])
    step = a.df["time"].iat[-1] - a.df["time"].iat[-2]
    back = max(0, a.last_index - max(1, round(86_400_000 / step)))
    imb = a.flow_imb[i]
    row = {
        "coin": md.symbol.split("/")[0],
        "price": live,
        "price_text": md.fmt(live),
        "change": (live / a.c[back] - 1) * 100,
        "regime": a.regime[i],
        "score": float(a.score[i]) if np.isfinite(a.score[i]) else 0.0,
        "buy_pct": (1 + imb) / 2 * 100 if np.isfinite(imb) else None,
        "action": "WAIT",
        "state": "wait",
        "tick": md.tick,
        "decimals": md.decimals,
    }
    act = a.active_setup()
    if act is None:
        return row
    s = act.setup
    same, _ = a.history_for(s.kind, s.side)
    negative = same["n"] >= cfg.backtest.min_trades and same[same["best"]]["exp"] <= 0
    weak = s.confidence < cfg.setup.min_confidence
    row.update(
        action=s.side,
        state="negative" if negative else "weak" if weak else "late" if act.late else "signal",
        kind=s.kind,
        status=act.status,
        confidence=s.confidence,
        entry=s.entry,
        sl=s.sl,
        targets=list(s.all_targets),
        entry_text=md.fmt(s.entry),
        sl_text=md.fmt(s.sl),
        target_texts=[md.fmt(p) for p in s.all_targets],
        hist_n=same["n"],
        hist_best=same["best"],
        hist_exp=same[same["best"]]["exp"] if same["n"] else None,
        days=a.backtest.days,
        signal_time=int(a.df["time"].iat[s.index]),
        start_time=int(a.df["time"].iat[s.index]) + int(step),
    )
    return row


def sort_rows(rows: list) -> list:
    return sorted(rows, key=lambda r: (STATE_ORDER.get(r["state"], 9), -abs(r.get("score") or 0)))


def scan(ex, coins: list, market: str, tf: str, fee: float, workers: int = 2, on_progress=None) -> list:
    # I-load daan ang markets kausa ra para dili mag-away ang threads
    ex.load_markets()
    rows = []
    # I-limit sa max 2 workers para dili mapuno ang 512MB RAM sa Render ug dili ma-timeout ang proxy
    safe_workers = min(workers, 2)
    with ThreadPoolExecutor(max_workers=safe_workers) as pool:
        futures = {pool.submit(scan_coin, ex, c, market, tf, fee): c for c in coins}
        for done, fut in enumerate(as_completed(futures), 1):
            coin = futures[fut]
            try:
                rows.append(fut.result())
            except Exception as e:
                print(f"[SCAN ERROR] {coin}: {e}", flush=True)
                rows.append({"coin": coin, "state": "error", "action": "—", "error": str(e), "score": 0.0})
            if on_progress:
                on_progress(done, len(coins), coin)
    return sort_rows(rows)
