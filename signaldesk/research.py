import argparse
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from .analyzer import Analyzer
from .backtest import PLAN_LABEL, PLANS, collect_setups, evaluate, first_index
from .config import Config
from .data import load, make_exchange
from .strategies import donchian, donchian_flow, flow_divergence, flow_filter

FLOW_FILTERED = "Current + flow filter"
STUDY_FEATURES = {
    "candle": "Last candle buy share → return of the NEXT candle",
    "flow": "Net buy/sell of last 20 candles → return 1 DAY later",
}

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"
OUT = ROOT / "research"
STABLES = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "USDE", "PYUSD", "USD1", "RLUSD"}
TF_BARS = {"5m": 10000, "15m": 6000, "1h": 5000, "4h": 3000, "1d": 1500}
CACHE_VERSION = "v2"
TRAIN_FRACTION = 0.65
CURRENT = "Current rules"
MIN_TRAIN_TRADES = 100
TOP_CANDIDATES = 5
PASS_T = 2.0


def universe(ex, n: int) -> list[str]:
    ex.load_markets()
    rows = []
    for sym, t in ex.fetch_tickers().items():
        m = ex.markets.get(sym)
        if not m or not m.get("swap") or not m.get("linear") or m.get("settle") != "USDT" or not m.get("active", True):
            continue
        info = m.get("info", {})
        if info.get("contractType") != "PERPETUAL" or info.get("underlyingType") != "COIN":
            continue
        if m["base"] in STABLES:
            continue
        rows.append((t.get("quoteVolume") or 0, m["base"]))
    return [base for _, base in sorted(rows, reverse=True)[:n]]


def cache_file(coin: str, tf: str, ex) -> Path:
    bars = TF_BARS[tf]
    path = CACHE / f"{coin}_{tf}_{bars}_{date.today():%Y%m%d}_{CACHE_VERSION}.pkl"
    if not path.exists():
        cfg = Config(timeframe=tf, bars=bars)
        md = load(coin, tf, cfg.market, bars, cfg.htf, cfg.htf_bars, ex=ex)
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(md))
    return path


def flow_study(a, first: int, last: int, split: int, per_day: int) -> dict:
    out = {}
    for name, x, horizon in (("candle", a.buy_ratio, 1), ("flow", a.flow_imb, per_day)):
        idx = np.arange(first, last - horizon + 1)
        xs = x[idx]
        ok = np.isfinite(xs)
        idx, xs = idx[ok], xs[ok]
        train = idx < split
        if train.sum() < 50:
            continue
        edges = np.quantile(xs[train], [0.2, 0.4, 0.6, 0.8])
        q = np.searchsorted(edges, xs, side="right")
        ret = (a.c[idx + horizon] - a.c[idx]) / a.c[idx] * 100
        for half, mask in (("train", train), ("test", ~train)):
            for k in range(5):
                sel = mask & (q == k)
                out[(name, half, k)] = [int(sel.sum()), float(ret[sel].sum()), int((ret[sel] > 0).sum())]
    return out


def run_job(coin: str, tf: str, path: str):
    md = pickle.loads(Path(path).read_bytes())
    cfg = Config(timeframe=tf, bars=TF_BARS[tf])
    if len(md.df) < cfg.ind.ema_long + 150:
        return coin, tf, 0.0, [], {}
    a = Analyzer(md, cfg)
    first, last = first_index(a), a.last_closed
    split = first + int(TRAIN_FRACTION * (last - first))
    times = md.df["time"].to_numpy()
    per_day = max(1, round(86_400_000 / (times[1] - times[0])))
    days = (times[last] - times[first]) / 86_400_000
    study = flow_study(a, first, last, split, per_day)
    rows = []
    base = collect_setups(a)
    strategies = (
        (CURRENT, base),
        (FLOW_FILTERED, flow_filter(a, base)),
        ("Donchian 20", donchian(a, 20)),
        ("Donchian 20 + flow", donchian_flow(a, 20)),
        ("Donchian 55", donchian(a, 55)),
        ("Flow divergence", flow_divergence(a)),
    )
    for name, signals in strategies:
        for t in evaluate(a, signals):
            k = t.signal_idx + per_day
            d = 1 if t.side == "LONG" else -1
            rows.append({
                "coin": coin,
                "tf": tf,
                "strategy": name,
                "kind": t.kind,
                "side": t.side,
                "half": "train" if t.signal_idx < split else "test",
                "direction": bool(np.sign(a.c[k] - a.c[t.signal_idx]) == d) if k <= last else None,
                "results": {p: (float(r), o) for p, (r, o, _) in t.results.items()},
            })
    return coin, tf, float(days), rows, study


def stats(rows: list, plan: str) -> dict | None:
    vals = [r["results"][plan] for r in rows if r["results"][plan][1] != "OPEN"]
    n = len(vals)
    if n < 2:
        return None
    R = np.array([v[0] for v in vals])
    wins = int((R > 0).sum())
    losses = n - wins
    avg_win = float(R[R > 0].mean()) if wins else 0.0
    avg_loss = float(-R[R <= 0].mean()) if losses else 0.0
    std = float(R.std(ddof=1))
    dirs = [r["direction"] for r in rows if r["direction"] is not None]
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "win_rate": wins / n * 100,
        "needed": avg_loss / (avg_win + avg_loss) * 100 if avg_win + avg_loss > 0 else float("nan"),
        "exp": float(R.mean()),
        "t": float(R.mean() / (std / math.sqrt(n))) if std > 0 else float("nan"),
        "total": float(R.sum()),
        "direction": float(np.mean(dirs) * 100) if dirs else float("nan"),
    }


STAT_COLS = ("Predictions", "Wins", "Losses", "Win rate", "Needed", "Avg R", "t", "Total R")


def stat_cells(s: dict | None) -> list[str]:
    if not s:
        return ["-"] * len(STAT_COLS)
    wr_color = "green" if s["win_rate"] > s["needed"] else "red"
    r_color = "green" if s["exp"] > 0 else "red"
    return [
        f"{s['n']:,}",
        f"[green]{s['wins']:,}[/]",
        f"[red]{s['losses']:,}[/]",
        f"[{wr_color}]{s['win_rate']:.1f}%[/]",
        f"{s['needed']:.1f}%",
        f"[{r_color}]{s['exp']:+.3f}[/]",
        f"{s['t']:+.1f}",
        f"[{r_color}]{s['total']:+,.0f}R[/]",
    ]


def make_table(title: str, label_cols: tuple) -> Table:
    t = Table(title=title, title_justify="left", title_style="bold", header_style="dim")
    for col in label_cols:
        t.add_column(col)
    for col in STAT_COLS:
        t.add_column(col, justify="right")
    return t


def select(rows, **kw) -> list:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def study_report(console: Console, study: dict, tfs: list) -> None:
    console.print(
        "[bold]0) Does buy/sell volume predict price?[/] Each candle is put in one of 5 groups by its buy/sell "
        "volume (Q1 = heaviest selling … Q5 = heaviest buying; group edges set on the training period per coin). "
        "Cells = average price change afterwards, % up in brackets. For a trade to profit, Q5−Q1 must clearly beat "
        "the round-trip fee (taker 0.10%, maker 0.04%).\n"
    )
    for feature, title in STUDY_FEATURES.items():
        t = Table(title=title, title_justify="left", title_style="bold", header_style="dim")
        t.add_column("TF")
        t.add_column("Period")
        for k, label in enumerate(("Q1 selling", "Q2", "Q3", "Q4", "Q5 buying")):
            t.add_column(label, justify="right")
        t.add_column("Q5−Q1", justify="right")
        t.add_column("Candles", justify="right")
        for tf in tfs:
            for half in ("train", "test"):
                cells, means, total = [], [], 0
                for k in range(5):
                    n, s, ups = study.get((tf, feature, half, k), [0, 0.0, 0])
                    total += n
                    if n:
                        mean = s / n
                        means.append(mean)
                        cells.append(f"{mean:+.3f}% ({ups / n * 100:.0f}%)")
                    else:
                        means.append(float("nan"))
                        cells.append("-")
                spread = means[4] - means[0]
                color = "green" if spread > 0.1 else "red" if spread < -0.1 else "yellow"
                t.add_row(tf if half == "train" else "", half, *cells,
                          f"[{color}]{spread:+.3f}%[/]" if np.isfinite(spread) else "-", f"{total:,}")
            t.add_section()
        console.print(t)
    console.print()


def head_to_head(console: Console, rows: list, tfs: list) -> None:
    plan = "TP2"
    t = Table(
        title=f"Does adding buy/sell volume improve OUR code? Current rules vs current rules + flow filter "
              f"(keep only trades where the last {20} candles' net volume agrees). Exit at {plan}, all data.",
        title_justify="left", title_style="bold", header_style="dim",
    )
    for col in ("TF", "Version", "Predictions", "Wins", "Losses", "Win rate", "Needed", "Avg R", "Test-period avg R"):
        t.add_column(col, justify="left" if col in ("TF", "Version") else "right")
    for tf in tfs:
        for name in (CURRENT, FLOW_FILTERED):
            group = select(rows, strategy=name, tf=tf)
            s = stats(group, plan)
            s_test = stats(select(group, half="test"), plan)
            if not s:
                continue
            wr = "green" if s["win_rate"] > s["needed"] else "red"
            rc = "green" if s["exp"] > 0 else "red"
            tc = "green" if s_test and s_test["exp"] > 0 else "red"
            t.add_row(
                tf if name == CURRENT else "", name, f"{s['n']:,}", f"[green]{s['wins']:,}[/]", f"[red]{s['losses']:,}[/]",
                f"[{wr}]{s['win_rate']:.1f}%[/]", f"{s['needed']:.1f}%", f"[{rc}]{s['exp']:+.3f}[/]",
                f"[{tc}]{s_test['exp']:+.3f}[/]" if s_test else "-",
            )
        t.add_section()
    console.print(t)
    console.print()


def report(console: Console, rows: list, days: dict, tfs: list, coins: list) -> None:
    console.print(
        "[dim]Win = trade closed with profit after fees. Needed = win rate required to break even with this "
        "exit's average win/loss size. Avg R = average result per trade in units of risk (1R = the stop-loss "
        "amount). t ≥ 2 means unlikely to be luck.[/]\n"
    )

    t = make_table("1) CURRENT CODE — every prediction it made (all data, taker fee 0.05%/side)", ("TF", "Days", "Exit"))
    for tf in tfs:
        cur = select(rows, strategy=CURRENT, tf=tf)
        if not cur:
            continue
        span = f"{np.median(days[tf]):.0f}"
        for k, plan in enumerate(PLANS):
            t.add_row(tf if k == 0 else "", span if k == 0 else "", PLAN_LABEL[plan], *stat_cells(stats(cur, plan)))
        t.add_section()
    console.print(t)

    d = Table(title="Direction check — was the predicted direction right 1 day later?", title_justify="left",
              title_style="bold", header_style="dim")
    for col in ("TF", "Predictions", "Right", "Wrong", "Accuracy"):
        d.add_column(col, justify="left" if col == "TF" else "right")
    for tf in tfs:
        dirs = [r["direction"] for r in select(rows, strategy=CURRENT, tf=tf) if r["direction"] is not None]
        if dirs:
            right = sum(dirs)
            d.add_row(tf, f"{len(dirs):,}", f"{right:,}", f"{len(dirs) - right:,}", f"{right / len(dirs) * 100:.1f}%")
    console.print(d)
    console.print("[dim]A coin flip is 50%. Anything near 50% means the direction calls carry no information.[/]\n")

    candidates = []
    for strategy in sorted({r["strategy"] for r in rows}):
        for tf in tfs:
            train = select(rows, strategy=strategy, tf=tf, half="train")
            for plan in PLANS:
                s = stats(train, plan)
                if s and s["n"] >= MIN_TRAIN_TRADES and np.isfinite(s["t"]):
                    candidates.append(((strategy, tf, plan), s))
    candidates.sort(key=lambda x: x[1]["t"], reverse=True)

    t = make_table(
        f"2) TRAINING period (first {TRAIN_FRACTION:.0%} of each coin's history) — {len(candidates)} combinations tried, top 12 by t",
        ("Strategy", "TF", "Exit"),
    )
    for (strategy, tf, plan), s in candidates[:12]:
        t.add_row(strategy, tf, plan, *stat_cells(s))
    console.print(t)

    picked = candidates[:TOP_CANDIDATES]
    t = make_table(
        f"3) TEST period (last {1 - TRAIN_FRACTION:.0%}, never used for choosing) — the top {len(picked)} from training",
        ("Strategy", "TF", "Exit", "Train avg R"),
    )
    t.add_column("Verdict")
    passed = []
    for (strategy, tf, plan), s_train in picked:
        s_test = stats(select(rows, strategy=strategy, tf=tf, half="test"), plan)
        ok = bool(s_test and s_test["exp"] > 0 and s_test["t"] >= PASS_T)
        if ok:
            passed.append((strategy, tf, plan))
        verdict = "[green]PASS[/]" if ok else (
            "[yellow]positive but could be luck[/]" if s_test and s_test["exp"] > 0 else "[red]FAIL[/]"
        )
        t.add_row(strategy, tf, plan, f"{s_train['exp']:+.3f}", *stat_cells(s_test), verdict)
    console.print(t)

    if picked:
        strategy, tf, plan = picked[0][0]
        test_rows = select(rows, strategy=strategy, tf=tf, half="test")
        t = make_table(f"4) Per coin, TEST period — {strategy} {tf} exit {plan}", ("Coin",))
        positive = 0
        for coin in coins:
            s = stats(select(test_rows, coin=coin), plan)
            if s:
                positive += s["exp"] > 0
                t.add_row(coin, *stat_cells(s))
        console.print(t)
        console.print(f"[dim]{positive} of {len(coins)} coins were positive in the test period.[/]\n")

    if passed:
        console.print(f"[bold green]Passed out-of-sample:[/] {', '.join(' / '.join(p) for p in passed)}")
    else:
        console.print("[bold red]Nothing passed the out-of-sample test.[/]")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="signaldesk.research", description="Win/loss scoreboard and train/test research.")
    ap.add_argument("--coins", type=int, default=20, help="top N USDT perpetuals by 24h volume")
    ap.add_argument("--tfs", default="5m,15m,1h,4h,1d")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args(argv)
    tfs = [x.strip() for x in args.tfs.split(",") if x.strip() in TF_BARS]

    console = Console(record=True, width=170)
    ex = make_exchange("futures")
    coins = universe(ex, args.coins)
    console.print(f"Universe — top {len(coins)} USDT perpetuals by 24h volume: {', '.join(coins)}")

    jobs = []
    for tf in tfs:
        for coin in coins:
            try:
                jobs.append((coin, tf, str(cache_file(coin, tf, ex))))
            except Exception as e:
                console.print(f"[yellow]skip {coin} {tf}: {e}[/]")
    console.print(f"Data ready: {len(jobs)} coin/timeframe sets. Running with {args.workers} workers…")

    rows, days, study = [], {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, *job) for job in jobs]
        for f in as_completed(futures):
            coin, tf, span, r, s = f.result()
            rows += r
            if span:
                days.setdefault(tf, []).append(span)
            for key, (n, total, ups) in s.items():
                acc = study.setdefault((tf, *key), [0, 0.0, 0])
                acc[0] += n
                acc[1] += total
                acc[2] += ups

    console.print(f"Simulated {len(rows):,} trades.\n")
    study_report(console, study, tfs)
    head_to_head(console, rows, tfs)
    report(console, rows, days, tfs, coins)

    OUT.mkdir(exist_ok=True)
    out = OUT / f"{date.today():%Y-%m-%d}-research.txt"
    out.write_text(console.export_text(), encoding="utf-8")
    console.print(f"\n[dim]Saved to {out}[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
