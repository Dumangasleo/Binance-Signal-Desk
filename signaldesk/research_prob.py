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
from .backtest import first_index
from .config import Config
from .data import make_exchange
from .mathfeatures import LABELS
from .probmodel import (
    FEATURE_NAMES, HORIZON, INTERACTIONS, SL_ATR, TP_MULTIPLES, design, expected_r, feature_frame,
    fit_logit, label, p_tp_first, save_models,
)
from .research import OUT, ROOT, TF_BARS, TRAIN_FRACTION, cache_file, universe

MODELS = ROOT / "models"
EV_MARGIN = 0.05
RULES = (
    ("Best EV ≥ +0.05R", 0.0),
    ("P ≥ 70% and EV ≥ +0.05R", 0.70),
    ("P ≥ 80% and EV ≥ +0.05R", 0.80),
)
BUCKETS = (0.4, 0.5, 0.6, 0.7, 0.8)
PASS_T = 2.0


def prob_job(coin: str, tf: str, path: str):
    md = pickle.loads(Path(path).read_bytes())
    cfg = Config(timeframe=tf, bars=TF_BARS[tf])
    if len(md.df) < cfg.ind.ema_long + 200:
        return None
    a = Analyzer(md, cfg)
    n = a.last_closed + 1
    horizon = HORIZON[tf]
    fee = cfg.risk.taker_fee_pct / 100
    first = first_index(a) + 100
    split = first + int(TRAIN_FRACTION * (n - 1 - first))
    f = feature_frame(a)
    o, h, l, c, atr = a.o[:n], a.h[:n], a.l[:n], a.c[:n], a.atr[:n]

    m = n - horizon
    if m <= first + 50:
        return None
    idx = np.arange(first, m)
    X = {d: design(f, d)[:n][idx] for d in (1, -1)}
    ok = np.isfinite(X[1]).all(1) & np.isfinite(atr[idx]) & (atr[idx] > 0)
    idx = idx[ok]
    X = {d: X[d][ok] for d in X}
    labels = {}
    for d in (1, -1):
        for k in TP_MULTIPLES:
            win, r, exit_bar = label(o, h, l, c, atr, d, k, horizon, fee)
            labels[(d, k)] = (win[idx], r[idx], exit_bar[idx])
    fee_r = 2 * fee * c[idx] / (SL_ATR * atr[idx])
    return {
        "coin": coin, "tf": tf, "idx": idx, "split": split, "horizon": horizon,
        "X": X, "labels": labels, "fee_r": fee_r,
        "days": float((md.df["time"].iat[n - 1] - md.df["time"].iat[first]) / 86_400_000),
    }


def train_models(jobs: list) -> dict:
    models = {}
    for k in TP_MULTIPLES:
        xs, ys = [], []
        for j in jobs:
            train = j["idx"] < j["split"] - j["horizon"]
            for d in (1, -1):
                xs.append(j["X"][d][train])
                ys.append(j["labels"][(d, k)][0][train])
        models[k] = fit_logit(np.vstack(xs), np.concatenate(ys))
    return models


def predict_all(jobs: list, models: dict) -> None:
    for j in jobs:
        j["P"] = {(d, k): models[k].predict(j["X"][d]) for d in (1, -1) for k in TP_MULTIPLES}


def simulate(j: dict, half: str, min_p: float) -> list:
    mask = j["idx"] < j["split"] - j["horizon"] if half == "train" else j["idx"] >= j["split"]
    busy = -1
    trades = []
    for pos in np.flatnonzero(mask):
        i = j["idx"][pos]
        if i <= busy:
            continue
        best = None
        for d in (1, -1):
            for k in TP_MULTIPLES:
                p = j["P"][(d, k)][pos]
                ev = expected_r(p, k, j["fee_r"][pos])
                if ev >= EV_MARGIN and p >= min_p and (best is None or ev > best[0]):
                    best = (ev, d, k, p)
        if best is None:
            continue
        _, d, k, p = best
        win, r, exit_bar = (arr[pos] for arr in j["labels"][(d, k)])
        if not np.isfinite(r):
            continue
        trades.append((float(r), bool(r > 0), d, k, float(p)))
        busy = exit_bar
    return trades


def summarize(trades: list) -> dict | None:
    if len(trades) < 2:
        return None
    R = np.array([t[0] for t in trades])
    wins = int((R > 0).sum())
    losses = len(R) - wins
    avg_win = float(R[R > 0].mean()) if wins else 0.0
    avg_loss = float(-R[R <= 0].mean()) if losses else 0.0
    std = float(R.std(ddof=1))
    return {
        "n": len(R), "wins": wins, "losses": losses, "win_rate": wins / len(R) * 100,
        "needed": avg_loss / (avg_win + avg_loss) * 100 if avg_win + avg_loss else float("nan"),
        "exp": float(R.mean()), "t": float(R.mean() / (std / math.sqrt(len(R)))) if std > 0 else float("nan"),
        "total": float(R.sum()), "avg_p": float(np.mean([t[4] for t in trades]) * 100),
    }


def stat_cells(s: dict | None) -> list:
    if not s:
        return ["0", "-", "-", "-", "-", "-", "-", "-"]
    wc = "green" if s["win_rate"] > s["needed"] else "red"
    rc = "green" if s["exp"] > 0 else "red"
    return [
        f"{s['n']:,}", f"[green]{s['wins']:,}[/]", f"[red]{s['losses']:,}[/]", f"[{wc}]{s['win_rate']:.1f}%[/]",
        f"{s['needed']:.1f}%", f"[{rc}]{s['exp']:+.3f}[/]", f"{s['t']:+.1f}", f"[{rc}]{s['total']:+,.0f}R[/]",
    ]


def math_intro(console: Console) -> None:
    t = Table(title="The math: chance that TP is hit before SL when the market has NO edge (random walk)",
              title_justify="left", title_style="bold", header_style="dim")
    for col in ("TP distance", "Win rate", "Average result per trade (before fees)"):
        t.add_column(col, justify="right")
    for k in (0.25, 0.5, 1.0, 2.0, 3.0):
        p = p_tp_first(0.0, 1.0, k, 1.0)
        t.add_row(f"{k:g} × SL", f"{p * 100:.1f}%", f"{p * k - (1 - p):+.2f}R")
    console.print(t)
    console.print(
        "[dim]P(TP first) = SL/(TP+SL) when drift μ = 0; with drift: (e^{2μ·SL/σ²} − 1)/(e^{2μ·SL/σ²} − e^{−2μ·TP/σ²}). "
        "A high win rate alone is free (move the TP closer); profit needs real drift. The engine below looks for it.[/]\n"
    )


def calibration(console: Console, jobs_by_tf: dict) -> None:
    t = Table(title="Calibration on the TEST period — when the engine says X%, how often did TP actually come first?",
              title_justify="left", title_style="bold", header_style="dim")
    t.add_column("TF")
    t.add_column("TP")
    edges = (0.0,) + BUCKETS + (1.01,)
    for lo, hi in zip(edges[:-1], edges[1:]):
        t.add_column(f"said {lo * 100:.0f}–{min(hi, 1) * 100:.0f}%", justify="right")
    for tf, jobs in jobs_by_tf.items():
        for k in TP_MULTIPLES:
            ps, ys = [], []
            for j in jobs:
                test = j["idx"] >= j["split"]
                for d in (1, -1):
                    ps.append(j["P"][(d, k)][test])
                    ys.append(j["labels"][(d, k)][0][test])
            p, y = np.concatenate(ps), np.concatenate(ys)
            cells = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (p >= lo) & (p < hi)
                cells.append(f"{y[sel].mean() * 100:.0f}% (n={sel.sum():,})" if sel.sum() >= 30 else f"n={sel.sum()}")
            t.add_row(tf if k == TP_MULTIPLES[0] else "", f"{k:g}×SL", *cells)
        t.add_section()
    console.print(t)
    console.print("[dim]Well calibrated = the actual % sits inside the bucket. Random walk baseline: 0.5×SL 67%, 1×SL 50%, 2×SL 33%.[/]\n")


def rules_table(console: Console, jobs_by_tf: dict) -> list:
    t = Table(title="Trading with the engine — one trade at a time per coin, taker fees included",
              title_justify="left", title_style="bold", header_style="dim")
    for col in ("TF", "Rule", "Train avg R", "Train win%"):
        t.add_column(col, justify="left" if col in ("TF", "Rule") else "right")
    for col in ("Test trades", "Wins", "Losses", "Win rate", "Needed", "Avg R", "t", "Total R"):
        t.add_column(col, justify="right")
    t.add_column("Verdict")
    results = []
    for tf, jobs in jobs_by_tf.items():
        for name, min_p in RULES:
            train = summarize([x for j in jobs for x in simulate(j, "train", min_p)])
            test_trades = [x for j in jobs for x in simulate(j, "test", min_p)]
            test = summarize(test_trades)
            ok = bool(test and test["exp"] > 0 and test["t"] >= PASS_T)
            verdict = "[green]PASS[/]" if ok else "[yellow]positive, could be luck[/]" if test and test["exp"] > 0 else "[red]FAIL[/]" if test else "[dim]no trades[/]"
            t.add_row(
                tf if name == RULES[0][0] else "", name,
                f"{train['exp']:+.3f}" if train else "-", f"{train['win_rate']:.0f}%" if train else "-",
                *stat_cells(test), verdict,
            )
            results.append((tf, name, min_p, test, ok))
        t.add_section()
    console.print(t)
    return results


def weights_table(console: Console, tf: str, model) -> None:
    t = Table(title=f"What the engine learned ({tf}, TP = 1×SL) — weight per feature on standardised inputs",
              title_justify="left", title_style="bold", header_style="dim")
    for col in ("Feature", "Weight", "Meaning"):
        t.add_column(col, justify="right" if col == "Weight" else "left")
    coef = model.coef[1:]
    for name, w in sorted(zip(FEATURE_NAMES, coef), key=lambda x: -abs(x[1]))[:10]:
        base = name.split("×")
        label = LABELS.get(name, " × ".join(LABELS.get(b, b) for b in base))
        meaning = "higher → more likely to win in the trade's direction" if w > 0 else "higher → less likely to win"
        t.add_row(label, f"{w:+.3f}", meaning)
    console.print(t)


def per_coin(console: Console, jobs: list, tf: str, name: str, min_p: float) -> None:
    t = Table(title=f"Per coin, TEST period — {tf} · {name}", title_justify="left", title_style="bold", header_style="dim")
    t.add_column("Coin")
    for col in ("Trades", "Wins", "Losses", "Win rate", "Needed", "Avg R", "t", "Total R"):
        t.add_column(col, justify="right")
    positive = 0
    for j in sorted(jobs, key=lambda x: x["coin"]):
        s = summarize(simulate(j, "test", min_p))
        if s:
            positive += s["exp"] > 0
        t.add_row(j["coin"], *stat_cells(s))
    console.print(t)
    console.print(f"[dim]{positive} of {len(jobs)} coins positive.[/]\n")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="signaldesk.research_prob", description="Probability engine research (train/test).")
    ap.add_argument("--coins", type=int, default=20)
    ap.add_argument("--tfs", default="15m,1h,4h,1d")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args(argv)
    tfs = [x.strip() for x in args.tfs.split(",") if x.strip() in TF_BARS]

    console = Console(record=True, width=180)
    ex = make_exchange("futures")
    coins = universe(ex, args.coins)
    console.print(f"Universe ({len(coins)}): {', '.join(coins)}")
    jobs = [(coin, tf, str(cache_file(coin, tf, ex))) for tf in tfs for coin in coins]
    console.print(f"Building features and labels for {len(jobs)} coin/timeframe sets…\n")

    jobs_by_tf = {tf: [] for tf in tfs}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(prob_job, *job) for job in jobs]):
            r = f.result()
            if r:
                jobs_by_tf[r["tf"]].append(r)

    math_intro(console)
    models_by_tf = {}
    for tf, jobs in jobs_by_tf.items():
        if not jobs:
            continue
        models = train_models(jobs)
        predict_all(jobs, models)
        models_by_tf[tf] = models
        save_models(MODELS / f"prob_{tf}.json", tf, models)
        rows = sum(len(j["idx"]) for j in jobs) * 2
        console.print(f"[dim]{tf}: {len(jobs)} coins, {rows:,} labelled long/short situations, horizon {HORIZON[tf]} candles, SL {SL_ATR}×ATR.[/]")
    console.print()

    jobs_by_tf = {tf: j for tf, j in jobs_by_tf.items() if j}
    calibration(console, jobs_by_tf)
    results = rules_table(console, jobs_by_tf)

    best_tf = max(models_by_tf, key=lambda tf: max((r[3]["exp"] if r[3] else -9) for r in results if r[0] == tf))
    weights_table(console, best_tf, models_by_tf[best_tf][1.0])
    best = max((r for r in results if r[3]), key=lambda r: r[3]["exp"], default=None)
    if best:
        per_coin(console, jobs_by_tf[best[0]], best[0], best[1], best[2])
    passed = [f"{r[0]} · {r[1]}" for r in results if r[4]]
    console.print("[bold green]Passed out-of-sample:[/] " + ", ".join(passed) if passed else "[bold red]Nothing passed the out-of-sample test.[/]")

    OUT.mkdir(exist_ok=True)
    out = OUT / f"{date.today():%Y-%m-%d}-probability-engine.txt"
    out.write_text(console.export_text(), encoding="utf-8")
    console.print(f"\n[dim]Saved to {out}; models in {MODELS}[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
