import argparse
import sys

from rich.console import Console

from .analyzer import Analyzer
from .config import HTF_MAP, Config
from .data import load, make_exchange
from .report import render, summary_table


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser(prog="signaldesk", description="Technical-analysis trade guide for Binance coins.")
    ap.add_argument("symbols", nargs="+", help="coins to analyze, e.g. SOL BTCUSDT ETH/USDT")
    ap.add_argument("-t", "--timeframe", default="15m", choices=list(HTF_MAP))
    ap.add_argument("-m", "--market", default="futures", choices=["futures", "spot"])
    ap.add_argument("--bars", type=int, default=3000, help="candles to load (default 3000)")
    ap.add_argument("-b", "--backtest", action="store_true", help="show the full backtest for each coin")
    ap.add_argument("--fee", type=float, help="fee %% per side used in PnL and backtest (taker 0.05, maker 0.02)")
    ap.add_argument("--balance", type=float, help="account balance in USDT")
    ap.add_argument("--risk", type=float, help="max risk per trade, %% of balance")
    ap.add_argument("--margin", type=float, help="margin per trade in USDT")
    ap.add_argument("--mmr", type=float, help="maintenance margin rate %%")
    ap.add_argument("--max-lev", type=int, help="highest leverage the tool may suggest (default 10)")
    args = ap.parse_args(argv)

    cfg = Config(market=args.market, timeframe=args.timeframe, bars=args.bars)
    for name, attr in (("balance", "balance"), ("risk", "risk_pct"), ("margin", "margin"), ("mmr", "mmr_pct"),
                       ("fee", "taker_fee_pct"), ("max_lev", "max_leverage")):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg.risk, attr, value)

    console = Console()
    ex = make_exchange(cfg.market)
    failed = 0
    done = []
    for raw in args.symbols:
        try:
            with console.status(f"Analyzing {raw.upper()} {cfg.timeframe}…"):
                md = load(raw, cfg.timeframe, cfg.market, cfg.bars, cfg.htf, cfg.htf_bars, ex=ex)
                if len(md.df) < cfg.ind.ema_long + 30:
                    raise ValueError(f"only {len(md.df)} candles — too new for {cfg.timeframe}, try a lower timeframe")
                analyzer = Analyzer(md, cfg)
                _ = analyzer.backtest
            render(console, analyzer, show_backtest=args.backtest)
            done.append(analyzer)
        except Exception as e:
            failed += 1
            console.print(f"[red]{raw.upper()}: {e}[/red]")
    if args.backtest and len(done) > 1:
        summary_table(console, done)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
