import argparse
import math
import pickle
import sys
from datetime import date

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from .data import fetch_ohlcv, make_exchange, normalize_symbol
from .research import CACHE, OUT

DEFAULT_COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "LINK", "LTC", "TRX", "AVAX", "DOT"]
SPOT_FEE = 0.001
MA_FAST, MA_SLOW = 50, 200
MOM_DAYS = 90
TOP_N = 3
YEAR = 365
MIN_DAYS = MA_SLOW + 60


def load_closes(coins: list[str], ex, console: Console) -> pd.DataFrame:
    ex.load_markets()
    series = {}
    for coin in coins:
        path = CACHE / f"invest_{coin}_{date.today():%Y%m%d}.pkl"
        if path.exists():
            df = pickle.loads(path.read_bytes())
        else:
            symbol = normalize_symbol(coin, "spot")
            if symbol not in ex.markets:
                console.print(f"[yellow]{coin}: not on Binance spot, skipped[/]")
                continue
            df = fetch_ohlcv(ex, symbol, "1d", 4000, "spot")
            CACHE.mkdir(exist_ok=True)
            path.write_bytes(pickle.dumps(df))
        df = df[df["closed"]]
        if len(df) < MIN_DAYS:
            console.print(f"[yellow]{coin}: only {len(df)} days of history, skipped[/]")
            continue
        index = pd.to_datetime(df["time"].to_numpy(), unit="ms").normalize()
        series[coin] = pd.Series(df["close"].to_numpy(), index=index)
    return pd.DataFrame(series).sort_index()


def metrics(r: pd.Series, exposure: pd.Series | None = None) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    std = r.std()
    return {
        "start": r.index[0],
        "total": eq.iloc[-1] - 1,
        "cagr": eq.iloc[-1] ** (YEAR / len(r)) - 1,
        "max_dd": float((1 - eq / eq.cummax()).max()),
        "vol": std * math.sqrt(YEAR),
        "sharpe": r.mean() / std * math.sqrt(YEAR) if std > 0 else float("nan"),
        "exposure": float(exposure.mean()) if exposure is not None else 1.0,
    }


def coin_strategies(close: pd.Series) -> dict:
    close = close.dropna()
    ret = close.pct_change()
    fast = close.rolling(MA_FAST).mean()
    slow = close.rolling(MA_SLOW).mean()
    start = slow.first_valid_index()
    positions = {
        "Buy & hold": pd.Series(1.0, index=close.index),
        "200-day MA filter": (close > slow).astype(float),
        "Golden cross 50/200": (fast > slow).astype(float),
    }
    out = {}
    for name, pos in positions.items():
        held = pos.shift(1)
        trades = pos.diff().abs().shift(1).fillna(0)
        strat = (held * ret - SPOT_FEE * trades).loc[start:].iloc[1:]
        out[name] = (strat, held.loc[strat.index])
    return out


def month_ends(index: pd.DatetimeIndex) -> set:
    s = pd.Series(index, index=index)
    return set(s.groupby([index.year, index.month]).max())


def simulate_portfolio(rets: pd.DataFrame, targets: dict) -> tuple[pd.Series, pd.Series]:
    R = rets.fillna(0).to_numpy()
    w = np.zeros(R.shape[1])
    out, exposure = [], []
    for t, day in enumerate(rets.index):
        pr = float(w @ R[t])
        if 1 + pr > 0:
            w = w * (1 + R[t]) / (1 + pr)
        turnover = 0.0
        if day in targets:
            new = targets[day]
            turnover = float(np.abs(new - w).sum())
            w = new
        out.append((1 + pr) * (1 - SPOT_FEE * turnover) - 1)
        exposure.append(float(w.sum()))
    return pd.Series(out, index=rets.index), pd.Series(exposure, index=rets.index)


def basket_strategies(closes: pd.DataFrame) -> dict:
    rets = closes.pct_change()
    slow = closes.rolling(MA_SLOW).mean()
    mom = closes / closes.shift(MOM_DAYS) - 1
    eligible = slow.notna()
    cols = list(closes.columns)
    ends = sorted(d for d in month_ends(closes.index) if eligible.loc[d].any())
    btc_on = (closes["BTC"] > slow["BTC"]) if "BTC" in closes else None

    def equal(day):
        ok = eligible.loc[day].to_numpy()
        return ok / ok.sum()

    def rotation(day, btc_filter):
        if btc_filter and btc_on is not None and not bool(btc_on.loc[day]):
            return np.zeros(len(cols))
        ok = eligible.loc[day] & (closes.loc[day] > slow.loc[day]) & (mom.loc[day] > 0)
        picks = mom.loc[day][ok].sort_values(ascending=False).index[:TOP_N]
        return np.array([1 / TOP_N if c in picks else 0.0 for c in cols])

    start = ends[0]
    out = {}
    for name, fn in (
        ("Equal-weight basket (monthly rebalance)", equal),
        (f"Momentum rotation top {TOP_N}", lambda d: rotation(d, False)),
        (f"Momentum rotation top {TOP_N} + BTC risk-off", lambda d: rotation(d, True)),
    ):
        r, exp = simulate_portfolio(rets.loc[start:], {d: fn(d) for d in ends})
        out[name] = (r.iloc[1:], exp.iloc[1:])
    return out


def irr(flows: list, final_value: float, end) -> float:
    times = np.array([(end - d).days / YEAR for d, _ in flows])
    amounts = np.array([a for _, a in flows])

    def npv(rate):
        return float((amounts * (1 + rate) ** times).sum() - final_value)

    def slope(rate):
        return float((amounts * times * (1 + rate) ** (times - 1)).sum())

    rate = 0.1
    for _ in range(50):
        f, g = npv(rate), slope(rate)
        if g == 0:
            break
        nxt = rate - f / g
        if not np.isfinite(nxt) or nxt <= -0.99:
            break
        if abs(nxt - rate) < 1e-10:
            return nxt
        rate = nxt
    lo, hi = -0.99, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def dca_multiplier(price: float, sma: float) -> float:
    if not np.isfinite(sma):
        return 1.0
    if price < sma:
        return 2.0
    if price > 1.5 * sma:
        return 0.5
    return 1.0


def dca(close: pd.Series, weekly: float, smart: bool) -> dict:
    close = close.dropna()
    sma = close.rolling(MA_SLOW).mean()
    start = sma.first_valid_index()
    days = close.loc[start:]
    buy_days = set(days.index[::7])
    units = invested = 0.0
    worst = 0.0
    flows = []
    for day, price in days.items():
        if day in buy_days:
            amount = weekly * (dca_multiplier(price, sma.loc[day]) if smart else 1.0)
            units += amount * (1 - SPOT_FEE) / price
            invested += amount
            flows.append((day, amount))
        if invested:
            worst = min(worst, units * price / invested - 1)
    final = units * days.iloc[-1]
    return {
        "start": start, "invested": invested, "final": final, "multiple": final / invested,
        "irr": irr(flows, final, days.index[-1]), "worst": worst,
    }


def today(closes: pd.DataFrame, weekly: float) -> list[dict]:
    rows = []
    per_coin = weekly / max(1, len(closes.columns))
    for coin in closes.columns:
        c = closes[coin].dropna()
        price = c.iloc[-1]
        slow = c.rolling(MA_SLOW).mean()
        fast = c.rolling(MA_FAST).mean()
        mayer = (c / slow).dropna()
        mult = dca_multiplier(price, slow.iloc[-1])
        rows.append({
            "coin": coin,
            "price": price,
            "sma": slow.iloc[-1],
            "mayer": mayer.iloc[-1],
            "mayer_pct": float((mayer < mayer.iloc[-1]).mean() * 100),
            "from_ath": price / c.max() - 1,
            "mom90": price / c.iloc[-MOM_DAYS - 1] - 1,
            "ret1y": price / c.iloc[-YEAR - 1] - 1 if len(c) > YEAR else float("nan"),
            "vol": c.pct_change().tail(90).std() * math.sqrt(YEAR),
            "trend": price > slow.iloc[-1],
            "golden": fast.iloc[-1] > slow.iloc[-1],
            "mult": mult,
            "buy": per_coin * mult,
        })
    return rows


def pct(x: float, signed: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def money(x: float) -> str:
    return f"{x:,.2f}" if x < 1000 else f"{x:,.0f}"


def price_fmt(x: float) -> str:
    return f"{x:,.2f}" if x >= 1 else f"{x:.5f}"


def render_today(console: Console, rows: list, weekly: float, closes: pd.DataFrame) -> None:
    t = Table(title=f"TODAY — long-term view (spot, daily closes up to {closes.index[-1]:%Y-%m-%d})",
              title_justify="left", title_style="bold", header_style="dim")
    for col in ("Coin", "Price", "200-day MA", "Mayer", "Mayer rank", "From ATH", "90d", "1y", "Volatility", "Trend filter", "Smart DCA", "This week"):
        t.add_column(col, justify="left" if col in ("Coin", "Trend filter") else "right")
    for r in rows:
        trend = "[green]IN — hold/buy[/]" if r["trend"] else "[red]OUT — cash, wait[/]"
        mult_color = "green" if r["mult"] > 1 else "yellow" if r["mult"] < 1 else "white"
        rank_color = "green" if r["mayer_pct"] < 25 else "red" if r["mayer_pct"] > 85 else "white"
        t.add_row(
            r["coin"], price_fmt(r["price"]), price_fmt(r["sma"]), f"{r['mayer']:.2f}",
            f"[{rank_color}]{r['mayer_pct']:.0f}%[/]", pct(r["from_ath"]), pct(r["mom90"]), pct(r["ret1y"]),
            pct(r["vol"], False), trend, f"[{mult_color}]{r['mult']:g}×[/]", f"{r['buy']:,.2f}",
        )
    console.print(t)
    total = sum(r["buy"] for r in rows)
    console.print(
        f"[dim]Mayer = price ÷ 200-day MA. Mayer rank = % of this coin's past days with a LOWER Mayer "
        f"(low = historically cheap vs trend, high = stretched). Smart DCA: 2× below the 200-day MA, 0.5× when price > 1.5× MA. "
        f"Weekly budget {weekly:g} USDT split equally, adjusted by the multiplier → this week {total:,.2f} USDT.[/]\n"
    )


def render_rotation(console: Console, closes: pd.DataFrame) -> None:
    slow = closes.rolling(MA_SLOW).mean().iloc[-1]
    last = closes.iloc[-1]
    mom = closes.iloc[-1] / closes.iloc[-MOM_DAYS - 1] - 1
    ok = (last > slow) & (mom > 0) & slow.notna()
    picks = mom[ok].sort_values(ascending=False).index[:TOP_N].tolist()
    btc_on = "BTC" in closes and last["BTC"] > slow["BTC"]
    if "BTC" in closes and not btc_on:
        console.print(f"[bold]Momentum rotation now:[/] [red]BTC is below its 200-day MA → risk-off, hold cash[/] "
                      f"(without the BTC filter it would hold: {', '.join(picks) or 'nothing'})\n")
    elif picks:
        console.print(f"[bold]Momentum rotation now:[/] hold [green]{', '.join(picks)}[/] at {100 / TOP_N:.0f}% each "
                      f"(cash for any empty slot). Re-check at month end.\n")
    else:
        console.print("[bold]Momentum rotation now:[/] no coin is above its 200-day MA with positive 90-day momentum → cash\n")


def strategy_table(title: str, items: list) -> Table:
    t = Table(title=title, title_justify="left", title_style="bold", header_style="dim")
    for col in ("Strategy", "Since", "Total return", "Per year (CAGR)", "Max drawdown", "Volatility", "Sharpe", "Time invested"):
        t.add_column(col, justify="left" if col in ("Strategy", "Since") else "right")
    for name, m in items:
        cc = "green" if m["cagr"] > 0 else "red"
        dc = "red" if m["max_dd"] > 0.6 else "yellow" if m["max_dd"] > 0.4 else "green"
        t.add_row(name, f"{m['start']:%Y-%m}", pct(m["total"]), f"[{cc}]{pct(m['cagr'])}[/]", f"[{dc}]-{m['max_dd'] * 100:.0f}%[/]",
                  pct(m["vol"], False), f"{m['sharpe']:.2f}", f"{m['exposure'] * 100:.0f}%")
    return t


def per_coin_table(closes: pd.DataFrame) -> Table:
    names = ("Buy & hold", "200-day MA filter", "Golden cross 50/200")
    t = Table(title="Per coin — buy & hold vs trend filters (CAGR / max drawdown)", title_justify="left",
              title_style="bold", header_style="dim")
    t.add_column("Coin")
    t.add_column("Since")
    for n in names:
        t.add_column(n, justify="right")
    t.add_column("Filter cut the drawdown by", justify="right")
    for coin in closes.columns:
        res = {n: metrics(r, e) for n, (r, e) in coin_strategies(closes[coin]).items()}
        cells = []
        for n in names:
            m = res[n]
            cc = "green" if m["cagr"] > 0 else "red"
            cells.append(f"[{cc}]{pct(m['cagr'])}[/] / -{m['max_dd'] * 100:.0f}%")
        cut = res["Buy & hold"]["max_dd"] - res["200-day MA filter"]["max_dd"]
        t.add_row(coin, f"{res['Buy & hold']['start']:%Y-%m}", *cells, f"{cut * 100:.0f} pts")
    return t


def dca_table(closes: pd.DataFrame, weekly: float) -> Table:
    t = Table(title=f"DCA — {weekly:g} USDT every week into each coin (smart DCA: 2× below 200-day MA, 0.5× above 1.5× MA)",
              title_justify="left", title_style="bold", header_style="dim")
    for col in ("Coin", "Since", "Plain: put in", "Plain: worth now", "Plain: ×", "Plain: IRR/yr", "Plain: worst point",
                "Smart: put in", "Smart: worth now", "Smart: ×", "Smart: IRR/yr", "Smart: worst point"):
        t.add_column(col, justify="left" if col in ("Coin", "Since") else "right")
    for coin in closes.columns:
        p = dca(closes[coin], weekly, False)
        s = dca(closes[coin], weekly, True)
        cells = []
        for d in (p, s):
            mc = "green" if d["multiple"] > 1 else "red"
            cells += [money(d["invested"]), money(d["final"]), f"[{mc}]{d['multiple']:.2f}×[/]", pct(d["irr"]), f"{d['worst'] * 100:.0f}%"]
        t.add_row(coin, f"{p['start']:%Y-%m}", *cells)
    return t


def yearly_table(series: dict) -> Table:
    years = sorted({y for r in series.values() for y in r.index.year})
    t = Table(title="Return per calendar year", title_justify="left", title_style="bold", header_style="dim")
    t.add_column("Strategy")
    for y in years:
        t.add_column(str(y), justify="right")
    for name, r in series.items():
        by_year = (1 + r).groupby(r.index.year).prod() - 1
        cells = []
        for y in years:
            v = by_year.get(y, float("nan"))
            c = "green" if v > 0 else "red"
            cells.append(f"[{c}]{v * 100:+.0f}%[/]" if np.isfinite(v) else "-")
        t.add_row(name, *cells)
    return t


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="signaldesk.invest", description="Long-term (spot, no leverage) investment view.")
    ap.add_argument("coins", nargs="*", default=DEFAULT_COINS)
    ap.add_argument("--weekly", type=float, default=10.0, help="weekly DCA budget in USDT, split across the coins")
    args = ap.parse_args(argv)
    coins = [c.upper().replace("USDT", "") for c in args.coins]

    console = Console(record=True, width=190)
    ex = make_exchange("spot")
    with console.status("Loading daily spot history…"):
        closes = load_closes(coins, ex, console)
    if closes.empty:
        console.print("[red]No usable coins.[/]")
        return 1

    render_today(console, today(closes, args.weekly), args.weekly, closes)
    render_rotation(console, closes)

    singles = []
    if "BTC" in closes:
        for name, (r, e) in coin_strategies(closes["BTC"]).items():
            singles.append((f"BTC — {name}", metrics(r, e)))
    baskets = basket_strategies(closes)
    basket_items = [(name, metrics(r, e)) for name, (r, e) in baskets.items()]
    console.print(strategy_table(f"Strategies on {', '.join(closes.columns)} — spot, {SPOT_FEE * 100:g}% fee per trade", singles + basket_items))
    console.print()
    console.print(per_coin_table(closes))
    console.print()
    console.print(dca_table(closes, 10.0))
    console.print()
    yearly = {}
    if "BTC" in closes:
        bt = coin_strategies(closes["BTC"])
        yearly["BTC buy & hold"] = bt["Buy & hold"][0]
        yearly["BTC 200-day MA filter"] = bt["200-day MA filter"][0]
    for name, (r, _) in baskets.items():
        yearly[name] = r
    console.print(yearly_table(yearly))
    console.print(
        "\n[dim]Caveats: the coin list is today's survivors (coins that died are missing), which flatters every strategy. "
        "Past crypto returns include huge bull runs that may not repeat. Trend filters mainly reduce drawdowns and usually "
        "lag in fast rebounds. Spot only, no leverage, fees 0.1% per trade, no taxes. Not financial advice.[/]"
    )
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{date.today():%Y-%m-%d}-long-term.txt"
    out.write_text(console.export_text(), encoding="utf-8")
    console.print(f"[dim]Saved to {out}[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
