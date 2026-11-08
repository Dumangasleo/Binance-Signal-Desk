from datetime import datetime

import numpy as np
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import backtest as bt
from . import candles as cdl
from .backtest import PLAN_LABEL, PLANS, TARGET_R

TARGET_NAMES = ("TP½", "TP1", "TP2", "TP3")
from .orderflow import divergence
from .regime import RANGING, TRENDING_DOWN, TRENDING_UP, VOLATILE, describe
from .risk import scenario, suggest
from .scoring import PART_LABELS

REGIME_COLOR = {TRENDING_UP: "green", TRENDING_DOWN: "red", RANGING: "cyan", VOLATILE: "magenta"}


def bias_label(score: float) -> tuple[str, str]:
    if not np.isfinite(score):
        return "N/A", "dim"
    for limit, label, color in (
        (80, "STRONG BULLISH", "bold green"), (60, "BULLISH", "green"), (25, "LEANING BULLISH", "green"),
        (-25, "NEUTRAL — NO EDGE", "yellow"), (-60, "LEANING BEARISH", "red"), (-80, "BEARISH", "red"),
    ):
        if score >= limit if limit > 0 else score > limit:
            return label, color
    return "STRONG BEARISH", "bold red"


def usd(x: float) -> str:
    return f"{x:+,.2f}"


def fee_drag_r(s, rp) -> float:
    return 2 * rp.taker_fee_pct / 100 * s.entry / abs(s.entry - s.sl)


def flow_text(a, i: int) -> str:
    br, imb = a.buy_ratio[i], a.flow_imb[i]
    if not (np.isfinite(br) and np.isfinite(imb)):
        return "[dim]not available for this market[/]"
    n = a.cfg.flow.window
    bc = "green" if br > 0.5 else "red"
    ic = "green" if imb > 0 else "red"
    side = "buyers" if imb > 0 else "sellers"
    text = (
        f"last candle [{bc}]{br * 100:.0f}% buy[/] / {100 - br * 100:.0f}% sell · "
        f"last {n} candles net [{ic}]{imb * 100:+.1f}%[/] ({side} more aggressive)"
    )
    div = divergence(imb, a.price_move_atr[i], a.cfg.flow)
    if div > 0:
        text += "\n[green]Bullish divergence: price fell but buyers dominated the volume[/]"
    elif div < 0:
        text += "\n[red]Bearish divergence: price rose but sellers dominated the volume[/]"
    return text


def _zone(a, z) -> str:
    return f"{a.fmt(z.low)}–{a.fmt(z.high)} ({z.touches}×)"


def market_read(a) -> Table:
    i = a.last_closed
    price = a.c[a.last_index]
    t = Table.grid(padding=(0, 2))
    t.add_column(style="dim", no_wrap=True)
    t.add_column()

    reg = a.regime[i]
    atr_pct = a.atr[i] / a.c[i] * 100
    ratio = a.df["atr_ratio"].iat[i]
    line = f"[{REGIME_COLOR.get(reg, 'yellow')}]{reg}[/] · ADX {a.adx[i]:.0f} · ATR {atr_pct:.2f}% ({ratio:.1f}× normal)"
    if a.htf_df is not None:
        hc = np.flatnonzero(a.htf_df["closed"].to_numpy())
        if len(hc):
            hreg = a.htf_df["regime"].iat[int(hc[-1])]
            line += f" · {a.htf_tf}: [{REGIME_COLOR.get(hreg, 'yellow')}]{hreg}[/]"
    t.add_row("Regime", line)
    t.add_row("Playbook", describe(reg))

    score = a.score[i]
    label, color = bias_label(score)
    parts = a.contrib.iloc[i]
    breakdown = " · ".join(f"{PART_LABELS[k]} {v:+.0f}" for k, v in parts.items() if np.isfinite(v))
    damp = " [dim](ADX low → score dampened)[/]" if a.choppy[i] else ""
    t.add_row("Bias score", f"[{color}]{score:+.0f}  {label}[/]{damp}\n[dim]{breakdown}[/]")
    t.add_row("Buy/sell volume", flow_text(a, i))

    zones = a.zones_at(i)
    sup = sorted([z for z in zones if z.high < price], key=lambda z: price - z.high)[:2]
    res = sorted([z for z in zones if z.low > price], key=lambda z: z.low - price)[:2]
    t.add_row("Resistance", "  ".join(_zone(a, z) for z in res) or "[dim]none nearby[/]")
    t.add_row("Support", "  ".join(_zone(a, z) for z in sup) or "[dim]none nearby[/]")

    names = cdl.names_at(a.candles, i)
    candle_txt = ", ".join(
        f"[{'green' if d > 0 else 'red' if d < 0 else 'yellow'}]{n}[/]" for n, d in names
    ) or "[dim]none on the last closed candle[/]"
    t.add_row("Candles", candle_txt)

    pats = a.patterns_at(i, include_recent=True)
    if pats:
        rows = []
        for p in pats:
            c = "green" if p.direction > 0 else "red" if p.direction < 0 else "yellow"
            extra = f" or breakdown below {a.fmt(p.alt_trigger)}" if p.alt_trigger is not None else ""
            target = f", target ≈ {a.fmt(p.target)}" if p.target else ""
            rows.append(f"[{c}]{p.name}[/] — {p.status}: {p.note} {a.fmt(p.trigger)}{extra}{target}")
        t.add_row("Chart patterns", "\n".join(rows))
    else:
        t.add_row("Chart patterns", "[dim]no clean pattern right now[/]")
    return t, sup, res, pats


def history_lines(a, s, same) -> list[str]:
    days = a.backtest.days
    where = f"{a.md.symbol.split('/')[0]} {a.md.timeframe}, last {days:.0f} days"
    if not same["n"]:
        return [f"[dim]History ({where}): no {s.kind} {s.side} setups — no track record.[/]"]
    best = same["best"]
    b = same[best]
    color = "green" if b["exp"] > 0 else "red"
    lines = [
        f"History ({where}): {same['n']} past {s.kind} {s.side} setups. "
        f"Best exit: {PLAN_LABEL[best]} → [{color}]{b['exp']:+.2f}R per trade[/] after fees",
    ]
    if same["n"] < a.cfg.backtest.min_trades:
        lines.append("[yellow]Small sample — don't trust these numbers much.[/]")
    return lines


def plan_panel(a, act, weak: bool, negative: bool, same) -> Panel:
    s = act.setup
    long = s.side == "LONG"
    color = "green" if long else "red"
    head = Text.from_markup(
        f"[bold {color}]{'▲ LONG / BUY' if long else '▼ SHORT / SELL'}[/] · {s.kind} · "
        f"rule score [bold]{s.confidence}[/]/100 · {act.status}"
    )
    if negative:
        head = Text.from_markup(
            "[bold red]NEGATIVE HISTORY — this setup lost money on this coin/timeframe. Skip it.[/]\n"
        ) + head
        color = "red"
    elif weak:
        head = Text.from_markup(
            f"[bold yellow]WEAK SETUP — skip, or wait for more confirmation[/] "
            f"(rule score {s.confidence} < {a.cfg.setup.min_confidence})\n"
        ) + head
        color = "yellow"
    lv = Table(box=None, padding=(0, 2), show_header=True, header_style="dim")
    for col in ("", "Price", "Move", "R", "Chance if random", "Win rate needed", "This setup's history"):
        lv.add_column(col, justify="left" if col == "" else "right")
    lv.add_row("Entry", a.fmt(s.entry), "", "", "", "", "")
    lv.add_row("[red]Stop-loss[/]", f"[red]{a.fmt(s.sl)}[/]", f"{(s.sl - s.entry) / s.entry * 100:+.2f}%", "-1R", "", "", "")
    fee_r = fee_drag_r(s, a.cfg.risk)
    small = same["n"] < a.cfg.backtest.min_trades
    for plan, name, price in zip(("TPH", "TP1", "TP2", "TP3"), ("TP½", "TP1", "TP2", "TP3"), s.all_targets):
        k = TARGET_R[plan]
        needed = (1 + fee_r) / (k + 1) * 100
        hist = "-"
        if same["n"] and same[plan].get("n"):
            hit = same[plan]["hit"]
            hc = "dim" if small else "green" if hit > needed else "red"
            hist = f"[{hc}]{hit:.0f}% of {same[plan]['n']}[/]"
        lv.add_row(
            f"[green]{name}[/]", f"[green]{a.fmt(price)}[/]", f"{(price - s.entry) / s.entry * 100:+.2f}%", f"+{k:g}R",
            f"{100 / (1 + k):.0f}%", f"{needed:.0f}%", hist,
        )

    notes = [f"[green]✓[/] {r}" for r in s.reasons] + [f"[yellow]⚠[/] {w}" for w in s.warnings]
    if act.late:
        live = a.c[a.last_index]
        notes.append(f"[yellow]⚠[/] Price is now {a.fmt(live)} — already moved from entry. Wait for a pullback to ~{a.fmt(s.entry)} or skip.")
    imb = a.flow_imb[s.index]
    if np.isfinite(imb):
        agrees = imb * s.direction > 0
        notes.append(
            f"[{'green' if agrees else 'yellow'}]{'✓' if agrees else '⚠'}[/] Buy/sell volume (last {a.cfg.flow.window} candles): "
            f"net {imb * 100:+.1f}% — {'agrees with' if agrees else 'against'} this {s.side}"
        )
    history = Text.from_markup("\n".join(history_lines(a, s, same)))
    legend = Text.from_markup(
        "[dim]Chance if random = how often that TP is hit before the SL when the market has no edge. "
        "Win rate needed = to break even after fees. Green history = beat the needed rate.[/]"
    )
    body = Group(head, Text(""), lv, legend, Text(""), Text.from_markup("\n".join(notes)), Text(""), history)
    return Panel(body, title="Trade plan", border_style=color)


def leverage_panel(a, s) -> Panel:
    rp = a.cfg.risk
    sug = suggest(s.side, s.entry, s.sl, s.confidence, True, rp)
    lines = []
    if sug.leverage == 0:
        lines.append(
            f"[red]Margin {rp.margin:g} USDT is too big for your {rp.risk_pct:g}% risk rule even at 1x.[/] "
            f"Reduce margin to ≤ {sug.risk_notional:,.2f} USDT."
        )
    else:
        sc = scenario(s.side, s.entry, s.sl, s.all_targets, sug.leverage, rp.margin, rp)
        tps = " · ".join(f"{n} [green]{usd(v)}[/]" for n, v in zip(TARGET_NAMES, sc.at_tps))
        lines.append(
            f"Suggested [bold]{sug.leverage}x[/] with {rp.margin:g} USDT margin → position {sc.notional:,.2f} USDT · "
            f"liquidation ≈ {a.fmt(sc.liq)}"
        )
        lines.append(f"Stop-loss [red]{usd(sc.at_sl)}[/] USDT ({sc.sl_pct_balance:.1f}% of {rp.balance:g} balance) · {tps}")
        lines.append(
            f"[dim]Why {sug.leverage}x: liquidation-safe ≤ {sug.max_safe}x · your {rp.risk_pct:g}% risk rule ≤ "
            f"{sug.risk_cap:.0f}x · your max {rp.max_leverage}x · rule score {s.confidence} → using "
            f"{sug.strength * 100:.0f}% of your risk. Limited by {sug.limited_by}.[/]"
        )
    fee_r = fee_drag_r(s, rp)
    fee_color = "red" if fee_r >= 0.2 else "yellow" if fee_r >= 0.1 else "dim"
    lines.append(
        f"[{fee_color}]Fees ≈ {fee_r:.2f}R per trade (stop is {abs(s.entry - s.sl) / s.entry * 100:.2f}% away, "
        f"{rp.taker_fee_pct:g}% taker per side). Leverage does not change this — only a wider stop or limit (maker) orders do.[/]"
    )

    t = Table(box=None, padding=(0, 1), header_style="dim")
    for col in ("Lev", "Position", "Liq. price", "@ SL", *(f"@ {n}" for n in TARGET_NAMES)):
        t.add_column(col, justify="left" if col == "Lev" else "right")
    levs = sorted({x for x in (*rp.leverage_table, sug.leverage) if x >= 1})
    for lev in levs:
        sc = scenario(s.side, s.entry, s.sl, s.all_targets, lev, rp.margin, rp)
        if sc.liq_before_sl:
            style, sl_cell = "red", f"LIQUIDATED {usd(sc.at_sl)}"
        else:
            style = "yellow" if sc.tight else ""
            sl_cell = f"{usd(sc.at_sl)} ({sc.sl_pct_balance:.1f}%)"
        name = f"{lev}x ★" if lev == sug.leverage else f"{lev}x"
        t.add_row(
            name, f"{sc.notional:,.0f}", a.fmt(sc.liq), sl_cell,
            *[f"{usd(v)} ({sc.roe(v):.0f}%)" for v in sc.at_tps],
            style=style + (" bold" if lev == sug.leverage else ""),
        )
    legend = Text.from_markup(
        f"[dim]Margin {rp.margin:g} USDT per row · @SL shows % of balance · @TP shows ROE · "
        f"[red]red[/red] = liquidated before SL · [yellow]yellow[/yellow] = liquidation too close to SL · "
        f"MMR {rp.mmr_pct:g}%, fee {rp.taker_fee_pct:g}%/side[/]"
    )
    return Panel(Group(Text.from_markup("\n".join(lines)), Text(""), t, legend), title="Leverage & PnL", border_style="blue")


def watch_items(a, sup, res, pats) -> list[str]:
    i = a.last_closed
    watch = []
    for p in pats:
        if p.status == "forming":
            extra = f" / breakdown below {a.fmt(p.alt_trigger)}" if p.alt_trigger is not None else ""
            watch.append(f"{p.name}: {p.note} {a.fmt(p.trigger)}{extra}")
    if res:
        watch.append(f"Long idea only after a strong close above {a.fmt(res[0].high)} with volume")
    if sup:
        watch.append(f"Short idea only after a strong close below {a.fmt(sup[0].low)} with volume")
    ema = a.ema_slow[i]
    at_ema = abs(a.c[a.last_index] - ema) <= a.cfg.setup.pullback_band_atr * a.atr[i]
    if a.regime[i] in (TRENDING_UP, TRENDING_DOWN):
        up = a.regime[i] == TRENDING_UP
        trigger = "bullish" if up else "bearish"
        if at_ema:
            watch.append(f"Price is at EMA{a.cfg.ind.ema_slow} ≈ {a.fmt(ema)} now — wait for a {trigger} trigger candle to close")
        else:
            move = "pullback" if up else "rally"
            watch.append(f"Trend is {'up' if up else 'down'}: wait for a {move} to EMA{a.cfg.ind.ema_slow} ≈ {a.fmt(ema)} + {trigger} candle")
    return watch


def no_trade_panel(a, sup, res, pats) -> Panel:
    lines = ["[bold yellow]NO TRADE right now[/] — no setup matches the current regime. Waiting is a position too."]
    if a.regime[a.last_closed] == VOLATILE:
        lines.append("[magenta]Volatility spike — stand aside until candles calm down.[/]")
    watch = watch_items(a, sup, res, pats)
    if watch:
        lines.append("\n[dim]Watch list:[/]")
        lines += [f"  • {w}" for w in watch]
    return Panel(Text.from_markup("\n".join(lines)), title="Trade plan", border_style="yellow")


def render(console: Console, a, show_backtest: bool = False) -> None:
    md = a.md
    live = a.last_index
    when = datetime.fromtimestamp(a.df["time"].iat[live] / 1000).strftime("%b %d %H:%M")
    title = (
        f"[bold]{md.symbol.split(':')[0]}[/] · {md.market} · {md.timeframe}"
        + (f" (HTF {md.htf})" if md.htf else "")
        + f" · price [bold]{md.fmt(a.c[live])}[/] · {when}"
    )
    read, sup, res, pats = market_read(a)
    console.print(Panel(read, title=title, border_style="white"))
    act = a.active_setup()
    if act:
        s = act.setup
        same, _ = a.history_for(s.kind, s.side)
        negative = same["n"] >= a.cfg.backtest.min_trades and same[same["best"]]["exp"] <= 0
        weak = s.confidence < a.cfg.setup.min_confidence
        console.print(plan_panel(a, act, weak, negative, same))
        if not (weak or negative):
            console.print(leverage_panel(a, s))
    else:
        console.print(no_trade_panel(a, sup, res, pats))
    if show_backtest:
        console.print(backtest_panel(a))
    console.print("[dim]Rules-based analysis, not financial advice. Always place the stop-loss in Binance right after entering.[/]\n")


def verdict(stats: dict) -> tuple[str, str]:
    if not stats["n"]:
        return "no trades", "dim"
    best = stats[stats["best"]]
    if stats["n"] < 30:
        return "too few trades to judge", "yellow"
    if best["exp"] <= 0:
        return "no edge — don't trade these rules here", "red"
    if best["t"] >= 2.5:
        return f"positive edge, unlikely to be luck (t={best['t']:.1f})", "green"
    return f"slightly positive, could be luck (t={best['t']:.1f})", "yellow"


def _cell(st: dict) -> str:
    if not st.get("n"):
        return "-"
    c = "green" if st["exp"] > 0 else "red"
    return f"{st['hit']:.0f}% [{c}]{st['exp']:+.2f}R[/]"


def _stats_table(title: str, groups: list) -> Table:
    t = Table(title=title, title_justify="left", title_style="bold", box=None, padding=(0, 1), header_style="dim")
    t.add_column("Group")
    t.add_column("n", justify="right")
    for p in PLANS:
        title = {"SCALE": "½TP1+BE+½TP2", "TPH": "TP½ hit/exp", "TRAIL": "TRAIL win/exp"}.get(p, f"{p} hit/exp")
        t.add_column(title, justify="right")
    for name, trades in groups:
        g = bt.group_stats(trades)
        if g["n"]:
            t.add_row(name, str(g["n"]), *[_cell(g[p]) for p in PLANS])
    return t


def backtest_panel(a) -> Panel:
    res = a.backtest
    trades = res.trades
    cfg = a.cfg
    coin = a.md.symbol.split("/")[0]
    if not trades:
        return Panel("[dim]No setups in the loaded history.[/]", title="Backtest", border_style="cyan")

    kinds = sorted({(t.kind, t.side) for t in trades})
    by_setup = [("ALL", trades)] + [(f"{k} {s}", [t for t in trades if (t.kind, t.side) == (k, s)]) for k, s in kinds]
    edges = cfg.backtest.buckets
    by_score = [(f"score {lab}", [t for t in trades if bt.bucket_of(t.confidence, edges) == lab]) for lab in bt.bucket_labels(edges)]

    overall = bt.group_stats(trades)
    text, color = verdict(overall)
    plan = cfg.backtest.plan
    acc = bt.account(trades, plan, cfg.risk.risk_pct, cfg.setup.min_confidence)
    sl_pcts = sorted(abs(t.entry - t.sl) / t.entry * 100 for t in trades)
    med_sl = sl_pcts[len(sl_pcts) // 2]
    fee_r = 2 * cfg.risk.taker_fee_pct / med_sl

    summary = Text.from_markup(
        f"Verdict: [{color}]{text}[/]\n"
        f"Account sim — score ≥ {cfg.setup.min_confidence}, one trade at a time, {PLAN_LABEL[plan]}, "
        f"risking {cfg.risk.risk_pct:g}%/trade: {acc['n']} trades · win {acc['win']:.0f}% · "
        f"return [{'green' if acc['return_pct'] > 0 else 'red'}]{acc['return_pct']:+.1f}%[/] · "
        f"max drawdown {acc['max_dd_pct']:.1f}% · worst losing streak {acc['worst_streak']}\n"
        f"[dim]Median stop distance {med_sl:.2f}% → fees ≈ {fee_r:.2f}R per trade. "
        f"Entry = next candle open; SL checked before TP inside a candle; max {cfg.backtest.max_bars} candles per trade.[/]"
    )

    recent = Table(title="Last trades", title_justify="left", title_style="bold", box=None, padding=(0, 1), header_style="dim")
    for col in ("Signal", "Setup", "Score", "Entry", f"{plan} result"):
        recent.add_column(col, justify="left" if col in ("Signal", "Setup") else "right")
    for t in trades[-8:]:
        r, outcome, _ = t.results[plan]
        when = datetime.fromtimestamp(a.df["time"].iat[t.signal_idx] / 1000).strftime("%b %d %H:%M")
        rc = "green" if r > 0 else "red" if outcome != "OPEN" else "dim"
        recent.add_row(when, f"{t.kind} {t.side}", str(t.confidence), a.fmt(t.entry),
                       "open" if outcome == "OPEN" else f"[{rc}]{r:+.2f}R[/] {outcome}")

    title = f"Backtest · {coin} {a.md.timeframe} · last {res.days:.0f} days · fee {cfg.risk.taker_fee_pct:g}%/side"
    body = Group(summary, Text(""), _stats_table("By setup (hit% / avg R per trade)", by_setup), Text(""),
                 _stats_table("By rule score", by_score), Text(""), recent)
    return Panel(body, title=title, border_style="cyan")


def summary_table(console: Console, analyzers: list) -> None:
    t = Table(title="Backtest summary", title_justify="left", header_style="dim")
    for col in ("Coin", "TF", "Days", "Trades", "Best exit", "Avg R", "TP2 hit", "Account", "Max DD", "Verdict"):
        t.add_column(col, justify="left" if col in ("Coin", "TF", "Best exit", "Verdict") else "right")
    for a in analyzers:
        g = bt.group_stats(a.backtest.trades)
        if not g["n"]:
            continue
        acc = bt.account(a.backtest.trades, a.cfg.backtest.plan, a.cfg.risk.risk_pct, a.cfg.setup.min_confidence)
        text, color = verdict(g)
        best = g[g["best"]]
        t.add_row(
            a.md.symbol.split("/")[0], a.md.timeframe, f"{a.backtest.days:.0f}", str(g["n"]), g["best"],
            f"[{'green' if best['exp'] > 0 else 'red'}]{best['exp']:+.2f}R[/]", f"{g['TP2']['hit']:.0f}%",
            f"[{'green' if acc['return_pct'] > 0 else 'red'}]{acc['return_pct']:+.1f}%[/]", f"{acc['max_dd_pct']:.1f}%",
            f"[{color}]{text}[/]",
        )
    console.print(t)
