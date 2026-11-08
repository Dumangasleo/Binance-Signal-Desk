import html
import time
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

from signaldesk import backtest as bt
from signaldesk import journal
from signaldesk.analyzer import Analyzer
from signaldesk.backtest import PLAN_LABEL, PLANS, TARGET_R
from signaldesk.charts import (PLOT_CONFIG, build_chart, equity_chart, journal_chart, liquidation_chart, local_times,
                               side_word)
from signaldesk.config import Config
from signaldesk.data import load, make_exchange, normalize_symbol
from signaldesk.orderflow import divergence
from signaldesk.regime import MIXED, RANGING, TRENDING_DOWN, TRENDING_UP, VOLATILE, describe
from signaldesk.report import bias_label, fee_drag_r, watch_items
from signaldesk.risk import scenario, suggest
from signaldesk.scanner import SCAN_BARS, top_coins
from signaldesk.scanner import scan as run_scan

POPULAR = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
REFRESH = {"Off": None, "1 min": 60, "5 min": 300, "15 min": 900}
UNIVERSES = {"Top 10": 10, "Top 20": 20, "Top 30": 30, "My list": 0}
TIMEFRAMES = ["15m", "1h", "4h", "1d"]
LEVERAGES = [1, 2, 3, 5, 8, 10, 15, 20, 25, 50, 75, 100, 125]
TARGETS = (("TPH", "TP½"), ("TP1", "TP1"), ("TP2", "TP2"), ("TP3", "TP3"))
PLAN_NAMES = {
    "TPH": "TP½ · quick 0.5R profit",
    "TP1": "TP1 · 1R (win = what you risked)",
    "TP2": "TP2 · 2R",
    "TP3": "TP3 · 3R",
    "SCALE": "Half at TP1, rest at TP2",
    "TRAIL": "Trailing stop (no fixed target)",
}
PLAN_SHORT = {"TPH": "TP½", "TP1": "TP1", "TP2": "TP2", "TP3": "TP3", "SCALE": "Half TP1 + half TP2", "TRAIL": "Trailing stop"}
LAYER_OPTIONS = [
    ("signals", "Past LONG / SHORT signals", "Every time the tool would have said LONG or SHORT before, colored by what happened next."),
    ("setup", "Current trade setup", "Entry, stop-loss and take-profit lines for the signal that is valid right now."),
    ("zones", "Support & resistance", "Price areas where the market turned at least twice before."),
    ("patterns", "Chart patterns", "Double tops/bottoms, head & shoulders, triangles and flags."),
    ("ema", "Moving averages (EMA)", "EMA 21 (orange) = short trend · EMA 50 (blue) = main trend · EMA 200 (purple) = long trend."),
]
MOOD = {
    TRENDING_UP: ("📈", "Uptrend", "up"),
    TRENDING_DOWN: ("📉", "Downtrend", "down"),
    RANGING: ("↔️", "Sideways", "info"),
    VOLATILE: ("⚡", "Wild swings", "warn"),
    MIXED: ("❔", "Unclear", "muted"),
}
OUTCOME_TEXT = {
    "TP": "hit target", "SL": "hit stop-loss", "TIME": "time limit", "TRAIL": "trailing stop",
    "TP1+BE": "TP1 then break-even", "OPEN": "still open",
}

CSS = """
<style>
:root { --up:#22c55e; --down:#ef4444; --warn:#f59e0b; --info:#38bdf8; --muted:#94a3b8;
        --card:#111827; --line:rgba(148,163,184,.14); --ink:#f1f5f9; }
.block-container { padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1680px; }
[data-testid="stSidebar"] { background:#0d1322; border-right:1px solid var(--line); }
.up { color:var(--up) !important; } .down { color:var(--down) !important; } .warn { color:var(--warn) !important; }
.info { color:var(--info) !important; } .muted { color:var(--muted) !important; }
.brand { display:flex; gap:12px; align-items:center; margin:4px 0 6px; }
.brand .logo { width:40px; height:40px; border-radius:12px; display:grid; place-items:center; font-size:1.3rem;
               background:linear-gradient(135deg,#f59e0b,#ef4444); }
.brand b { display:block; font-size:1.1rem; color:var(--ink); }
.brand small { color:var(--muted); font-size:.78rem; }
.top { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:16px; }
.pair { font-size:1.9rem; font-weight:800; color:var(--ink); letter-spacing:-.02em; }
.pair span { color:var(--muted); font-weight:500; }
.pair em { font-style:normal; font-size:.78rem; font-weight:600; color:#cbd5e1; background:rgba(148,163,184,.12);
           border:1px solid var(--line); padding:4px 10px; border-radius:999px; margin-left:12px; vertical-align:middle; }
.sub-muted { color:var(--muted); font-size:.85rem; margin-top:2px; }
.price { font-size:2rem; font-weight:800; color:#f8fafc; text-align:right; font-variant-numeric:tabular-nums; line-height:1.1; }
.price small { display:block; font-size:.88rem; font-weight:600; }
.hero { border-radius:20px; padding:22px 24px; border:1px solid var(--line); margin-bottom:16px; }
.hero.buy  { background:linear-gradient(135deg,rgba(34,197,94,.20),rgba(34,197,94,.03) 65%); border-color:rgba(34,197,94,.5); }
.hero.sell { background:linear-gradient(135deg,rgba(239,68,68,.20),rgba(239,68,68,.03) 65%); border-color:rgba(239,68,68,.5); }
.hero.warn { background:linear-gradient(135deg,rgba(245,158,11,.18),rgba(245,158,11,.03) 65%); border-color:rgba(245,158,11,.5); }
.hero.wait { background:linear-gradient(135deg,rgba(148,163,184,.13),rgba(148,163,184,.02) 65%); }
.hero .row { display:flex; justify-content:space-between; gap:18px; flex-wrap:wrap; align-items:flex-start; }
.hero .title { font-size:1.55rem; font-weight:800; color:#f8fafc; letter-spacing:-.01em; }
.hero .sub { color:#cbd5e1; margin-top:4px; font-size:.92rem; }
.hero .advice { max-width:440px; font-size:.9rem; color:#e2e8f0; background:rgba(11,15,25,.45);
                border:1px solid var(--line); border-radius:12px; padding:10px 14px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(128px,1fr)); gap:10px; margin-top:16px; }
.lv { background:rgba(11,15,25,.55); border:1px solid var(--line); border-radius:14px; padding:11px 13px; cursor:help; }
.lv.sl { border-color:rgba(239,68,68,.45); } .lv.tp { border-color:rgba(34,197,94,.35); }
.lv.entry { border-color:rgba(226,232,240,.35); }
.lv.on { border-color:rgba(245,158,11,.8); box-shadow:inset 0 0 0 1px rgba(245,158,11,.4); }
.k { font-size:.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:.07em; font-weight:700; }
.lv .v { font-size:1.2rem; font-weight:800; color:var(--ink); font-variant-numeric:tabular-nums; margin:2px 0; }
.lv .s { font-size:.78rem; color:var(--muted); }
.notes { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:18px; margin-top:16px;
         font-size:.88rem; color:#cbd5e1; }
.notes ul, .notes ol { margin:6px 0 0; padding-left:20px; } .notes li { margin:4px 0; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; margin-bottom:16px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:13px 15px; cursor:help; }
.card .v { font-size:1.3rem; font-weight:800; color:var(--ink); margin:3px 0 1px; }
.card .s { font-size:.8rem; color:var(--muted); }
.card .i { opacity:.55; font-weight:400; }
.bar { height:6px; border-radius:999px; background:rgba(148,163,184,.15); margin-top:9px; position:relative; overflow:hidden; }
.bar i { position:absolute; top:0; bottom:0; }
.bar i.mid { left:50%; width:2px; margin-left:-1px; background:rgba(226,232,240,.6); z-index:2; }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 6px; }
.chip { font-size:.78rem; color:#cbd5e1; padding:5px 11px; border-radius:999px; background:rgba(148,163,184,.08);
        border:1px solid var(--line); }
.section { font-size:.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-weight:700;
           margin:20px 0 10px; }
.hint { font-size:.88rem; color:#cbd5e1; background:rgba(56,189,248,.07); border:1px solid rgba(56,189,248,.25);
        border-radius:12px; padding:10px 14px; margin:6px 0 10px; }
.tbl-wrap { overflow-x:auto; margin-bottom:16px; border:1px solid var(--line); border-radius:14px; }
.tbl { width:100%; border-collapse:collapse; font-size:.86rem; font-variant-numeric:tabular-nums; background:var(--card); }
.tbl th { text-align:right; font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted);
          font-weight:700; padding:10px 12px; background:rgba(148,163,184,.06); border-bottom:1px solid var(--line);
          white-space:nowrap; }
.tbl td { text-align:right; padding:9px 12px; border-bottom:1px solid rgba(148,163,184,.07); color:#e2e8f0; white-space:nowrap; }
.tbl th:first-child, .tbl td:first-child { text-align:left; }
.tbl.compact th, .tbl.compact td { padding:8px 8px; }
.tbl.compact td:first-child { white-space:normal; }
.tbl td small { display:block; font-size:.72rem; color:var(--muted); margin-top:1px; }
.tbl tr:last-child td { border-bottom:none; }
.tbl tr.pick td { background:rgba(245,158,11,.12); }
.tbl tr.bad td { background:rgba(239,68,68,.07); }
.tbl tr.risky td { background:rgba(245,158,11,.05); }
.badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:700;
         background:rgba(148,163,184,.12); }
.badge.up { background:rgba(34,197,94,.15); } .badge.down { background:rgba(239,68,68,.15); }
.badge.warn { background:rgba(245,158,11,.15); }
.pill { display:inline-flex; align-items:center; gap:6px; font-weight:800; font-size:1.05rem; padding:9px 20px;
        border-radius:10px; letter-spacing:.01em; white-space:nowrap; }
.pill.long { background:#0ecb81; color:#0b0f19; } .pill.short { background:#f6465d; color:#fff; }
.pill.wait { background:rgba(148,163,184,.16); color:#cbd5e1; border:1px solid var(--line); }
.pill.dim { opacity:.5; } .pill.sm { font-size:.78rem; padding:4px 11px; border-radius:8px; }
.action { display:flex; flex-direction:column; align-items:flex-end; gap:8px; }
.action small { color:var(--muted); font-size:.75rem; }
.ends { display:flex; justify-content:space-between; font-size:.66rem; font-weight:700; letter-spacing:.06em; margin-top:4px; }
.sc-head { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.sc-head b { font-size:1.15rem; color:var(--ink); }
.sc-sub { color:var(--muted); font-size:.8rem; margin:6px 0 8px; }
.sc-lv { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; }
.sc-lv div { background:rgba(11,15,25,.55); border:1px solid var(--line); border-radius:10px; padding:6px 8px; }
.sc-lv b { display:block; font-size:.9rem; color:var(--ink); font-variant-numeric:tabular-nums; }
.sc-note { font-size:.78rem; margin-top:8px; color:#cbd5e1; }
.foot { color:var(--muted); font-size:.8rem; text-align:center; margin-top:26px; }
</style>
"""


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def tone(rich_color: str) -> str:
    return "up" if "green" in rich_color else "down" if "red" in rich_color else "warn"


def signed(x: float) -> str:
    return f"{x:+,.2f}"


def card(label: str, value: str, sub: str, tip: str, extra: str = "", cls: str = "") -> str:
    return (
        f'<div class="card" title="{esc(tip)}"><div class="k">{label} <span class="i">ⓘ</span></div>'
        f'<div class="v {cls}">{value}</div><div class="s">{sub}</div>{extra}</div>'
    )


def tile(label: str, value: str, lines: list, tip: str, cls: str) -> str:
    body = "".join(f'<div class="s">{line}</div>' for line in lines)
    return f'<div class="lv {cls}" title="{esc(tip)}"><div class="k">{label}</div><div class="v">{value}</div>{body}</div>'


def badge(text: str, cls: str = "") -> str:
    return f'<span class="badge {cls}">{text}</span>'


def action_pill(side: str | None, market: str, dim: bool = False, small: bool = False) -> str:
    size = " sm" if small else ""
    fade = " dim" if dim else ""
    if side == "LONG":
        text = "▲ Buy / Long" if market == "futures" else "▲ Buy"
        return f'<span class="pill long{fade}{size}">{text}</span>'
    if side == "SHORT":
        text = "▼ Sell / Short" if market == "futures" else "▼ Sell (exit)"
        return f'<span class="pill short{fade}{size}">{text}</span>'
    return f'<span class="pill wait{size}">⏸ No position</span>'


def bullet_list(items: list) -> str:
    return "".join(f"<li>{esc(x)}</li>" for x in items)


def html_table(headers: list, rows: list, compact: bool = False) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        f'<tr class="{cls}">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>" for cells, cls in rows
    )
    kind = "tbl compact" if compact else "tbl"
    return f'<div class="tbl-wrap"><table class="{kind}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def liq_text(a, sc) -> str:
    return a.fmt(sc.liq) if sc.liq > 0 else "none at 1x"


def plan_verdict(stats: dict) -> tuple[str, str]:
    if not stats.get("n"):
        return "No trades", "muted"
    if stats["n"] < 30:
        return "Too few", "warn"
    if stats["exp"] <= 0:
        return "Losing", "down"
    if np.isfinite(stats["t"]) and stats["t"] >= 2.5:
        return "Real edge", "up"
    return "Could be luck", "warn"


def needed_rate(trades: list, plan: str, fee_pct: float):
    k = TARGET_R.get(plan)
    closed = [t for t in trades if t.results[plan][1] != "OPEN"]
    if not k or not closed:
        return None
    fee = fee_pct / 100
    return float(np.mean([(1 + 2 * fee * t.entry / abs(t.entry - t.sl)) / (k + 1) for t in closed])) * 100


@st.cache_resource(show_spinner=False)
def exchange(market: str):
    ex = make_exchange(market)
    ex.load_markets()
    return ex


@st.cache_resource(ttl=55, max_entries=16, show_spinner=False)
def analyze(coin: str, market: str, tf: str, bars: int, fee: float):
    cfg = Config(market=market, timeframe=tf, bars=bars)
    cfg.risk.taker_fee_pct = fee
    md = load(coin, tf, market, bars, cfg.htf, cfg.htf_bars, ex=exchange(market))
    if len(md.df) < cfg.ind.ema_long + 30:
        raise ValueError(f"only {len(md.df)} candles — this coin is too new for {tf}. Try a lower timeframe.")
    a = Analyzer(md, cfg)
    _ = a.backtest
    return a, time.time()


def sidebar() -> SimpleNamespace:
    st.session_state.setdefault("coin", "SOL")
    pending = st.session_state.pop("pending_coin", None)
    if pending:
        st.session_state.coin = pending
        st.session_state.quick = None
        st.session_state.opened = pending

    def picked():
        if st.session_state.get("quick"):
            st.session_state.coin = st.session_state.quick

    def typed():
        st.session_state.quick = None

    o = SimpleNamespace()
    with st.sidebar:
        st.html(
            '<div class="brand"><div class="logo">📈</div><div><b>Signal Desk</b>'
            '<small>Binance trade guide · read-only</small></div></div>'
        )
        st.text_input("Coin", key="coin", on_change=typed,
                      help="Any coin listed on Binance — BTC, ETH, PEPE… The USDT pair is added for you.")
        st.pills("Popular coins", POPULAR, key="quick", on_change=picked, label_visibility="collapsed")
        o.tf = st.segmented_control(
            "Timeframe", TIMEFRAMES, default="4h", key="tf",
            help="Candle size. 4h / 1d give fewer but cleaner signals. 15m gives more signals, but fees eat most of the profit.",
        ) or "4h"
        o.market = st.segmented_control(
            "Market", ["futures", "spot"], default="futures", key="market", format_func=str.title,
            help="Futures = perpetual contracts: you can go LONG (profit when price rises) or SHORT (profit when it falls), "
                 "with leverage. Spot = buy the coin itself: no shorting, no leverage.",
        ) or "futures"
        o.refresh = st.selectbox("Auto-refresh", list(REFRESH), index=0,
                                 help="Reloads prices and signals automatically while this page is open. "
                                      "The scanner re-scans at most every 5 minutes.")

        st.markdown("**My account**")
        o.balance = st.number_input("Balance (USDT)", 1.0, 1_000_000.0, 100.0, 10.0, format="%.2f",
                                    help="Your Binance futures wallet balance.")
        o.risk_pct = st.number_input("Max loss per trade (% of balance)", 0.1, 10.0, 1.0, 0.1, format="%.1f",
                                     help="If the stop-loss hits, you lose at most this much. 1% is a common safe rule.")
        o.margin = st.number_input("Margin per trade (USDT)", 1.0, 100_000.0, 10.0, 1.0, format="%.2f",
                                   help="The money you put into one position. Position size = margin × leverage.")
        o.max_lev = st.select_slider("Highest leverage allowed", LEVERAGES, value=10,
                                     help="The tool will never suggest more than this.")

        st.markdown("**Show on chart**")
        o.layers = {key for key, label, tip in LAYER_OPTIONS if st.toggle(label, value=True, key=f"layer_{key}", help=tip)}
        o.view = st.slider("Candles on screen", 100, 800, 250, step=50,
                           help="How far back the chart shows. You can also zoom with the chart toolbar.")
        o.plan = st.selectbox(
            "Grade past signals by", list(PLAN_NAMES), index=1, format_func=PLAN_NAMES.get,
            help="Pick the exit you would use. Each past LONG/SHORT mark turns green if that exit made money, red if it lost. "
                 "The Track record tab uses it too.",
        )
        with st.expander("Advanced"):
            o.bars = st.select_slider("History to test", [1000, 1500, 3000], value=3000,
                                      help="More candles = longer track record, but slower to load.")
            o.fee = st.number_input("Fee % per side", 0.0, 0.2, 0.05, 0.01, format="%.2f",
                                    help="Binance futures: 0.05% taker (market order), 0.02% maker (limit order).")
            o.mmr = st.number_input("Maintenance margin %", 0.1, 5.0, 0.5, 0.1, format="%.1f",
                                    help="Used for the liquidation price. Check the coin's leverage brackets on Binance; "
                                         "0.4–0.5% for most small positions.")
        if st.button("🔄  Refresh data", type="primary", width="stretch"):
            analyze.clear()
            st.rerun()
        st.caption("Public market data only · no API keys · not financial advice")
    o.coin = (st.session_state.coin or "BTC").strip().upper()
    return o


def header(a, refresh: str = "Off") -> None:
    md = a.md
    base, quote = md.symbol.split(":")[0].split("/")
    kind = "Perpetual futures" if md.market == "futures" else "Spot"
    live = a.last_index
    price = a.c[live]
    step = a.df["time"].iat[-1] - a.df["time"].iat[-2]
    back = max(0, live - max(1, round(86_400_000 / step)))
    change = (price / a.c[back] - 1) * 100
    bigger = f" · bigger picture from {md.htf}" if md.htf else ""
    auto = f" · 🔄 auto-refresh {refresh}" if refresh != "Off" else ""
    st.html(
        f'<div class="top"><div><div class="pair">{base}<span>/{quote}</span><em>{kind} · {md.timeframe}</em></div>'
        f'<div class="sub-muted">Updated {datetime.now():%b %d, %H:%M:%S}{auto}{bigger} · {len(a.df):,} candles analysed</div></div>'
        f'<div class="price">{a.fmt(price)}<small class="{"up" if change >= 0 else "down"}">{change:+.2f}% in 24h</small></div></div>'
    )


def snapshot(a) -> None:
    i = a.last_closed
    reg = a.regime[i]
    icon, mood, mcls = MOOD.get(reg, ("", reg, "muted"))
    adx = a.adx[i]
    strength = "strong" if adx >= 30 else "moderate" if adx >= 20 else "weak"
    cards = [card("Market mood", f"{icon} {mood}", f"trend strength: {strength} (ADX {adx:.0f})", describe(reg), cls=mcls)]

    score = a.score[i]
    if np.isfinite(score):
        label, color = bias_label(score)
        t = tone(color)
        w = abs(score) / 2
        left = 50 if score >= 0 else 50 - w
        lean = "LONG" if score >= 25 else "SHORT" if score <= -25 else "NEUTRAL"
        gauge = (f'<div class="bar"><i class="mid"></i><i style="left:{left:.1f}%;width:{w:.1f}%;background:var(--{t})"></i></div>'
                 '<div class="ends"><span class="down">SHORT</span><span class="up">LONG</span></div>')
        cards.append(card(
            "Long / short bias", f"{lean} {score:+.0f}", f"{label.capitalize()} · not a signal by itself",
            "Which side the indicators lean to: trend, Supertrend, EMAs, MACD, RSI, volume and the bigger timeframe. "
            "−100 = strongly SHORT, +100 = strongly LONG, near 0 = no edge. Only the big card at the top is a trade signal.",
            gauge, t,
        ))

    imb = a.flow_imb[i]
    if np.isfinite(imb):
        buy = (1 + imb) / 2 * 100
        bar = (f'<div class="bar"><i style="left:0;width:{buy:.1f}%;background:var(--up)"></i>'
               f'<i style="left:{buy:.1f}%;right:0;background:var(--down)"></i></div>')
        div = divergence(imb, a.price_move_atr[i], a.cfg.flow)
        sub = f"{buy:.0f}% buy · {100 - buy:.0f}% sell · last {a.cfg.flow.window} candles"
        if div > 0:
            sub = "⚠ price fell but buyers dominate — bounce risk"
        elif div < 0:
            sub = "⚠ price rose but sellers dominate — drop risk"
        who = "Buyers" if imb >= 0 else "Sellers"
        cards.append(card(
            "Who is pushing", f"{who} {max(buy, 100 - buy):.0f}%", sub,
            "Share of volume from aggressive market buys vs market sells (taker volume). "
            "Note: in our research this alone did not predict the next move.", bar, "up" if imb >= 0 else "down",
        ))

    if a.htf_df is not None:
        closed = np.flatnonzero(a.htf_df["closed"].to_numpy())
        if len(closed):
            hreg = a.htf_df["regime"].iat[int(closed[-1])]
            hicon, hmood, hcls = MOOD.get(hreg, ("", hreg, "muted"))
            cards.append(card(
                f"Bigger picture ({a.htf_tf})", f"{hicon} {hmood}", "trading with this trend works better",
                "The same market on a bigger timeframe. Signals that go against it fail more often.", cls=hcls,
            ))

    atr_pct = a.atr[i] / a.c[i] * 100
    ratio = a.df["atr_ratio"].iat[i]
    cards.append(card(
        "Candle size (ATR)", f"{atr_pct:.2f}%", f"{ratio:.1f}× its normal size",
        "Average candle range. Bigger candles need a wider stop-loss, which means lower safe leverage.",
        cls="warn" if ratio >= 1.5 else "",
    ))
    st.html(f'<div class="cards">{"".join(cards)}</div>')


def target_tiles(a, s, same) -> list:
    fee_r = fee_drag_r(s, a.cfg.risk)
    small = same["n"] < a.cfg.backtest.min_trades
    tiles = []
    for (plan, name), price in zip(TARGETS, s.all_targets):
        k = TARGET_R[plan]
        needed = (1 + fee_r) / (k + 1) * 100
        hist = same[plan] if same["n"] and same[plan].get("n") else None
        if hist:
            hcls = "muted" if small else "up" if hist["hit"] > needed else "down"
            history = f'<span class="{hcls}">past: {hist["hit"]:.0f}% of {hist["n"]}</span>'
        else:
            history = "past: no history"
        tip = (
            f"{name} = +{k:g}R. If the market were random, price reaches it before the stop {100 / (1 + k):.0f}% of the time. "
            f"You need {needed:.0f}% wins to break even after fees."
        )
        if hist:
            tip += f" This setup reached it {hist['hit']:.0f}% of {hist['n']} times on this coin and timeframe."
        tiles.append(tile(
            name, a.fmt(price),
            [f"{(price - s.entry) / s.entry * 100:+.2f}% · +{k:g}R", f"needs {needed:.0f}% · {history}"], tip, "tp",
        ))
    return tiles


def hero(a, act) -> None:
    i = a.last_closed
    live = a.c[a.last_index]
    if act is None:
        zones = a.zones_at(i)
        sup = sorted([z for z in zones if z.high < live], key=lambda z: live - z.high)[:1]
        res = sorted([z for z in zones if z.low > live], key=lambda z: z.low - live)[:1]
        items = watch_items(a, sup, res, a.patterns_at(i, include_recent=True))
        extra = " Volatility spike — stand aside until candles calm down." if a.regime[i] == VOLATILE else ""
        watch = f'<div class="notes"><div><div class="k">What to watch for</div><ul>{bullet_list(items)}</ul></div></div>' if items else ""
        st.html(
            f'<div class="hero wait"><div class="row"><div><div class="title">⏸ No trade right now — wait</div>'
            f'<div class="sub">No setup matches the market right now. Waiting is also a position.{extra}</div></div>'
            f'<div class="action">{action_pill(None, a.md.market)}<div class="advice">Neither LONG nor SHORT. '
            f'The chart below still shows past signals and how they ended.</div></div></div>{watch}</div>'
        )
        return

    s = act.setup
    long = s.side == "LONG"
    futures = a.md.market == "futures"
    same, _ = a.history_for(s.kind, s.side)
    negative = same["n"] >= a.cfg.backtest.min_trades and same[same["best"]]["exp"] <= 0
    weak = s.confidence < a.cfg.setup.min_confidence
    arrow = "▲" if long else "▼"
    word = ("LONG" if long else "SHORT") if futures else ("BUY" if long else "SELL")
    dim = True
    if negative:
        cls, title = "warn", f"✋ {word} setup — but it lost money here before"
        advice = f"Skip it. Over the last {a.backtest.days:.0f} days this setup type lost money on this coin and timeframe."
    elif weak:
        cls, title = "warn", f"⚠️ Weak {word} setup — better to wait"
        advice = f"Rule score {s.confidence}/100 is below {a.cfg.setup.min_confidence}. Wait for more confirmation or skip."
    elif act.late:
        cls, title = "warn", f"{arrow} {word} signal — but you are late"
        advice = f"Price is now {a.fmt(live)}, already away from the entry. Wait for a pullback near {a.fmt(s.entry)} or skip."
    elif not futures and not long:
        dim = False
        cls, title = "sell", "▼ SELL signal — exit or stay out"
        advice = ("Spot cannot short. If you hold this coin, this says sell; if not, just wait — "
                  "or switch Market to Futures to open a SHORT.")
    else:
        dim = False
        cls = "buy" if long else "sell"
        title = f"{arrow} {word} signal · " + (f"open a {word} position" if futures else "buy the coin")
        advice = "If you take it: open the Leverage & PnL tab for the leverage and the exact Binance steps."
    pill = action_pill(s.side, a.md.market, dim=dim)
    pill_note = "the button to press in Binance" if not dim else "the side of this setup — better to skip"

    tiles = [
        tile("Entry", a.fmt(s.entry), [f"price now {a.fmt(live)}"], "The price where the signal triggered.", "entry"),
        tile("Stop-loss", a.fmt(s.sl), [f"{(s.sl - s.entry) / s.entry * 100:+.2f}% · −1R", "your max loss"],
             "Exit here if wrong. 1R = the distance from entry to stop-loss = what you risk.", "sl"),
        *target_tiles(a, s, same),
    ]

    why = list(s.reasons)
    careful = list(s.warnings)
    imb = a.flow_imb[s.index]
    if np.isfinite(imb):
        line = f"Buy/sell volume (last {a.cfg.flow.window} candles): net {imb * 100:+.1f}%"
        (why if imb * s.direction > 0 else careful).append(
            line + (" — agrees with this trade" if imb * s.direction > 0 else " — against this trade"))
    if same["n"]:
        b = same[same["best"]]
        line = (f"Past {s.kind} {s.side} setups here: {same['n']} trades. Best exit was {PLAN_LABEL[same['best']]} "
                f"→ {b['exp']:+.2f}R per trade after fees")
        (why if b["exp"] > 0 and same["n"] >= a.cfg.backtest.min_trades else careful).append(line)
        if same["n"] < a.cfg.backtest.min_trades:
            careful.append("Small sample — don't trust the history numbers much yet.")
    else:
        careful.append("No past trades of this setup type here — no track record.")

    notes = f'<div><div class="k up">✓ Why this signal</div><ul>{bullet_list(why)}</ul></div>'
    if careful:
        notes += f'<div><div class="k warn">⚠ Be careful</div><ul>{bullet_list(careful)}</ul></div>'
    st.html(
        f'<div class="hero {cls}"><div class="row"><div><div class="title">{title}</div>'
        f'<div class="sub">{esc(s.kind)} · {esc(act.status)} · rule score {s.confidence}/100</div></div>'
        f'<div class="action">{pill}<small>{pill_note}</small><div class="advice">{esc(advice)}</div></div></div>'
        f'<div class="grid">{"".join(tiles)}</div><div class="notes">{notes}</div></div>'
    )


def legend(plan: str, market: str) -> None:
    up, down = ("LONG", "SHORT") if market == "futures" else ("BUY", "SELL")
    chips = [
        f'<b class="up">▲ {up}</b> / <b class="down">▼ {down}</b> = where the tool gave a signal',
        f'<b class="up">green</b> = made money · <b class="down">red</b> = hit stop · <b class="muted">grey</b> = still open '
        f'(exit: {esc(PLAN_NAMES[plan])})',
        "dotted line = path from entry to exit",
        '<b class="up">green box</b> = profit zone · <b class="down">red box</b> = risk zone',
        "drag = move · zoom with the toolbar (top-right of chart) or the slider · double-click = reset",
    ]
    st.html('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>")


def track_summary(a, plan: str) -> None:
    trades = a.backtest.trades
    stats = bt.plan_stats(trades, plan)
    st.html(f'<div class="section">How did these LONG / SHORT signals do? · exit: {esc(PLAN_NAMES[plan])}</div>')
    if not stats["n"]:
        st.info("No finished signals on this coin and timeframe yet.")
        return
    needed = needed_rate(trades, plan, a.cfg.risk.taker_fee_pct)
    if needed is not None:
        rate = card(
            "Hit the target", f"{stats['hit']:.0f}%", f"needs {needed:.0f}% to break even after fees",
            "How often price reached this target before the stop-loss.", cls="up" if stats["hit"] > needed else "down",
        )
    else:
        rate = card("Made money", f"{stats['win']:.0f}%", "share of trades that ended in profit",
                    "Win rate for this exit style.", cls="up" if stats["exp"] > 0 else "down")
    verdict, vcls = plan_verdict(stats)
    t = stats["t"]
    t_txt = f"t-stat {t:.1f} · 2.5+ = unlikely luck" if np.isfinite(t) else "not enough data"
    cards = [
        card("Signals tested", f"{stats['n']}", f"over the last {a.backtest.days:.0f} days",
             "Past signals with a finished result, tested candle by candle without peeking at the future."),
        rate,
        card("Average per trade", f"{stats['exp']:+.2f}R", f"total {stats['total']:+.1f}R after fees",
             "R = what you risk per trade. +0.10R means on average you earn 10% of your risk per trade; "
             "negative means the signals lost money.", cls="up" if stats["exp"] > 0 else "down"),
        card("Verdict", verdict, t_txt, "Is the average result positive AND big enough that it is unlikely to be luck?",
             cls=vcls),
    ]
    st.html(f'<div class="cards">{"".join(cards)}</div>')


def trade_inputs(a, act) -> tuple:
    live = a.c[a.last_index]
    i = a.last_closed
    d = a.md.decimals
    step = a.md.tick if a.md.tick > 0 else 10 ** -d
    if act:
        s = act.setup
        side0, entry0, sl0 = s.side, s.entry, s.sl
        key = f"{a.md.symbol}-{a.md.timeframe}-{s.index}"
        note = (f"Prefilled from the current {'▲ LONG' if s.side == 'LONG' else '▼ SHORT'} signal. "
                "Change any number to plan your own trade — everything below updates.")
    else:
        score = a.score[i]
        side0 = "SHORT" if np.isfinite(score) and score < 0 else "LONG"
        entry0 = live
        dist = 1.5 * a.atr[i]
        sl0 = live - dist if side0 == "LONG" else live + dist
        key = f"{a.md.symbol}-{a.md.timeframe}-none"
        note = ("No signal right now, so this is a practice plan at the live price with a stop 1.5× the average candle away. "
                "Change the numbers to plan your own trade.")
    st.html(f'<div class="hint">💡 {esc(note)}</div>')
    c1, c2, c3 = st.columns(3)
    with c1:
        side = st.segmented_control(
            "Direction", ["LONG", "SHORT"], default=side0, key=f"side-{key}",
            format_func=lambda x: "▲ Long (buy)" if x == "LONG" else "▼ Short (sell)",
        ) or side0
    with c2:
        entry = st.number_input("Entry price", min_value=0.0, value=float(round(entry0, d)), step=step,
                                format=f"%.{d}f", key=f"entry-{key}")
    with c3:
        sl = st.number_input("Stop-loss price", min_value=0.0, value=float(round(sl0, d)), step=step,
                             format=f"%.{d}f", key=f"sl-{key}")
    return side, entry, sl


def futures_exit_step(plan: str, tp: dict, stop: str) -> str:
    if plan in tp:
        return (f"Tick <b>TP/SL</b>: stop-loss <b>{stop}</b>, take-profit <b>{tp[plan]}</b> "
                f"({PLAN_SHORT[plan]} — the exit picked in the sidebar).")
    if plan == "SCALE":
        return (f"Tick <b>TP/SL</b>: stop-loss <b>{stop}</b>, take-profit <b>{tp['TP2']}</b> (TP2). After it fills, "
                f"add a partial take-profit for half the position at <b>{tp['TP1']}</b> (TP1).")
    return (f"Tick <b>TP/SL</b>: stop-loss <b>{stop}</b> only — no fixed take-profit, "
            f"your exit is the trailing stop picked in the sidebar.")


def spot_exit_step(plan: str, tp: dict, stop: str) -> str:
    if plan in tp:
        return (f"Place an <b>OCO</b> sell: take-profit <b>{tp[plan]}</b> ({PLAN_SHORT[plan]} — the exit picked in "
                f"the sidebar) and stop <b>{stop}</b>.")
    if plan == "SCALE":
        return (f"Place two <b>OCO</b> sells, each for half: take-profit <b>{tp['TP1']}</b> (TP1) and "
                f"<b>{tp['TP2']}</b> (TP2), both with stop <b>{stop}</b>.")
    return f"Place a stop-loss sell at <b>{stop}</b> and move it up as price rises (trailing stop)."


def leverage_tab(a, act, rp, plan: str) -> None:
    side, entry, sl = trade_inputs(a, act)
    long = side == "LONG"
    if entry <= 0 or sl <= 0 or (long and sl >= entry) or (not long and sl <= entry):
        where = "below" if long else "above"
        st.error(f"For a {side} the stop-loss must be {where} the entry price.")
        return
    if a.md.market == "spot" and not long:
        st.info("Spot cannot short — you can only sell coins you already hold. "
                "Switch Market to Futures in the sidebar to plan a SHORT.", icon="ℹ️")
        return

    d = 1 if long else -1
    risk = abs(entry - sl)
    targets = [entry + d * TARGET_R[p] * risk for p, _ in TARGETS]
    s = act.setup if act else None
    tol = max(a.md.tick, 10 ** -a.md.decimals)
    uses_signal = bool(s) and side == s.side and abs(entry - s.entry) <= tol and abs(sl - s.sl) <= tol
    sug = suggest(side, entry, sl, s.confidence if uses_signal else 100, True, rp)
    sl_pct = risk / entry * 100
    fee_r = 2 * rp.taker_fee_pct / 100 * entry / risk

    too_big = sug.leverage == 0
    lev = sug.leverage or 1
    sc = scenario(side, entry, sl, targets, lev, rp.margin, rp)
    strength_note = (
        f"signal rule score {s.confidence} → using {sug.strength * 100:.0f}% of your risk" if uses_signal
        else f"your own plan → using your full {rp.risk_pct:g}% rule"
    )
    limits = [
        ("liquidation safety", "Liquidation safety", f"≤ {sug.max_safe}x",
         f"liquidation stays {rp.liq_buffer:g}× farther than your stop"),
        ("your risk rule", f"Your {rp.risk_pct:g}% risk rule", f"≤ {sug.risk_cap:.1f}x", strength_note),
        ("your max leverage", "Your max leverage", f"≤ {rp.max_leverage}x", "set in the sidebar"),
    ]
    limit_tiles = "".join(
        tile(("👉 " if key == sug.limited_by else "") + label, value, [note], f"{label}: {note}", "on" if key == sug.limited_by else "")
        for key, label, value, note in limits
    )
    money = [tile("If stop-loss hits", signed(sc.at_sl), [f"USDT · {sc.sl_pct_balance:.1f}% of balance"],
                  "What you lose if the stop-loss is hit, fees included.", "sl")]
    for (p, name), v in zip(TARGETS, sc.at_tps):
        money.append(tile(f"At {name}", signed(v), [f"USDT · ROE {sc.roe(v):+.0f}%"],
                          f"Profit if you close everything at {name}, fees included. ROE = profit ÷ margin.", "tp"))
    own = "" if uses_signal else " · your own plan"
    if too_big:
        cls = "warn"
        title = f"⚠️ {rp.margin:g} USDT margin is too big for this trade"
        advice = (f"Even at 1x the stop-loss costs {-sc.at_sl:,.2f} USDT, but your rule allows {sug.risk_amount:,.2f} USDT here. "
                  f"Fix: margin ≤ {sug.risk_notional:,.2f} USDT, or a bigger max loss %, or wait for a signal.")
        why_title = "Why it does not fit"
    else:
        cls = "buy" if long else "sell"
        title = f"Use {lev}x leverage"
        advice = ("The lowest of the three limits below decides the leverage. More leverage does not make the trade "
                  "better — it only brings liquidation closer.")
        why_title = f"Why {lev}x"
    st.html(
        f'<div class="hero {cls}"><div class="row"><div>'
        f'<div class="title">{title}</div>'
        f'<div class="sub">{"▲ LONG" if long else "▼ SHORT"} from {a.fmt(entry)} · {rp.margin:g} USDT margin × {lev}x → '
        f'position {sc.notional:,.2f} USDT · liquidation ≈ {liq_text(a, sc)}{own}</div></div>'
        f'<div class="advice">{esc(advice)}</div></div>'
        f'<div class="grid">{"".join(money)}</div>'
        f'<div class="section" style="margin-top:16px">{why_title}</div><div class="grid">{limit_tiles}</div></div>'
    )

    st.html('<div class="section">Every leverage side by side · same margin</div>')
    rows, scens = [], []
    for row_lev in sorted({1, *rp.leverage_table, lev, rp.max_leverage}):
        x = scenario(side, entry, sl, targets, row_lev, rp.margin, rp)
        scens.append(x)
        if x.liq_before_sl:
            status, cls = badge("💀 liquidated before stop", "down"), "bad"
        elif x.tight:
            status, cls = badge("⚠ liquidation close to stop", "warn"), "risky"
        elif x.sl_pct_balance > rp.risk_pct + 1e-9:
            status, cls = badge(f"⚠ loses more than {rp.risk_pct:g}%", "warn"), "risky"
        else:
            status, cls = badge("✓ safe", "up"), ""
        name = f"{row_lev}x"
        if row_lev == sug.leverage:
            name, cls = f"<b>{row_lev}x ★ suggested</b>", "pick"
        sl_cell = f'<span class="down">{signed(x.at_sl)}</span><small>{x.sl_pct_balance:.1f}% of balance</small>'
        tp_cells = [f'<span class="up">{signed(v)}</span><small>ROE {x.roe(v):+.0f}%</small>' for v in x.at_tps]
        rows.append(([f"{name}<small>{x.notional:,.0f} USDT position</small>", liq_text(a, x), sl_cell, *tp_cells, status], cls))
    st.html(html_table(
        ["Leverage", "Liquidation", "At stop-loss", "At TP½", "At TP1", "At TP2", "At TP3", "Status"], rows,
    ))
    fee_cls = "down" if fee_r >= 0.2 else "warn" if fee_r >= 0.1 else "muted"
    st.html(
        f'<div class="chips"><span class="chip">USDT profit/loss includes fees ({rp.taker_fee_pct:g}% per side)</span>'
        f'<span class="chip">fees cost about <b class="{fee_cls}">{fee_r:.2f}R</b> per trade — leverage does not change this, '
        f'a wider stop or limit orders do</span><span class="chip">liquidation uses maintenance margin {rp.mmr_pct:g}%</span></div>'
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.html('<div class="section">Where each leverage gets liquidated</div>')
        st.plotly_chart(liquidation_chart(scens, sl_pct, rp.liq_buffer, sug.leverage), theme=None,
                        config={"displaylogo": False, "displayModeBar": False})
        st.caption("Each bar = how far price must move against you to liquidate. It must stay above the red stop-loss "
                   "line — ideally above the orange safe line — or Binance closes you before your stop.")
    with right:
        st.html('<div class="section">Place it in the Binance app</div>')
        coin = a.md.symbol.split(":")[0].replace("/", "")
        tp = dict(zip((p for p, _ in TARGETS), (a.fmt(x) for x in targets)))
        stop = a.fmt(sl)
        cost = min(rp.margin, sug.risk_notional) if too_big else rp.margin
        lowered = " (lowered to fit your risk rule)." if too_big else "."
        if a.md.market == "futures":
            steps = [
                f"Futures → <b>{coin}</b> Perpetual.",
                f"Margin mode <b>Isolated</b>, leverage <b>{lev}x</b>.",
                f"Press {action_pill(side, 'futures', small=True)} · Limit at <b>{a.fmt(entry)}</b> "
                f"(or Market if price is still there) · cost <b>{cost:,.2f} USDT</b>{lowered}",
                futures_exit_step(plan, tp, stop),
                f"Check Binance's liquidation price ≈ <b>{liq_text(a, sc)}</b>. If it is closer than your stop, lower the leverage.",
            ]
        else:
            steps = [
                f"Spot → <b>{coin}</b>.",
                f"Press {action_pill('LONG', 'spot', small=True)} · Limit at <b>{a.fmt(entry)}</b> · spend <b>{cost:,.2f} USDT</b>{lowered}",
                spot_exit_step(plan, tp, stop),
            ]
        st.html('<div class="notes" style="margin-top:0"><ol>' + "".join(f"<li>{x}</li>" for x in steps) + "</ol></div>")
        st.caption("Read-only tool: nothing is sent to Binance. You place the order yourself.")


def track_tab(a, plan: str, rp) -> None:
    trades = a.backtest.trades
    if not trades:
        st.info("No past signals on this coin and timeframe.")
        return
    c1, c2 = st.columns([2, 3])
    with c1:
        min_conf = st.slider("Only take signals with rule score ≥", 0, 90, a.cfg.setup.min_confidence, 5,
                             key="min_conf", help="Signals below this score are skipped in the account simulation.")
    with c2:
        st.html(
            f'<div class="hint">💡 Simulation: start with <b>{rp.balance:,.2f} USDT</b>, take every signal one at a time, '
            f'risk <b>{rp.risk_pct:g}%</b> per trade, exit with <b>{esc(PLAN_NAMES[plan])}</b>. '
            f'Change these in the sidebar.</div>'
        )
    acc = bt.account(trades, plan, rp.risk_pct, min_conf)
    if not acc["n"]:
        st.info("No finished trades with these settings — lower the rule score filter.")
        return
    end = rp.balance * (1 + acc["return_pct"] / 100)
    rcls = "up" if acc["return_pct"] > 0 else "down"
    cards = [
        card("Trades taken", f"{acc['n']}", f"over {a.backtest.days:.0f} days", "Signals the simulation actually took."),
        card("Win rate", f"{acc['win']:.0f}%", "trades that ended in profit", "Share of taken trades with a positive result.",
             cls="up" if acc["win"] >= 50 else "warn"),
        card("Balance now", f"{end:,.2f}", f"<span class='{rcls}'>{acc['return_pct']:+.1f}%</span> from {rp.balance:,.2f} USDT",
             "Where your balance would be after all simulated trades.", cls=rcls),
        card("Worst drop", f"−{acc['max_dd_pct']:.1f}%", "from a peak to a low",
             "Max drawdown: the biggest fall from a high point. Can you sit through this without panicking?",
             cls="down" if acc["max_dd_pct"] >= 15 else "warn"),
        card("Losing streak", f"{acc['worst_streak']}", "losses in a row (worst)",
             "The longest run of losing trades. Expect this to happen again.", cls="warn"),
    ]
    st.html(f'<div class="cards">{"".join(cards)}</div>')
    st.plotly_chart(equity_chart(a, acc["taken"], plan, rp.balance, rp.risk_pct), theme=None,
                    config={"displaylogo": False, "displayModeBar": False})

    st.html('<div class="section">Which exit works best here?</div>')
    fee = a.cfg.risk.taker_fee_pct
    groups = bt.group_stats(trades)
    rows = []
    for p in PLANS:
        stt = groups[p]
        if not stt.get("n"):
            continue
        needed = needed_rate(trades, p, fee)
        verdict, vcls = plan_verdict(stt)
        rate = f"{stt['hit']:.0f}%" if p in TARGET_R else f"{stt['win']:.0f}% won"
        need = f"{needed:.0f}%" if needed is not None else "—"
        rcls = "up" if needed is not None and stt["hit"] > needed else "down" if needed is not None else ""
        name = esc(PLAN_SHORT[p]) + (" ★" if p == groups["best"] else "")
        pf = "∞" if not np.isfinite(stt["pf"]) else f"{stt['pf']:.2f}"
        rows.append(([
            f"<b>{name}</b>" if p == plan else name, str(stt["n"]), f'<span class="{rcls}">{rate}</span>', need,
            f'<span class="{"up" if stt["exp"] > 0 else "down"}">{stt["exp"]:+.2f}R</span>', f"{stt['total']:+.1f}R", pf,
            badge(verdict, vcls),
        ], "pick" if p == plan else ""))
    st.html(html_table(["Exit style", "Trades", "Hit rate", "Needed", "Avg / trade", "Total", "Profit factor", "Verdict"], rows))
    st.caption("Highlighted = the exit picked in the sidebar · ★ = best average here · profit factor = total won ÷ total lost "
               "(above 1 = profitable)")

    left, right = st.columns(2, gap="medium")
    edges = a.cfg.backtest.buckets
    kinds = sorted({(t.kind, t.side) for t in trades})
    by_setup = [(f"{'▲' if s == 'LONG' else '▼'} {k} {s.lower()}", [t for t in trades if (t.kind, t.side) == (k, s)])
                for k, s in kinds]
    by_score = [(f"Score {lab}", [t for t in trades if bt.bucket_of(t.confidence, edges) == lab])
                for lab in bt.bucket_labels(edges)]
    for col, title, items in ((left, "By setup type", by_setup), (right, "By rule score", by_score)):
        rows = []
        for name, group in items:
            stt = bt.plan_stats(group, plan)
            if not stt.get("n"):
                continue
            verdict, vcls = plan_verdict(stt)
            rate = stt["hit"] if plan in TARGET_R else stt["win"]
            rows.append(([esc(name), str(stt["n"]), f"{rate:.0f}%",
                          f'<span class="{"up" if stt["exp"] > 0 else "down"}">{stt["exp"]:+.2f}R</span>',
                          badge(verdict, vcls)], ""))
        with col:
            st.html(f'<div class="section">{title} · {esc(PLAN_SHORT[plan])}</div>')
            st.html(html_table(["Group", "Trades", "Hit rate", "Avg / trade", "Verdict"], rows, compact=True) if rows
                    else '<div class="hint">No finished trades.</div>')

    st.html('<div class="section">Latest signals</div>')
    x = local_times(a.df)
    rows = []
    for t in reversed(trades[-15:]):
        r, outcome, _ = t.results[plan]
        long = t.side == "LONG"
        sig = badge("▲ " + side_word(a.md.market, True), "up") if long else badge("▼ " + side_word(a.md.market, False), "down")
        if outcome == "OPEN":
            result = badge("⏳ still open", "muted")
        else:
            result = badge(f"{'✔' if r > 0 else '✘'} {r:+.2f}R · {OUTCOME_TEXT.get(outcome, outcome)}", "up" if r > 0 else "down")
        rows.append(([f"{x.iat[t.signal_idx]:%b %d, %H:%M}", sig, esc(t.kind), str(t.confidence), a.fmt(t.entry),
                      a.fmt(t.sl), result], ""))
    st.html(html_table(["When", "Signal", "Setup", "Rule score", "Entry", "Stop-loss", f"Result · {esc(PLAN_SHORT[plan])}"], rows))


STATE_NOTE = {
    "late": ("warn", "⚠ Late — price already moved. Wait for a pullback near the entry, or skip."),
    "weak": ("warn", "⚠ Weak — rule score below 45. Better to wait."),
    "negative": ("down", "✋ This setup lost money on this coin before — skip."),
}
STATE_TAG = {"signal": "", "late": " · late", "weak": " · weak", "negative": " · lost before"}


def scan_card(r: dict, market: str, rp) -> str:
    dim = r["state"] != "signal"
    pill = action_pill(r["action"], market, dim=dim, small=True)
    chg_cls = "up" if r["change"] >= 0 else "down"
    lev_key, lev_txt = "Leverage", "—"
    if not (market == "spot" and r["action"] == "SHORT"):
        sug = suggest(r["action"], r["entry"], r["sl"], r["confidence"], True, rp)
        if sug.leverage:
            lev_txt = f"{sug.leverage}x"
        else:
            lev_key, lev_txt = "Max margin", f'<span class="warn">{sug.risk_notional:,.2f}</span>'
    levels = (
        f'<div><span class="k">Entry</span><b>{r["entry_text"]}</b></div>'
        f'<div><span class="k">Stop</span><b class="down">{r["sl_text"]}</b></div>'
        f'<div><span class="k">TP1</span><b class="up">{r["target_texts"][1]}</b></div>'
        f'<div title="Suggested leverage for your account. If it shows Max margin, your margin is too big for this '
        f'stop — use at most that many USDT at 1x."><span class="k">{lev_key}</span><b>{lev_txt}</b></div>'
    )
    if dim:
        ncls, note = STATE_NOTE[r["state"]]
    elif r["hist_n"]:
        ncls = "up" if r["hist_exp"] > 0 else "down"
        note = (f"History ({r['days']:.0f} days): {r['hist_n']} past trades · best exit "
                f"{PLAN_SHORT[r['hist_best']]} → {r['hist_exp']:+.2f}R per trade")
    else:
        ncls, note = "muted", "No past trades of this setup here yet."
    return (
        f'<div class="sc-head">{pill}<b>{esc(r["coin"])}</b><span class="muted">{r["price_text"]} · '
        f'<span class="{chg_cls}">{r["change"]:+.2f}% 24h</span></span></div>'
        f'<div class="sc-sub">{esc(r["kind"])} · {esc(r["status"])} · rule score {r["confidence"]}</div>'
        f'<div class="sc-lv">{levels}</div><div class="sc-note {ncls}">{esc(note)}</div>'
    )


def action_label(r: dict, market: str) -> str:
    if r["state"] == "error":
        return "⚠ error"
    if r["action"] == "WAIT":
        return "⚪ WAIT"
    long = r["action"] == "LONG"
    word = side_word(market, long)
    icon = ("🟢" if long else "🔴") if r["state"] == "signal" else "🟡"
    return f"{icon} {word}{STATE_TAG[r['state']]}"


def scanner_tab(o, rp, run_every) -> None:
    c1, c2, c3 = st.columns([2, 3, 1.2], vertical_alignment="bottom")
    with c1:
        uni = st.segmented_control("Coins to scan", list(UNIVERSES), default="Top 20", key="scan_uni",
                                   help="Top N = the most traded coins on Binance in the last 24 hours.") or "Top 20"
    with c2:
        custom = st.text_input("My coins (comma separated)", value="BTC, ETH, SOL, BNB, XRP, DOGE", key="scan_list",
                               disabled=uni != "My list")
    with c3:
        go = st.button("🔎  Scan now", type="primary", width="stretch")
    autolog = st.toggle(
        "📒  Auto-log every green signal to the Journal", key="autolog",
        help="Each scan saves every valid (green/red, not faded) signal to the Journal as 'auto-logged', with the exit "
             "picked in the sidebar and the suggested leverage. This forward-tests the system itself, even the "
             "signals you don't take. Works with Auto-refresh too.",
    )

    params = (uni, custom if uni == "My list" else "", o.market, o.tf, o.fee)
    prev = st.session_state.get("scan")
    due = bool(prev and run_every and prev["params"] == params and time.time() - prev["at"] >= max(run_every, 300))
    if go or due:
        ex = exchange(o.market)
        if uni == "My list":
            coins = [c.strip().upper() for c in custom.replace(";", ",").split(",") if c.strip()]
        else:
            coins = top_coins(ex, o.market, UNIVERSES[uni])
        bar = st.progress(0.0, text=f"Scanning {len(coins)} coins on {o.tf}…")

        def progress(done, total, coin):
            bar.progress(done / total, text=f"Scanned {coin} · {done}/{total}")

        rows = run_scan(ex, coins, o.market, o.tf, o.fee, on_progress=progress)
        bar.empty()
        if prev and prev["params"] == params:
            before = {r["coin"]: (r["action"], r["state"]) for r in prev["rows"]}
            for r in rows:
                if r["state"] == "signal" and before.get(r["coin"]) != (r["action"], "signal"):
                    st.toast(f"New {side_word(o.market, r['action'] == 'LONG')} signal: {r['coin']} {o.tf}",
                             icon="🟢" if r["action"] == "LONG" else "🔴")
        prev = {"params": params, "at": time.time(), "rows": rows}
        st.session_state.scan = prev
        if autolog:
            added = auto_log(rows, o, rp)
            if added:
                st.toast(f"📒 Auto-logged {added} new signal{'s' if added > 1 else ''} to the Journal", icon="📒")

    if not prev:
        st.html(f'<div class="hint">💡 Press <b>Scan now</b> to check the most traded coins on <b>{o.tf}</b> for '
                f'LONG / SHORT signals. It takes about 10–20 seconds. The timeframe comes from the sidebar.</div>')
        return
    if prev["params"] != params:
        st.html('<div class="hint">💡 Settings changed — press <b>Scan now</b> to update. Showing the last scan.</div>')

    rows = prev["rows"]
    live = [r for r in rows if r["state"] == "signal"]
    n_long = sum(r["action"] == "LONG" for r in live)
    n_short = sum(r["action"] == "SHORT" for r in live)
    n_skip = sum(r["state"] in STATE_NOTE for r in rows)
    n_wait = sum(r["state"] == "wait" for r in rows)
    up, down = side_word(o.market, True), side_word(o.market, False)
    chips = [
        f'<b class="up">🟢 {n_long} {up}</b>', f'<b class="down">🔴 {n_short} {down}</b>',
        f'<b class="warn">🟡 {n_skip} to skip</b> (late / weak / lost before)', f"⚪ {n_wait} WAIT",
        f"scanned {datetime.fromtimestamp(prev['at']):%H:%M} · {prev['params'][3]} · {SCAN_BARS:,} candles of history each",
    ]
    st.html('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>")

    signals = [r for r in rows if r["action"] in ("LONG", "SHORT")]
    if signals:
        st.html('<div class="section">Signals now · strongest first</div>')
        cols = st.columns(3)
        for k, r in enumerate(signals):
            with cols[k % 3]:
                with st.container(border=True):
                    st.html(scan_card(r, o.market, rp))
                    if st.button(f"Open {r['coin']} ▶", key=f"open-{r['coin']}", width="stretch"):
                        st.session_state.pending_coin = r["coin"]
                        st.rerun(scope="app")
    else:
        st.html('<div class="hint">No LONG or SHORT signals on these coins right now. Waiting is a position too — '
                'try again later or another timeframe.</div>')

    st.html('<div class="section">All scanned coins · click a row to open it</div>')
    table = pd.DataFrame([{
        "Coin": r["coin"],
        "Action": action_label(r, o.market),
        "Setup": r.get("kind") or r.get("error", "—"),
        "Price": r.get("price_text", "—"),
        "24h %": r.get("change"),
        "Mood": " ".join(MOOD.get(r.get("regime"), ("", "—", ""))[:2]).strip(),
        "Long/short bias": int(round(r.get("score") or 0)),
        "Buyers %": r.get("buy_pct"),
    } for r in rows])
    nonce = st.session_state.get("scan_nonce", 0)
    event = st.dataframe(
        table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key=f"scan_table_{nonce}",
        column_config={
            "24h %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Long/short bias": st.column_config.NumberColumn(
                format="%+d", help="−100 = strongly SHORT · +100 = strongly LONG · not a signal by itself"),
            "Buyers %": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.0f%%", help="Share of aggressive buy volume, last 20 candles"),
        },
    )
    picked = event.selection.rows if event else []
    if picked:
        st.session_state.scan_nonce = nonce + 1
        st.session_state.pending_coin = table.iloc[picked[0]]["Coin"]
        st.rerun(scope="app")


JOURNAL_VIEWS = {"All": None, "My trades": ("signal", "manual"), "Auto-logged": ("auto",)}
SOURCE_TEXT = {"signal": "from signal", "manual": "my own", "auto": "auto-logged"}
JOURNAL_RESULT = {
    "TP": "hit target", "SL": "hit stop-loss", "LIQ": "LIQUIDATED", "TRAIL": "trailing stop",
    "TP1+BE": "TP1 then break-even", "TIME": "time limit",
}


def lev_option(x: float) -> int:
    return max(v for v in LEVERAGES if v <= max(1, x))


def default_size(side: str, entry: float, sl: float, confidence: int, rp) -> tuple[int, float]:
    sug = suggest(side, entry, sl, confidence, True, rp)
    if sug.leverage:
        return lev_option(sug.leverage), float(rp.margin)
    return 1, round(max(1.0, sug.risk_notional), 2)


def track_button(a, act, o, rp) -> None:
    s = act.setup
    step = int(a.df["time"].iat[-1] - a.df["time"].iat[-2])
    signal_time = int(a.df["time"].iat[s.index])
    key = f"{a.md.symbol}-{a.md.timeframe}-{signal_time}"
    lev0, margin0 = default_size(s.side, s.entry, s.sl, s.confidence, rp)
    left, right = st.columns([1.3, 3], vertical_alignment="center")
    with left:
        with st.popover("📒  Track this signal in my Journal", width="stretch"):
            st.markdown("Saves this trade to the **📒 Journal** tab. From now on the tool follows the real price "
                        "and marks it **✅ win** or **❌ loss** by itself.")
            c1, c2, c3 = st.columns(3)
            plan = c1.selectbox("Exit", list(PLAN_NAMES), index=list(PLAN_NAMES).index(o.plan),
                                format_func=PLAN_SHORT.get, key=f"jp-{key}")
            lev = c2.select_slider("Leverage", LEVERAGES, value=lev0, key=f"jl-{key}")
            margin = c3.number_input("Margin (USDT)", 1.0, 100_000.0, margin0, 1.0, format="%.2f", key=f"jm-{key}")
            if st.button("Save to Journal", type="primary", key=f"js-{key}", width="stretch"):
                ok, msg = journal.add_trade(
                    source="signal", coin=a.md.symbol.split("/")[0], market=a.md.market, timeframe=a.md.timeframe,
                    side=s.side, setup=s.kind, confidence=s.confidence, entry=s.entry, sl=s.sl, plan=plan,
                    leverage=lev, margin=margin, fee_pct=a.cfg.risk.taker_fee_pct, mmr_pct=rp.mmr_pct,
                    start_time=signal_time + step, signal_time=signal_time,
                )
                st.toast("Saved — see the 📒 Journal tab" if ok else f"Not saved: {msg}", icon="📒" if ok else "⚠️")
    with right:
        st.caption("Forward test: save the signals you take (or would take). After about 30 trades the Journal "
                   "tells you if this really works for you.")


def auto_log(rows: list, o, rp) -> int:
    added = 0
    for r in rows:
        if r["state"] != "signal" or (o.market == "spot" and r["action"] == "SHORT"):
            continue
        lev, margin = default_size(r["action"], r["entry"], r["sl"], r["confidence"], rp)
        ok, _ = journal.add_trade(
            source="auto", coin=r["coin"], market=o.market, timeframe=o.tf, side=r["action"], setup=r["kind"],
            confidence=r["confidence"], entry=r["entry"], sl=r["sl"], plan=o.plan, leverage=lev, margin=margin,
            fee_pct=o.fee, mmr_pct=rp.mmr_pct, start_time=r["start_time"], signal_time=r["signal_time"],
        )
        added += ok
    return added


def fmt_price(x) -> str:
    x = pd.to_numeric(x, errors="coerce")
    if pd.isna(x):
        return "—"
    digits = max(2, min(8, 4 - int(np.floor(np.log10(abs(x)))))) if x else 2
    return f"{x:,.{digits}f}"


def ms_text(ms) -> str:
    ms = pd.to_numeric(ms, errors="coerce")
    if pd.isna(ms):
        return "—"
    return f"{datetime.fromtimestamp(ms / 1000):%b %d, %H:%M}"


def journal_tab(o) -> None:
    st.html(
        '<div class="hint">💡 <b>Forward test.</b> Every trade here is followed with real prices <i>after</i> you saved it — '
        'no peeking at the future. The tool decides the result by itself: target first = <b class="up">✅ win</b>, '
        'stop-loss first = <b class="down">❌ loss</b>, and if the leverage was too high Binance would have '
        '<b class="down">💀 liquidated</b> you first. <b>⏳ Pending</b> = waiting for price to reach your entry '
        f'(cancelled after {journal.PENDING_BARS} candles).</div>'
    )
    df = journal.load_journal()
    c1, c2, c3 = st.columns([2.2, 1.2, 1.2], vertical_alignment="bottom")
    with c1:
        view = st.segmented_control("Show", list(JOURNAL_VIEWS), default="All", key="jr_view",
                                    help="My trades = saved by you · Auto-logged = every green scanner signal") or "All"
    with c2:
        check = st.button("🔄  Check results now", width="stretch", disabled=df.empty)
    with c3:
        st.download_button("⬇  Download CSV", data=df.to_csv(index=False).encode(), file_name="trades.csv",
                           mime="text/csv", width="stretch", disabled=df.empty)

    active = df["status"].isin(journal.OPEN_STATES).any()
    stale = time.time() - st.session_state.get("jr_checked", 0) > 60
    if active and (check or stale):
        with st.spinner("Checking open trades against the latest candles…"):
            journal.check_open(exchange)
        st.session_state.jr_checked = time.time()
        df = journal.load_journal()

    sources = JOURNAL_VIEWS[view]
    sel = df if sources is None else df[df["source"].isin(sources)]
    s = journal.stats(sel)
    if sel.empty:
        st.html('<div class="hint">No trades yet. Use <b>📒 Track this signal</b> under the big card, turn on '
                '<b>auto-log</b> in the 🔎 Scanner, or add a trade you took below.</div>')
    else:
        if s["n"]:
            verdict, vcls = plan_verdict(s)
            rate_sub = f"needs ~{s['needed']:.0f}% to break even" if s["needed"] is not None else "trades in profit"
            rate_cls = ("up" if s["win"] > s["needed"] else "down") if s["needed"] is not None else ""
            pcls = "up" if s["pnl"] > 0 else "down"
            liq = f" · 💀 {s['liquidated']} liquidated" if s["liquidated"] else ""
            cards = [
                card("Trades finished", f"{s['n']}", f"{s['open']} still open · {s['missed']} missed",
                     "Finished = hit a target or the stop-loss. Missed = price never reached the entry."),
                card("Wins / losses", f"<span class='up'>{s['wins']} ✅</span> / <span class='down'>{s['losses']} ❌</span>",
                     f"worst losing streak {s['worst_streak']}{liq}", "Counted automatically from real prices."),
                card("Win rate", f"{s['win']:.0f}%", rate_sub, "Share of finished trades that made money.", cls=rate_cls),
                card("Average per trade", f"{s['exp']:+.2f}R", f"total {s['total_r']:+.1f}R",
                     "R = what you planned to risk (entry → stop-loss). Positive = the method makes money.",
                     cls="up" if s["exp"] > 0 else "down"),
                card("Profit / loss", f"{s['pnl']:+,.2f}", f"USDT · balance {o.balance + s['pnl']:,.2f}",
                     "Sum of all finished trades with the leverage and margin you saved, fees included.", cls=pcls),
                card("Verdict", verdict, f"{min(s['n'], 30)}/30 trades for a first verdict",
                     "Below 30 finished trades the numbers can still be luck.", cls=vcls),
            ]
            st.html(f'<div class="cards">{"".join(cards)}</div>')
            st.progress(min(s["n"] / 30, 1.0), text=f"Forward test progress: {s['n']} of 30 trades")
            done = sel[sel["status"].isin(["win", "loss"])]
            st.plotly_chart(journal_chart(done, o.balance), theme=None,
                            config={"displaylogo": False, "displayModeBar": False})
        else:
            st.html(f'<div class="hint">⏳ {s["open"]} trade(s) waiting for a result. Check back after a few candles.</div>')

        open_rows = sel[sel["status"].isin(journal.OPEN_STATES)].sort_values("created", ascending=False)
        if len(open_rows):
            st.html('<div class="section">Open & pending</div>')
            rows = []
            for _, t in open_rows.iterrows():
                long = t["side"] == "LONG"
                target = {"TPH": t["tp_half"], "TP1": t["tp1"], "TP2": t["tp2"], "TP3": t["tp3"]}.get(t["plan"])
                status = badge("🟢 open", "up") if t["status"] == "open" else badge("⏳ waiting for entry", "muted")
                rows.append(([
                    f"<b>{esc(t['coin'])}</b> · {t['timeframe']}",
                    badge("▲ " + side_word(t["market"], True), "up") if long else badge("▼ " + side_word(t["market"], False), "down"),
                    esc(t["setup"]), fmt_price(t["entry"]), f'<span class="down">{fmt_price(t["sl"])}</span>',
                    f'<span class="up">{fmt_price(target)}</span>' if target is not None else "trailing",
                    f"{int(t['leverage'])}x · {t['margin']:,.2f}", status, ms_text(t["created"]),
                ], ""))
            st.html(html_table(["Coin", "Side", "Setup", "Entry", "Stop", "Target", "Lev · margin", "Status", "Saved"], rows))

        done_rows = sel[sel["status"].isin(["win", "loss"])].sort_values("exit_time", ascending=False)
        if len(done_rows):
            st.html('<div class="section">Finished trades</div>')
            rows = []
            for _, t in done_rows.iterrows():
                long = t["side"] == "LONG"
                win = t["pnl"] > 0
                icon = "💀" if t["outcome"] == "LIQ" else "✅" if win else "❌"
                result = badge(f"{icon} {t['r']:+.2f}R · {JOURNAL_RESULT.get(t['outcome'], t['outcome'])}", "up" if win else "down")
                rows.append(([
                    f"<b>{esc(t['coin'])}</b> · {t['timeframe']}",
                    badge("▲ " + side_word(t["market"], True), "up") if long else badge("▼ " + side_word(t["market"], False), "down"),
                    esc(t["setup"]), PLAN_SHORT.get(t["plan"], t["plan"]), fmt_price(t["entry"]), fmt_price(t["exit_price"]),
                    result, f'<span class="{"up" if win else "down"}">{t["pnl"]:+,.2f}</span>',
                    SOURCE_TEXT.get(t["source"], t["source"]), ms_text(t["exit_time"]),
                ], ""))
            st.html(html_table(["Coin", "Side", "Setup", "Exit", "Entry", "Exit price", "Result", "USDT", "Source", "Closed"], rows))

    with st.expander("➕  Add a trade you took yourself"):
        st.caption("Tracking starts from the current candle. If your entry price is not reached within "
                   f"{journal.PENDING_BARS} candles, the trade is marked missed.")
        with st.form("manual_trade"):
            c1, c2, c3, c4 = st.columns(4)
            coin = c1.text_input("Coin", value=o.coin)
            tf = c2.selectbox("Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(o.tf) if o.tf in TIMEFRAMES else 2)
            side = c3.radio("Direction", ["LONG", "SHORT"], horizontal=True,
                            format_func=lambda x: "▲ Long" if x == "LONG" else "▼ Short")
            plan = c4.selectbox("Exit", list(PLAN_NAMES), index=list(PLAN_NAMES).index(o.plan), format_func=PLAN_SHORT.get)
            c5, c6, c7, c8 = st.columns(4)
            entry = c5.number_input("Entry price", min_value=0.0, value=0.0, format="%.8f")
            sl = c6.number_input("Stop-loss price", min_value=0.0, value=0.0, format="%.8f")
            lev = c7.select_slider("Leverage", LEVERAGES, value=lev_option(min(o.max_lev, 3)))
            margin = c8.number_input("Margin (USDT)", 1.0, 100_000.0, float(o.margin), 1.0, format="%.2f")
            submitted = st.form_submit_button("Save trade", type="primary")
        if submitted:
            long = side == "LONG"
            ex = exchange(o.market)
            symbol = normalize_symbol(coin, o.market)
            if symbol not in ex.markets:
                st.error(f"{coin.upper()} is not listed on Binance {o.market}.")
            elif entry <= 0 or sl <= 0 or (long and sl >= entry) or (not long and sl <= entry):
                st.error(f"For a {side} the stop-loss must be {'below' if long else 'above'} the entry, and both above 0.")
            elif o.market == "spot" and not long:
                st.error("Spot cannot short. Switch Market to Futures in the sidebar.")
            else:
                tf_ms = ex.parse_timeframe(tf) * 1000
                now = ex.milliseconds()
                ok, msg = journal.add_trade(
                    source="manual", coin=symbol.split("/")[0], market=o.market, timeframe=tf, side=side,
                    setup="Manual", confidence=None, entry=entry, sl=sl, plan=plan, leverage=lev, margin=margin,
                    fee_pct=o.fee, mmr_pct=o.mmr, start_time=now - now % tf_ms,
                )
                if ok:
                    st.success("Saved. It will show up above as ⏳ pending or 🟢 open.")
                else:
                    st.error(msg)

    if not df.empty:
        with st.expander("🗑  Remove a trade"):
            labels = {
                t["id"]: f"{t['coin']} {t['timeframe']} {t['side']} · entry {fmt_price(t['entry'])} · {t['status']} · "
                         f"saved {ms_text(t['created'])}"
                for _, t in df.sort_values("created", ascending=False).iterrows()
            }
            pick = st.selectbox("Trade", list(labels), format_func=labels.get)
            if st.button("Remove this trade", key="jr_remove"):
                journal.delete_trade(pick)
                st.rerun()


def how_to_read() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("1 · LONG or SHORT?")
        st.markdown(
            "- **LONG** = you profit when price goes **up**. In Binance Futures press the green "
            "**▲ Buy / Long** button.\n"
            "- **SHORT** = you profit when price goes **down**. Press the red **▼ Sell / Short** button.\n"
            "- **⏸ No position** = neither; wait.\n"
            "- The big card at the top shows the button to press. A faded button means a setup exists "
            "but it is weak, late or lost money before — better to skip.\n"
            "- **Spot** has no SHORT: a SELL signal there means sell what you hold, or stay out.\n"
            "- The **Long / short bias** meter only shows which way the indicators lean. It is **not** a "
            "signal by itself — only the big card is.\n\n"
            "Hover any box with **ⓘ** or any price tile to see what it means."
        )
        st.subheader("2 · Chart tab")
        st.markdown(
            "- **▲ LONG / ▼ SHORT marks** = every past moment the tool gave a signal.\n"
            "- Their **color** = what happened next with the exit you chose in the sidebar: "
            ":green[green = profit], :red[red = stop-loss], grey = still open.\n"
            "- **Green / red box on the right** = the current trade: profit zone and risk zone, "
            "with the Entry, Stop-loss and TP½–TP3 lines labeled.\n"
            "- **Shaded bands** = support (green, below price) and resistance (red, above price).\n"
            "- **Dashed lines** = chart patterns (necklines, triangles, flags).\n"
            "- **Bottom panels** = volume (buyers vs sellers), RSI, and buy pressure."
        )
        st.subheader("3 · Scanner tab")
        st.markdown(
            "- Checks the most traded coins (or your own list) for LONG / SHORT signals at once.\n"
            "- 🟢 / 🔴 = valid signal · 🟡 = skip (late, weak or lost before) · ⚪ = wait.\n"
            "- **Open ▶** or click a row to load that coin in the whole dashboard.\n"
            "- Turn on **Auto-refresh** in the sidebar to re-scan by itself (at most every 5 min) "
            "and get a pop-up when a new signal appears."
        )
    with right:
        st.subheader("📒 Journal tab — your forward test")
        st.markdown(
            "- Press **📒 Track this signal** under the big card to save a trade you take (or would take).\n"
            "- Or add a trade you took yourself, or turn on **auto-log** in the Scanner to save every green signal.\n"
            "- From then on the tool follows the real price and marks each trade **✅ win**, **❌ loss** or "
            "**💀 liquidated** by itself — nothing to update by hand.\n"
            "- After **30 finished trades** you get a first honest answer: does this work for *you*?\n"
            "- Saved in `journal/trades.csv` in the project folder (opens in Excel)."
        )
        st.subheader("4 · Leverage & PnL tab")
        st.markdown(
            "- Prefilled from the current signal — or type your own entry and stop-loss.\n"
            "- **Use Nx leverage** = the safest leverage for *your* balance, risk % and margin. "
            "The 👉 limit is the one that decided it.\n"
            "- The table shows every leverage with the **same margin**: profit at each TP, loss at the stop, "
            "and :red[💀 rows] where Binance would liquidate you **before** your stop-loss.\n"
            "- **Place it in the Binance app** gives the exact steps with your numbers."
        )
        st.subheader("5 · Track record tab")
        st.markdown(
            "- A **simulation** of your account if you had followed every past signal, one at a time.\n"
            "- **Worst drop** and **losing streak** show the pain you must be ready for.\n"
            "- **Which exit works best** compares TP½, TP1, TP2, TP3, half-and-half and trailing stop on the same signals."
        )
        st.subheader("6 · Words used here")
        st.markdown(
            "- **R** = what you risk: the distance from entry to stop-loss. +2R = you win twice what you risked.\n"
            "- **TP½ / TP1 / TP2 / TP3** = take-profit at 0.5R / 1R / 2R / 3R.\n"
            "- **Needs X%** = the win rate you need just to break even after Binance fees.\n"
            "- **Past X% of N** = how often this setup reached that target before, on this coin and timeframe. "
            ":green[Green] = beat the needed rate.\n"
            "- **Rule score** = how many rules agree (0–100). It is *not* a win chance.\n"
            "- **ROE** = profit ÷ margin, the % Binance shows on your position.\n"
            "- **Verdict** = whether past signals made money and whether that could just be luck."
        )
        st.subheader("7 · Before you trade")
        st.warning(
            "These are rule-based signals, not predictions. In our research most coins and timeframes showed "
            "**no proven edge**, and lower timeframes (5m/15m) lose to fees. Use low leverage, always set the "
            "stop-loss in Binance right after entering, and never risk more than you can lose.",
            icon="⚠️",
        )


def body(o) -> None:
    try:
        with st.spinner(f"Reading {o.coin} {o.tf} candles and testing every past signal…"):
            a, _ = analyze(o.coin, o.market, o.tf, o.bars, o.fee)
    except Exception as e:
        st.error(f"Could not load **{o.coin}** on Binance {o.market}: {e}")
        st.stop()
    rp = replace(a.cfg.risk, balance=o.balance, risk_pct=o.risk_pct, margin=o.margin,
                 max_leverage=o.max_lev, mmr_pct=o.mmr)
    if o.market == "spot":
        rp = replace(rp, max_leverage=1, leverage_table=(1,))
    run_every = REFRESH[o.refresh]

    header(a, o.refresh)
    act = a.active_setup()
    hero(a, act)
    if act:
        track_button(a, act, o, rp)
    snapshot(a)

    chart_tab, scan_tab, journal_tab_, lev_tab, record_tab, help_tab = st.tabs(
        ["📈  Chart", "🔎  Scanner", "📒  Journal", "🧮  Leverage & PnL", "📊  Track record", "📖  How to read this"])
    with chart_tab:
        legend(o.plan, o.market)
        fig = build_chart(a, act, view=o.view, plan=o.plan, layers=o.layers)
        st.plotly_chart(fig, theme=None, config=PLOT_CONFIG)
        track_summary(a, o.plan)
    with scan_tab:
        scanner_tab(o, rp, run_every)
    with journal_tab_:
        journal_tab(o)
    with lev_tab:
        leverage_tab(a, act, rp, o.plan)
    with record_tab:
        track_tab(a, o.plan, rp)
    with help_tab:
        how_to_read()
    st.html('<div class="foot">Signal Desk · public Binance data · rules-based analysis, not financial advice</div>')


def main() -> None:
    st.set_page_config(page_title="Signal Desk", page_icon="📈", layout="wide")
    st.html(CSS)
    o = sidebar()
    opened = st.session_state.pop("opened", None)
    if opened:
        st.toast(f"Opened {opened} · {o.tf} — the top card, chart and tabs now show {opened}", icon="📈")
    st.fragment(run_every=REFRESH[o.refresh])(body)(o)


main()
