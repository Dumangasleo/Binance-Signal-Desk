from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .backtest import TARGET_R

BG = "#0b0f19"
GRID = "rgba(148,163,184,0.07)"
TEXT = "#94a3b8"
BRIGHT = "#e2e8f0"
UP = "#22c55e"
DOWN = "#ef4444"
AMBER = "#f59e0b"
GREY = "#94a3b8"
EMA_STYLE = (("ema_slow", "#f59e0b"), ("ema_trend", "#38bdf8"), ("ema_long", "#a78bfa"))
OUTCOMES = {
    "win": (UP, "Past signal: made money"),
    "loss": (DOWN, "Past signal: hit stop-loss"),
    "open": (GREY, "Past signal: still open"),
}
RESULT_TEXT = {
    "TP": "hit the target",
    "SL": "hit the stop-loss",
    "TIME": "closed at the time limit",
    "TRAIL": "closed by the trailing stop",
    "TP1+BE": "half at TP1, rest at break-even",
    "OPEN": "still open",
}
TARGET_NAMES = ("TP½", "TP1", "TP2", "TP3")
LAYERS = ("signals", "setup", "zones", "patterns", "ema")
PLOT_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
}


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def local_times(df):
    tz = datetime.now().astimezone().tzinfo
    return df["dt"].dt.tz_convert(tz).dt.tz_localize(None)


def side_word(market: str, long: bool) -> str:
    if market == "futures":
        return "LONG" if long else "SHORT"
    return "BUY" if long else "SELL"


def outcome_of(result) -> str:
    r, outcome, _ = result
    if outcome == "OPEN":
        return "open"
    return "win" if r > 0 else "loss"


def exit_price(t, r: float, fee: float) -> float:
    d = 1 if t.side == "LONG" else -1
    risk = abs(t.entry - t.sl)
    return (r * risk + t.entry * (d + fee)) / (d - fee)


def _panel_title(fig, row: int, text: str) -> None:
    suffix = "" if row == 1 else str(row)
    fig.add_annotation(
        xref=f"x{suffix} domain", yref=f"y{suffix} domain", x=0, y=1, xanchor="left", yanchor="top",
        text=text, showarrow=False, font=dict(size=11, color=TEXT), bgcolor=rgba(BG, 0.7),
    )


def _signals(fig, a, x, start: int, plan: str) -> None:
    fee = a.cfg.risk.taker_fee_pct / 100
    groups = {k: [] for k in OUTCOMES}
    for t in a.backtest.trades:
        if t.signal_idx >= start:
            groups[outcome_of(t.results[plan])].append(t)

    for key, trades in groups.items():
        if not trades:
            continue
        color, label = OUTCOMES[key]
        xs, ys, symbols, texts, positions, hovers = [], [], [], [], [], []
        line_x, line_y = [], []
        for t in trades:
            long = t.side == "LONG"
            j = t.signal_idx
            r, outcome, exit_idx = t.results[plan]
            xs.append(x.iat[j])
            ys.append(a.l[j] - 0.6 * a.atr[j] if long else a.h[j] + 0.6 * a.atr[j])
            symbols.append("triangle-up" if long else "triangle-down")
            texts.append(side_word(a.md.market, long))
            positions.append("bottom center" if long else "top center")
            result = RESULT_TEXT.get(outcome, outcome)
            hovers.append(
                f"<b>{'▲' if long else '▼'} {side_word(a.md.market, long)}</b> · {t.kind}<br>"
                f"Entry {a.fmt(t.entry)} · Stop {a.fmt(t.sl)} · TP1 {a.fmt(t.tps[0])}<br>"
                f"Result: {result}" + ("" if outcome == "OPEN" else f" ({r:+.2f}R)") + "<br>"
                f"Rule score {t.confidence}/100"
            )
            if outcome != "OPEN" and plan != "SCALE":
                line_x += [x.iat[t.entry_idx], x.iat[exit_idx], None]
                line_y += [t.entry, exit_price(t, r, fee), None]
        if line_x:
            fig.add_trace(go.Scatter(
                x=line_x, y=line_y, mode="lines", line=dict(color=rgba(color, 0.55), width=1.2, dash="dot"),
                hoverinfo="skip", showlegend=False, legendgroup=key,
            ), 1, 1)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text", name=label, legendgroup=key,
            marker=dict(symbol=symbols, size=13, color=color, line=dict(color=BG, width=1)),
            text=texts, textposition=positions, textfont=dict(size=9, color=color),
            hovertext=hovers, hovertemplate="%{hovertext}<extra></extra>",
        ), 1, 1)


def nearby_zones(a, live: float, per_side: int = 2) -> list:
    zones = a.zones_at(a.last_closed)
    below = sorted([z for z in zones if z.high < live], key=lambda z: live - z.high)[:per_side]
    above = sorted([z for z in zones if z.low > live], key=lambda z: z.low - live)[:per_side]
    inside = [z for z in zones if z.low <= live <= z.high]
    return below + inside + above


def _zones(fig, a, x, start: int, right, lo: float, hi: float, live: float) -> None:
    span = hi - lo
    for z in nearby_zones(a, live):
        if z.high < lo - 0.05 * span or z.low > hi + 0.05 * span:
            continue
        if z.high < live:
            color, label = UP, "Support"
        elif z.low > live:
            color, label = DOWN, "Resistance"
        else:
            color, label = AMBER, "Price is inside this zone"
        fig.add_shape(type="rect", x0=x.iat[start], x1=right, y0=z.low, y1=z.high,
                      fillcolor=rgba(color, 0.09), line_width=0, layer="below", row=1, col=1)
        fig.add_annotation(x=x.iat[start], y=z.high, xanchor="left", yanchor="bottom", showarrow=False,
                           text=f"{label} · {z.touches} touches", font=dict(size=10, color=rgba(color, 0.85)),
                           row=1, col=1)


def _patterns(fig, a, x, start: int) -> None:
    for p in a.patterns_at(a.last_closed, include_recent=True):
        if not p.lines or max(seg[2] for seg in p.lines) < start:
            continue
        color = UP if p.direction > 0 else DOWN if p.direction < 0 else AMBER
        xs, ys = [], []
        for i1, p1, i2, p2 in p.lines:
            xs += [x.iat[i1], x.iat[i2], None]
            ys += [p1, p2, None]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", name=f"Pattern: {p.name}", line=dict(color=color, width=2, dash="dash"),
            hoverinfo="skip",
        ), 1, 1)
        last = max(p.lines, key=lambda seg: seg[2])
        fig.add_annotation(x=x.iat[last[2]], y=last[3], text=f"{p.name} ({p.status})", showarrow=False,
                           xanchor="right", yanchor="bottom", font=dict(size=11, color=color), row=1, col=1)


def _setup_box(fig, a, x, right, act) -> tuple[float, float]:
    s = act.setup
    long = s.side == "LONG"
    side_color = UP if long else DOWN
    x0 = x.iat[s.index]
    fig.add_shape(type="rect", x0=x0, x1=right, y0=s.entry, y1=s.tps[2],
                  fillcolor=rgba(UP, 0.10), line_width=0, layer="below", row=1, col=1)
    fig.add_shape(type="rect", x0=x0, x1=right, y0=s.entry, y1=s.sl,
                  fillcolor=rgba(DOWN, 0.13), line_width=0, layer="below", row=1, col=1)

    away = "bottom" if long else "top"
    toward = "top" if long else "bottom"
    levels = [("Entry", s.entry, BRIGHT, "solid", toward, ""), ("Stop-loss", s.sl, DOWN, "solid", toward, " · −1R")]
    for plan, name, price in zip(("TPH", "TP1", "TP2", "TP3"), TARGET_NAMES, s.all_targets):
        levels.append((name, price, UP, "dash", away, f" · +{TARGET_R[plan]:g}R"))
    for name, price, color, dash, anchor, tag in levels:
        fig.add_shape(type="line", x0=x0, x1=right, y0=price, y1=price,
                      line=dict(color=color, width=1.4, dash=dash), row=1, col=1)
        pct = "" if name == "Entry" else f" ({(price - s.entry) / s.entry * 100:+.2f}%)"
        fig.add_annotation(x=right, y=price, xanchor="right", yanchor=anchor, showarrow=False, xshift=-6,
                           text=f"<b>{name}</b> {a.fmt(price)}{pct}{tag}", font=dict(size=11, color=color),
                           bgcolor=rgba(BG, 0.6), row=1, col=1)

    tip = a.l[s.index] if long else a.h[s.index]
    fig.add_annotation(x=x0, y=tip, text=f"<b>{'▲' if long else '▼'} {side_word(a.md.market, long)} HERE</b>", showarrow=True,
                       arrowhead=2, arrowsize=1.2, arrowwidth=2, arrowcolor=side_color, ax=-70, ay=55 if long else -55,
                       font=dict(color="#0b0f19", size=12), bgcolor=side_color, borderpad=5, row=1, col=1)
    prices = [s.sl, *s.all_targets]
    return min(prices), max(prices)


def build_chart(a, act, *, view: int, plan: str, layers: set, height: int = 880) -> go.Figure:
    df = a.df
    x = local_times(df)
    n = len(df)
    start = max(0, n - view)
    xv = x.iloc[start:]
    step = x.iat[-1] - x.iat[-2]
    right = x.iat[-1] + step * max(8, view // 7)
    live = a.c[a.last_index]
    decimals = a.md.decimals

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.61, 0.13, 0.13, 0.13])
    fig.add_trace(go.Candlestick(
        x=xv, open=df["open"].iloc[start:], high=df["high"].iloc[start:], low=df["low"].iloc[start:],
        close=df["close"].iloc[start:], name="Price", showlegend=False,
        increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
        decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN),
        yhoverformat=f",.{decimals}f",
    ), 1, 1)

    lo = float(np.nanmin(a.l[start:]))
    hi = float(np.nanmax(a.h[start:]))

    if "ema" in layers:
        periods = {"ema_slow": a.cfg.ind.ema_slow, "ema_trend": a.cfg.ind.ema_trend, "ema_long": a.cfg.ind.ema_long}
        for col, color in EMA_STYLE:
            fig.add_trace(go.Scatter(
                x=xv, y=df[col].iloc[start:], mode="lines", name=f"EMA {periods[col]}",
                line=dict(color=color, width=1.3), opacity=0.85, yhoverformat=f",.{decimals}f",
            ), 1, 1)
    if "zones" in layers:
        _zones(fig, a, x, start, right, lo, hi, live)
    if "patterns" in layers:
        _patterns(fig, a, x, start)
    if "signals" in layers:
        _signals(fig, a, x, start, plan)
    if "setup" in layers and act is not None:
        s_lo, s_hi = _setup_box(fig, a, x, right, act)
        lo, hi = min(lo, s_lo), max(hi, s_hi)

    up_candle = a.c[a.last_index] >= a.o[a.last_index]
    tag_color = UP if up_candle else DOWN
    fig.add_shape(type="line", xref="x domain", x0=0, x1=1, y0=live, y1=live,
                  line=dict(color=rgba(tag_color, 0.7), width=1, dash="dot"), row=1, col=1)
    fig.add_annotation(xref="paper", x=1, xanchor="left", y=live, yref="y", showarrow=False,
                       text=f"<b>{a.fmt(live)}</b>", font=dict(color="#0b0f19", size=11),
                       bgcolor=tag_color, borderpad=3)

    fig.add_trace(go.Bar(x=xv, y=df["taker_buy"].iloc[start:], name="Buy volume", marker_color=rgba(UP, 0.7),
                         showlegend=False, hovertemplate="Buy %{y:,.0f}<extra></extra>"), 2, 1)
    fig.add_trace(go.Bar(x=xv, y=df["taker_sell"].iloc[start:], name="Sell volume", marker_color=rgba(DOWN, 0.7),
                         showlegend=False, hovertemplate="Sell %{y:,.0f}<extra></extra>"), 2, 1)

    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(148,163,184,0.05)", line_width=0, row=3, col=1)
    for level, color in ((70, DOWN), (30, UP)):
        fig.add_hline(y=level, line=dict(color=rgba(color, 0.45), width=1, dash="dot"), row=3, col=1)
    fig.add_trace(go.Scatter(x=xv, y=df["rsi"].iloc[start:], mode="lines", name="RSI", showlegend=False,
                             line=dict(color="#c084fc", width=1.4), hovertemplate="RSI %{y:.0f}<extra></extra>"), 3, 1)

    imb = (df["flow_imb"].iloc[start:] * 100).astype(float)
    fig.add_trace(go.Scatter(x=xv, y=imb.clip(lower=0), mode="lines", fill="tozeroy", showlegend=False,
                             line=dict(color=UP, width=1), fillcolor=rgba(UP, 0.25), name="Buyers stronger",
                             hovertemplate="Buy pressure %{y:+.1f}%<extra></extra>"), 4, 1)
    fig.add_trace(go.Scatter(x=xv, y=imb.clip(upper=0), mode="lines", fill="tozeroy", showlegend=False,
                             line=dict(color=DOWN, width=1), fillcolor=rgba(DOWN, 0.25), name="Sellers stronger",
                             hoverinfo="skip"), 4, 1)
    fig.add_hline(y=0, line=dict(color="rgba(148,163,184,0.35)", width=1), row=4, col=1)

    _panel_title(fig, 2, "Volume — <span style='color:#22c55e'>buyers</span> vs <span style='color:#ef4444'>sellers</span>")
    _panel_title(fig, 3, "RSI — above 70 overheated · below 30 oversold")
    _panel_title(fig, 4, f"Buy pressure (last {a.cfg.flow.window} candles) — above 0 = buyers in control")

    pad = max(0.04 * (hi - lo), float(a.atr[a.last_closed]))
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=TEXT, size=12),
        margin=dict(l=8, r=92, t=40, b=8), hovermode="x unified", dragmode="pan", barmode="stack", bargap=0.12,
        legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#111827", bordercolor="#334155", font=dict(color=BRIGHT, size=12)),
        uirevision=f"{a.md.symbol}-{a.md.timeframe}-{view}",
    )
    fig.update_xaxes(range=[x.iat[start], right], gridcolor=GRID, rangeslider_visible=False, showspikes=True,
                     spikemode="across", spikesnap="cursor", spikethickness=1, spikecolor="#475569", spikedash="dot")
    fig.update_yaxes(side="right", gridcolor=GRID, zeroline=False, tickfont=dict(size=10), showspikes=True,
                     spikemode="across", spikethickness=1, spikecolor="#475569", spikedash="dot")
    fig.update_yaxes(range=[lo - pad, hi + pad], tickformat=f",.{decimals}f", row=1, col=1)
    fig.update_yaxes(tickformat="~s", row=2, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 70], row=3, col=1)
    fig.update_yaxes(ticksuffix="%", row=4, col=1)
    return fig


def _small_layout(fig, height: int) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=TEXT, size=12),
        margin=dict(l=8, r=8, t=30, b=8), showlegend=False,
        hoverlabel=dict(bgcolor="#111827", bordercolor="#334155", font=dict(color=BRIGHT, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, side="right")
    return fig


def equity_chart(a, taken: list, plan: str, balance: float, risk_pct: float, height: int = 360) -> go.Figure:
    x = local_times(a.df)
    first = taken[0][0]
    xs, ys, colors, hovers = [x.iat[first.entry_idx]], [balance], [GREY], [f"Start · {balance:,.2f} USDT"]
    equity = balance
    for t, r in taken:
        equity *= 1 + r * risk_pct / 100
        exit_idx = t.results[plan][2]
        xs.append(x.iat[exit_idx])
        ys.append(equity)
        colors.append(UP if r > 0 else DOWN)
        side = ("▲ " if t.side == "LONG" else "▼ ") + side_word(a.md.market, t.side == "LONG")
        hovers.append(f"{side} · {t.kind}<br>{r:+.2f}R → balance {equity:,.2f} USDT")
    line = UP if equity >= balance else DOWN
    fig = go.Figure()
    fig.add_hline(y=balance, line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"),
                  annotation_text="starting balance", annotation_position="top left",
                  annotation_font=dict(size=10, color=TEXT))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=line, width=2.2, shape="hv"),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=colors, size=7, line=dict(color=BG, width=1)),
                             hovertext=hovers, hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_yaxes(tickformat=",.0f", ticksuffix=" USDT")
    return _small_layout(fig, height)


def liquidation_chart(scenarios: list, sl_pct: float, buffer: float, suggested: int, height: int = 340) -> go.Figure:
    labels = [f"{sc.lev}x" for sc in scenarios]
    dist = [sc.liq_dist * 100 for sc in scenarios]
    colors = [DOWN if sc.liq_before_sl else AMBER if sc.tight else UP for sc in scenarios]
    widths = [3 if sc.lev == suggested else 0 for sc in scenarios]
    fig = go.Figure(go.Bar(
        x=labels, y=dist, marker=dict(color=colors, line=dict(color=BRIGHT, width=widths)),
        text=[f"{v:.1f}%" for v in dist], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: liquidated after a %{y:.2f}% move against you<extra></extra>",
    ))
    fig.add_hline(y=sl_pct, line=dict(color=DOWN, width=1.5, dash="dash"),
                  annotation_text=f"your stop-loss · {sl_pct:.2f}% away", annotation_position="bottom right",
                  annotation_font=dict(size=11, color=DOWN))
    fig.add_hline(y=sl_pct * buffer, line=dict(color=AMBER, width=1, dash="dot"),
                  annotation_text=f"safe line · {buffer:g}× the stop", annotation_position="top right",
                  annotation_font=dict(size=10, color=AMBER))
    lo = min(min(dist), sl_pct) * 0.5
    hi = max(dist) * 2.2
    fig.update_yaxes(type="log", range=[np.log10(lo), np.log10(hi)], dtick=1, title_text="move until liquidation (%)",
                     title_font=dict(size=11), ticksuffix="%")
    return _small_layout(fig, height)


def journal_chart(done, balance: float, height: int = 320) -> go.Figure:
    tz = datetime.now().astimezone().tzinfo
    d = done.sort_values("exit_time")
    x = pd.to_datetime(d["exit_time"], unit="ms", utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    y = balance + d["pnl"].cumsum()
    first = pd.to_datetime(d["filled_time"].min(), unit="ms", utc=True).tz_convert(tz).tz_localize(None)
    xs = [first, *x]
    ys = [balance, *y]
    colors = [GREY] + [UP if p > 0 else DOWN for p in d["pnl"]]
    hovers = ["Start"] + [
        f"{c} {s} · {p:+,.2f} USDT → {b:,.2f}" for c, s, p, b in zip(d["coin"], d["side"], d["pnl"], y)
    ]
    fig = go.Figure()
    fig.add_hline(y=balance, line=dict(color="rgba(148,163,184,0.45)", width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=UP if ys[-1] >= balance else DOWN,
                                                                     width=2.2, shape="hv"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(color=colors, size=8, line=dict(color=BG, width=1)),
                             hovertext=hovers, hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_yaxes(tickformat=",.2f", ticksuffix=" USDT")
    return _small_layout(fig, height)
