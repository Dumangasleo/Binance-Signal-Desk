# Signal Desk

A technical-analysis **trade guide** for Binance coins. Type a coin, get a read of the market
(regime, bias, support/resistance, candlestick and chart patterns) and — when the rules line up — a
trade plan with entry, stop-loss, take-profits and a leverage/PnL table.

It does **not** place orders and needs **no API keys**. You execute manually in the Binance app.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Dashboard (web UI)

```powershell
.venv\Scripts\python -m streamlit run dashboard.py
```

Then open http://localhost:8501 in your browser. Stop it with `Ctrl+C` in the terminal.

- **Top card**: ▲ LONG / ▼ SHORT / ⏸ WAIT in plain words, with a Binance-style action button
  (green **▲ Buy / Long**, red **▼ Sell / Short**, grey **No position**; faded when the setup is weak,
  late or lost money before), plus entry, stop-loss and TP½–TP3. Each target shows the win rate you
  need after fees and how often this setup reached it before. On Spot, a SHORT becomes "sell / stay out".
- **Long / short bias** meter: which way the indicators lean (SHORT ← → LONG) — not a signal by itself.
- **Chart**: candles, buy/sell volume, EMAs, support/resistance, chart patterns, RSI and buy pressure.
  Past signals are drawn as ▲ LONG / ▼ SHORT marks (BUY / SELL on spot), colored by what happened next
  (green = profit, red = stop-loss, grey = still open) for the exit you pick in the sidebar. The current
  setup is drawn as a profit/risk box with labeled Entry, Stop-loss and TP lines.
- **Scanner** tab: scans the top 10/20/30 coins by 24h volume (or your own list) on the sidebar
  timeframe in ~10–20 s. Signal cards (strongest first) with entry, stop, TP1, suggested leverage and
  history; a table of every coin with action, mood, bias and buyer share. **Open ▶** or a row click
  loads that coin. Uses 1,000 candles per coin for speed, so its history can differ from the full view.
- **📒 Journal** tab — forward test. Save a signal with **📒 Track this signal** (under the big card), add a
  trade you took yourself, or turn on **auto-log** in the Scanner to save every valid signal. From then
  on the tool follows real prices and marks each trade ✅ win / ❌ loss / 💀 liquidated by itself (same
  first-touch logic as the backtest, cross-checked on 686 trades; liquidation before the stop loses the
  whole margin; unfilled entries are marked missed after 12 candles). Shows wins/losses, win rate vs
  needed, average R, USDT P/L, equity curve and progress to 30 trades. Stored in `journal/trades.csv`.
- **Auto-refresh** (sidebar): Off / 1 / 5 / 15 min. The scanner re-scans at most every 5 minutes and
  shows a pop-up when a new LONG/SHORT signal appears.
- **Leverage & PnL** tab: prefilled from the current signal (or a practice plan at the live price);
  edit entry/stop to plan your own trade. Shows the suggested leverage for your balance, risk % and
  margin, which of the three limits decided it, a table of every leverage (liquidation, loss at stop,
  profit at each TP, status), a liquidation-distance chart, and the exact steps for the Binance app.
- **Track record** tab: account simulation (one trade at a time, your risk %) with an equity curve,
  win rate, worst drop and losing streak; a comparison of all exit styles; results by setup type and
  rule score; the latest signals with their outcome.
- **How to read this** tab explains every element; hover any card for a tooltip.

Account settings (balance, max loss %, margin, highest leverage) are in the sidebar. Signals use a
share of your risk based on their rule score (as in the terminal report); your own plans use your full risk %.

## Usage (terminal)

```powershell
.venv\Scripts\python -m signaldesk SOL
.venv\Scripts\python -m signaldesk BTC ETH DOGE -t 1h
.venv\Scripts\python -m signaldesk PEPE --balance 250 --risk 1 --margin 20
.venv\Scripts\python -m signaldesk SOL -m spot
```

| Option | Default | Meaning |
|---|---|---|
| `-t` | `15m` | Timeframe. Higher timeframe for confirmation is picked automatically (15m → 4h, 1h → 4h, 4h → 1d). |
| `-m` | `futures` | `futures` (USDⓈ-M perpetuals) or `spot` |
| `--bars` | `1500` | Candles of history to load |
| `--balance` | `100` | Account balance (USDT) |
| `--risk` | `1` | Max loss per trade, % of balance |
| `--margin` | `10` | Margin you put per trade (USDT) |
| `--mmr` | `0.5` | Maintenance margin rate %, check the coin's leverage bracket on Binance |
| `--fee` | `0.05` | Fee % per side (taker 0.05, maker 0.02) used in PnL and backtest |
| `-b`, `--backtest` | off | Full backtest panel per coin, plus a summary table when several coins are given |

## Backtest

Every analysis also replays the same rules over the loaded history (default 3,000 candles):

- entry at the **next candle's open** after the signal candle closes; SL/TP at the printed prices
- if a candle touches both SL and TP, **SL is assumed first**; gaps through the stop fill at the open
- taker fee on both sides; trades time out after 96 candles
- six exit plans compared: all at TP½, TP1, TP2 or TP3; ½ at TP1 → SL to breakeven → ½ at TP2; and a
  3×ATR trailing stop
- a setup that fired within the previous 3 candles on the same side is not counted twice

The live trade plan shows the history of *that* setup on *that* coin and timeframe, and is marked
**NEGATIVE HISTORY — skip** when it lost money. The verdict uses a t-statistic so a lucky streak is not
called an edge.

`tests/test_lookahead.py` cuts the data at a candle and checks every decision at that candle is identical
to the full-data run, i.e. no decision peeks at future candles. Run with
`.venv\Scripts\python -m pytest -q tests` (needs network).

### What it found (Nov 2026, BTC/ETH/SOL/DOGE/XRP/BNB)

| Timeframe | Sample | Avg R per trade after fees | Notes |
|---|---|---|---|
| 15m | 81 days, 2,689 trades | −0.30R | ≈ 0R before fees; tight stops (~0.4%) make taker fees cost ~0.3R per trade |
| 1h | 157 days, 1,475 trades | −0.19R | negative even before fees |
| 4h | 463 days, ~1,000 trades | ≈ 0R | some coins +0.1–0.17R but t ≤ 1.2 — indistinguishable from luck |

Research run on the top 20 coins (Nov 2026, 32,788 simulated trades, `research/2026-11-04-research.txt`):
the current rules made 17,078 predictions — 8,449 wins / 8,629 losses with a TP1 exit (49.5%, while 51–59%
was needed to break even after fees). Direction one day after the signal was right 46.7–50.6% of the time,
i.e. a coin flip. Of 60 strategy/timeframe/exit combinations, the top 5 on the training period all failed
on the untouched test period.

The rule score does not predict outcomes (higher buckets do not win more often). In short: these textbook
rules have no proven edge yet. The tool's current value is the honest history, the risk/leverage math, and
the discipline of "no setup → no trade".

## How it decides

1. **Regime** per candle: `TRENDING UP/DOWN` (ADX ≥ 22 + EMA50/200 stack + slope), `RANGING` (ADX < 18),
   `VOLATILE` (ATR > 2× its normal), else `MIXED`.
2. **Bias score** −100…+100: weighted vote of HTF trend, EMA 50/200, Supertrend, EMA 9/21, MACD, RSI, volume.
   Dampened ×0.6 when ADX < 20.
3. **Levels**: swing pivots clustered into support/resistance zones (≥ 2 touches).
4. **Candles**: engulfing, hammer/pin bar, shooting star, morning/evening star, doji.
5. **Chart patterns**: double top/bottom, (inverse) head & shoulders, ascending/descending/symmetrical
   triangle, rising/falling wedge, rectangle, bull/bear flag — reported as `forming` (watch level) or
   `confirmed` (closed beyond the trigger within the last 3 candles).
6. **Setups** — only the one that fits the regime:
   - *Trend pullback* — trending market, pullback to EMA21, trigger candle, RSI not stretched.
   - *Breakout* — confirmed chart pattern or close through a ≥ 3-touch zone on strong volume.
   - *Range reversal* — ranging market, rejection candle at a support/resistance zone.
   Higher-timeframe trend against the trade blocks the setup.
7. **Stop-loss** from structure (swing / zone / breakout level), clamped to 0.8–3 ATR. Setups whose stop is
   farther than a per-timeframe cap (15m 10%, 1h 12%, 4h 20%, 1d 30%, roughly the 99th percentile on normal
   coins) or with a target ≤ 0 are skipped — this only removes extreme moves on very volatile coins.
   TP½/TP1/TP2/TP3 at 0.5R/1R/2R/3R. For each target the plan shows the chance if the market were random
   (1/(1+R)), the win rate needed to break even after fees, and that setup's actual hit rate on this coin.
8. **Leverage**: suggested = min(liquidation stays ≥ 1.5× farther than the SL, your risk-% rule with your margin),
   scaled by setup confidence. The table marks leverages that get **liquidated before the stop-loss**.

9. **Buy/sell volume (order flow)** from Binance's taker-buy volume per candle: buy share of the last candle,
   net buy/sell over the last 20 candles (Σ(buy−sell)/Σvolume), and divergence (price moved ≥ 1.5 ATR one way
   while net volume went the other way by ≥ 5%). Shown in the report and checked against each setup's side.

All detection uses only candles that were closed at that time (no look-ahead), so the same code can be backtested.

## Research (win/loss scoreboard)

```powershell
.venv\Scripts\python -m signaldesk.research                      # top 20 coins, 15m/1h/4h/1d
.venv\Scripts\python -m signaldesk.research --coins 10 --tfs 4h,1d
```

Downloads the top-N crypto USDT perpetuals by 24h volume (stock/commodity perps excluded), caches candles in
`data_cache/` for the day, and prints:

0. **Does buy/sell volume predict price?** Candles grouped into quintiles by buy share (→ next candle) and by
   20-candle net flow (→ 1 day later); average move per group, train and test, compared to round-trip fees.
   Then a head-to-head of the current rules with and without a flow-agreement filter.
1. **Current code scoreboard** — every prediction, wins, losses, win rate, the win rate *needed* to break even
   for that exit, average R, t-statistic, total R; plus direction accuracy one day after the signal.
2. **Training period** (first 65% of each coin's history) — current rules (with/without flow filter) and
   candidate strategies (Donchian 20/55 breakout with trend filter, Donchian 20 + flow confirmation, flow
   divergence reversal) × exits (TP1/TP2/TP3/scale-out/3×ATR trailing stop), ranked by t. All candidate
   parameters were fixed before the first run.
3. **Test period** (last 35%) — only the top 5 from training are checked here. PASS needs avg R > 0 and t ≥ 2.
4. Per-coin results for the best candidate.

Output is saved to `research/YYYY-MM-DD-research.txt`. Caveats: today's top-volume coins (survivorship bias),
overlapping trades make t-stats somewhat optimistic, and nothing models slippage beyond next-open entry.

## Liquidity sweep / stop-hunt scalping research

```powershell
.venv\Scripts\python -m signaldesk.research_sweep --coins BTC,ETH --days 365
```

Tests the popular "smart money" scalp: price pierces a confirmed swing low/high and closes back inside within
3 candles (pierce ≤ 1.5 ATR), entry next open, stop beyond the wick. Two setups (5m trigger / 15m levels /
1h trend, and 15m / 1h / 4h), four variants (sweep only, + 50/200 EMA trend filter, + CVD divergence, both),
two stop styles (tight just beyond the wick, or at least 0.8 ATR), taker 0.05% vs maker 0.02% fees, first 65%
of time = train, rest = test. Signals are proven look-ahead free by `tests/test_sweep.py` (each signal is
rebuilt with data ending at its own candle; injected leaks are caught).

**Result (Nov 2026, BTC + ETH, 365 days, ~5,600 sweeps on 5m):** nothing passed. Target-before-stop hit
rates were 37–52% — no better than a coin flip — so every variant lost money after fees: −0.66 to −1.06R per
trade with market orders and −0.14 to −0.46R with limit orders. CVD divergence helped slightly but stayed
negative; the trend filter did not help; on 15m the "reclaim" failed more often than random. Tight stops just
beyond the wick make it worse (median stop 0.17%, so fees ≈ 0.6R per trade). Report:
`research/YYYY-MM-DD-liquidity-sweep.txt`.

## Long-term mode (spot, no leverage)

```powershell
.venv\Scripts\python -m signaldesk.invest                         # default 12 large coins
.venv\Scripts\python -m signaldesk.invest BTC ETH SOL --weekly 20  # your list, 20 USDT/week budget
```

Uses Binance spot daily closes since 2017 and prints:

- **Today**: price vs 200-day MA, Mayer multiple (price ÷ 200-day MA) and where it ranks in the coin's own
  history, distance from all-time high, 90-day / 1-year return, volatility, trend-filter state (IN/OUT), and the
  smart-DCA amount for this week.
- **Momentum rotation pick**: top 3 coins by 90-day momentum that are above their 200-day MA (cash if BTC is
  below its own 200-day MA).
- **Backtests** with 0.1% fee per trade: buy & hold, 200-day MA filter, golden cross, equal-weight basket,
  momentum rotation (± BTC risk-off); per-coin comparison; weekly DCA vs smart DCA (2× below the 200-day MA,
  0.5× above 1.5× MA) with money-weighted return (IRR solved by Newton's method); returns per calendar year.

Caveats printed with the report: the coin list is today's survivors, past bull runs may not repeat, trend filters
mainly cut drawdowns. Output saved to `research/YYYY-MM-DD-long-term.txt`.

## Probability engine (own math)

```powershell
.venv\Scripts\python -m signaldesk.research_prob --coins 20 --tfs 15m,1h,4h,1d
```

- **Barrier formula** (Brownian motion with drift μ, volatility σ):
  P(TP before SL) = (e^{2μ·SL/σ²} − 1) / (e^{2μ·SL/σ²} − e^{−2μ·TP/σ²}), which is SL/(TP+SL) when μ = 0.
  So with no edge, TP = 0.25×SL already gives an 80% win rate — and exactly zero profit before fees.
- **Features** (`mathfeatures.py`): velocity and acceleration of log-price (1st/2nd derivative of a one-sided
  quadratic fit), σ-normalised momentum, Ornstein–Uhlenbeck z-score and mean-reversion speed, variance-ratio
  trendiness, volatility regime, plus buy/sell flow, trend, RSI, ADX.
- **Model** (`probmodel.py`): logistic regression fitted with Newton–Raphson (gradient + Hessian), one model per
  TP size (0.5×, 1×, 2× a 1.5-ATR stop), trained on the first 65% of every coin, purged at the split.
- **Rules tested on the last 35%**: best expected value ≥ +0.05R after fees; plus P ≥ 70% and P ≥ 80% variants.

Result (Nov 2026, 20 coins, 543k labelled situations): the probabilities are well calibrated but stay close to
the random-walk baseline (≈67% / 50% / 33% for 0.5× / 1× / 2×). Best test result: 1d, best-EV rule, 497 trades,
53.3% win vs 50.7% needed, +0.049R per trade, t = 1.1 (could be luck). P ≥ 70% rules reached 65–69% win rates
at roughly breakeven; P ≥ 80% almost never triggered. Nothing passed the out-of-sample test, so the engine is not
wired into the live report. Fitted models are saved in `models/`.

## Project layout

```
dashboard.py         Streamlit web dashboard
.streamlit/          dashboard theme and server settings
signaldesk/
  config.py          all tunable parameters
  data.py            Binance candles via ccxt (public endpoints)
  indicators.py      EMA, RSI, MACD, ATR, Supertrend, ADX, Bollinger
  scoring.py         bias score + higher-timeframe alignment
  regime.py          market regime classifier
  levels.py          pivots, zigzag, support/resistance zones
  candles.py         candlestick patterns
  chart_patterns.py  chart patterns
  setups.py          setup rules + confidence
  risk.py            liquidation price, leverage suggestion, PnL
  backtest.py        replay setups over history, exit plans (incl. trailing stop), stats, account sim
  orderflow.py       buy/sell volume features (buy share, net flow, CVD, divergence)
  strategies.py      candidate strategies for research (Donchian, flow filter, flow divergence)
  research.py        multi-coin win/loss scoreboard with train/test split
  mathfeatures.py    calculus/stochastic-process features (derivatives, OU, variance ratio)
  probmodel.py       barrier formula, labels, Newton–Raphson logistic regression
  research_prob.py   probability-engine research: calibration + trading rules on test data
  research_sweep.py  liquidity-sweep (stop-hunt) scalping research on BTC/ETH with train/test split
  invest.py          long-term mode: today view, rotation pick, strategy/DCA backtests
  analyzer.py        ties everything together for one coin
  report.py          terminal report
  charts.py          Plotly charts for the dashboard (signals, setup box, zones, equity, liquidation)
  scanner.py         multi-coin scan: top coins by volume, active setup + history per coin
  journal.py         forward-test journal: CSV storage, automatic win/loss/liquidation check, stats
tests/
  test_lookahead.py  proves decisions only use past candles
  test_journal.py    journal win/loss/liquidation/missed logic and storage
  test_setups.py     max-stop / positive-target filter
  test_sweep.py      liquidity-sweep signals are look-ahead free; stop placement
```

## Roadmap

- [x] Phase 0 — environment, Binance connectivity
- [x] Phase 1 — indicators, regime, patterns, setups, leverage calculator (CLI)
- [x] Phase 2 — per-coin backtest: win rate per setup type and score bucket, account sim, no-lookahead test
- [x] Phase 3a — Streamlit dashboard: chart with BUY/SELL marks, setup box, track record
- [x] Phase 3b — leverage & PnL tab with trade planner, track record tab with equity curve and exit comparison
- [x] Phase 3c — multi-coin scanner, Binance-style LONG/SHORT indicators, auto-refresh with new-signal pop-ups
- [ ] Phase 4 — optional ML meta-label (probability a setup hits TP before SL), walk-forward validated
- [ ] Phase 5 — optional Telegram alerts / sentiment

`_js_prototype/` is the earlier browser prototype, kept for reference.

**Not financial advice.** Rules applied to past prices are wrong often. Always set the stop-loss in Binance
immediately after entering, and never trade money you can't afford to lose.
