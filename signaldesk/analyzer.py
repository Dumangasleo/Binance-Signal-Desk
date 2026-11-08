from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import backtest as backtest_engine
from . import candles as cdl
from . import setups as setup_rules
from .chart_patterns import detect_all
from .config import Config
from .data import MarketData
from .indicators import add_indicators
from .levels import PivotBook, build_zones
from .orderflow import add_flow
from .regime import classify
from .scoring import align_htf, confluence, htf_trend_values


@dataclass
class ActiveSetup:
    setup: object
    bars_ago: int
    status: str
    late: bool


class Analyzer:
    def __init__(self, md: MarketData, cfg: Config):
        self.md = md
        self.cfg = cfg
        self.fmt = md.fmt
        self.htf_tf = md.htf

        df = add_indicators(md.df, cfg.ind)
        self.htf_df = None
        htf_vals = None
        if md.htf_df is not None and len(md.htf_df) > cfg.ind.ema_trend + cfg.ind.st_period:
            hdf = add_indicators(md.htf_df, cfg.ind)
            hdf["regime"], _ = classify(hdf, cfg.regime)
            self.htf_df = hdf
            htf_vals = align_htf(df, hdf, htf_trend_values(hdf))

        score, contrib, choppy = confluence(df, htf_vals, cfg.score)
        regime, atr_ratio = classify(df, cfg.regime)
        df["score"] = score
        df["regime"] = regime
        df["atr_ratio"] = atr_ratio
        df["htf"] = htf_vals if htf_vals is not None else np.nan
        df = add_flow(df, cfg.flow)
        self.df = df
        self.contrib = contrib
        self.choppy = choppy.to_numpy()
        self.candles = cdl.detect(df)
        self.book = PivotBook(df, cfg.pattern.pivot_bars)

        self.o, self.h, self.l, self.c, self.v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
        self.atr = df["atr"].to_numpy()
        self.ema_slow = df["ema_slow"].to_numpy()
        self.ema_trend = df["ema_trend"].to_numpy()
        self.ema_long = df["ema_long"].to_numpy()
        self.buy_ratio = df["buy_ratio"].to_numpy(dtype=float)
        self.flow_imb = df["flow_imb"].to_numpy(dtype=float)
        self.price_move_atr = df["price_move_atr"].to_numpy(dtype=float)
        self.rsi = df["rsi"].to_numpy()
        self.adx = df["adx"].to_numpy()
        self.vol_sma = df["vol_sma"].to_numpy()
        self.score = df["score"].to_numpy()
        self.htf = df["htf"].to_numpy(dtype=float)
        self.trend_v = ((np.sign(df["ema_trend"] - df["ema_long"]) + np.sign(df["close"] - df["ema_long"])) / 2).to_numpy()
        self.regime = df["regime"].to_numpy()

    @cached_property
    def backtest(self):
        return backtest_engine.run(self)

    def history_for(self, kind: str, side: str, confidence: int | None = None):
        trades = [t for t in self.backtest.trades if t.kind == kind and t.side == side]
        same = backtest_engine.group_stats(trades)
        bucket = None
        if confidence is not None:
            edges = self.cfg.backtest.buckets
            label = backtest_engine.bucket_of(confidence, edges)
            in_bucket = [t for t in self.backtest.trades if backtest_engine.bucket_of(t.confidence, edges) == label]
            bucket = (label, backtest_engine.group_stats(in_bucket))
        return same, bucket

    @property
    def last_index(self) -> int:
        return len(self.c) - 1

    @property
    def last_closed(self) -> int:
        closed = np.flatnonzero(self.df["closed"].to_numpy())
        return int(closed[-1]) if len(closed) else self.last_index

    def zones_at(self, i: int):
        p = self.cfg.pattern
        return build_zones(self.book.upto(i, p.zone_lookback), self.atr[i], p)

    def patterns_at(self, i: int, include_recent: bool = False):
        return detect_all(self.book, self.h, self.l, self.c, self.atr, i, self.cfg.pattern, include_recent)

    def setups_at(self, i: int, zones=None, patterns=None):
        zones = self.zones_at(i) if zones is None else zones
        patterns = self.patterns_at(i) if patterns is None else patterns
        return setup_rules.find(self, i, zones, patterns)

    def active_setup(self) -> ActiveSetup | None:
        i = self.last_closed
        for k in range(self.cfg.setup.valid_bars):
            j = i - k
            found = self.setups_at(j)
            if not found:
                continue
            s = found[0]
            long = s.side == "LONG"
            stopped = tp1 = False
            for t in range(j + 1, self.last_index + 1):
                if (long and self.l[t] <= s.sl) or (not long and self.h[t] >= s.sl):
                    stopped = True
                    break
                if (long and self.h[t] >= s.tps[0]) or (not long and self.l[t] <= s.tps[0]):
                    tp1 = True
            if stopped:
                return None
            live = self.c[self.last_index]
            moved_r = (live - s.entry) / s.risk * s.direction
            status = "fresh (last closed candle)" if k == 0 else f"triggered {k} candle{'s' if k > 1 else ''} ago, still valid"
            if tp1:
                status = "TP1 already hit — you are late"
            return ActiveSetup(s, k, status, late=tp1 or moved_r > 0.5)
        return None
