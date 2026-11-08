import dataclasses

import numpy as np
import pytest

from signaldesk.analyzer import Analyzer
from signaldesk.config import Config
from signaldesk.data import load

CUTS = list(range(400, 1490, 30))


@pytest.fixture(scope="module")
def market():
    cfg = Config(bars=1500)
    md = load("BTC", cfg.timeframe, cfg.market, cfg.bars, cfg.htf, cfg.htf_bars)
    return cfg, md, Analyzer(md, cfg)


def snapshot(a, i):
    setups = [(s.kind, s.side, round(s.entry, 8), round(s.sl, 8), s.confidence) for s in a.setups_at(i)]
    patterns = sorted((p.name, p.status, p.end, round(p.trigger, 8)) for p in a.patterns_at(i, include_recent=True))
    zones = sorted((round(z.low, 8), round(z.high, 8), z.touches) for z in a.zones_at(i))
    return a.regime[i], setups, patterns, zones


def truncated_at(md, cfg, i):
    df = md.df.iloc[: i + 1].copy()
    df["closed"] = True
    return Analyzer(dataclasses.replace(md, df=df), cfg)


def test_decisions_only_use_past_candles(market):
    cfg, md, full = market
    for i in CUTS:
        past_only = truncated_at(md, cfg, i)
        assert snapshot(full, i) == snapshot(past_only, i), f"bar {i}: result changes when future candles are removed"
        assert np.isclose(full.score[i], past_only.score[i], equal_nan=True)
        assert np.isclose(full.flow_imb[i], past_only.flow_imb[i], equal_nan=True)
        assert np.isclose(full.price_move_atr[i], past_only.price_move_atr[i], equal_nan=True)
