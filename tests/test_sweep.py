import numpy as np
import pandas as pd
import pytest

from signaldesk.research_sweep import SETUPS, TF_MS, build, evaluate


def synthetic(n: int = 6000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n))
    volume = rng.uniform(10, 100, n)
    return pd.DataFrame({
        "time": np.arange(n, dtype="int64") * 300_000, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "taker_buy": volume * rng.uniform(0.3, 0.7, n),
    })


def key(s):
    return (s.idx, s.side, round(s.sl, 10), round(s.level, 10), s.trend_ok, s.cvd_ok)


def cut_at_close(df, tr, idx, trig_tf):
    end = tr["time"].iat[idx] + TF_MS[trig_tf]
    return df[df["time"] < end].reset_index(drop=True)


@pytest.mark.parametrize("setup", list(SETUPS.values()))
def test_each_signal_is_reproduced_with_data_ending_at_its_candle(setup):
    df = synthetic()
    tr, full = build(df, setup)
    assert len(full) > 10
    by_idx = {}
    for s in full:
        by_idx.setdefault(s.idx, []).append(key(s))
    step = max(1, len(full) // 30)
    checked = sorted({s.idx for s in full[::step]} | {s.idx - 1 for s in full[::step]})
    for idx in checked:
        tr_cut, part = build(cut_at_close(df, tr, idx, setup[0]), setup)
        assert len(tr_cut) == idx + 1
        assert sorted(key(s) for s in part if s.idx == idx) == sorted(by_idx.get(idx, []))


def test_stop_is_beyond_the_swept_level():
    tr, signals = build(synthetic(), SETUPS["5m trigger · 15m levels · 1h trend"])
    for s in signals:
        if s.side == "LONG":
            assert s.sl < s.level and tr["close"].iat[s.idx] > s.level
        else:
            assert s.sl > s.level and tr["close"].iat[s.idx] < s.level


def test_evaluate_enters_next_open_with_fees():
    tr, signals = build(synthetic(), SETUPS["5m trigger · 15m levels · 1h trend"])
    trades = evaluate(tr, signals, 0.05)
    assert trades
    for t in trades:
        assert t["fee_r"] > 0
        assert set(t["results"]) == {"TPH", "TP1", "TP2", "TP3", "SCALE", "TRAIL"}
