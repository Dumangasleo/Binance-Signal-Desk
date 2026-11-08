from signaldesk.config import SetupParams
from signaldesk.setups import Setup, tradeable


def make(side: str, entry: float, stop_pct: float) -> Setup:
    risk = entry * stop_pct / 100
    d = 1 if side == "LONG" else -1
    return Setup("Breakout", side, 0, entry, entry - d * risk, [entry + d * k * risk for k in (1, 2, 3)], risk, 70)


def test_normal_stop_is_tradeable():
    assert tradeable(make("LONG", 100.0, 3.0), 20.0)
    assert tradeable(make("SHORT", 100.0, 3.0), 20.0)


def test_extreme_stop_is_rejected():
    assert not tradeable(make("SHORT", 0.03285, 60.1), 20.0)
    assert not tradeable(make("LONG", 1.0, 19.8), 10.0)


def test_negative_targets_are_rejected_even_under_cap():
    assert not tradeable(make("SHORT", 1.0, 40.0), 50.0)


def test_caps_never_allow_negative_short_targets():
    for cap in SetupParams().max_stop_pct.values():
        assert 3 * cap < 100
