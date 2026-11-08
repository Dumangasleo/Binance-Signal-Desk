import pandas as pd
import pytest

from signaldesk import journal

TF = 3_600_000


def candles(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["time"] = [i * TF for i in range(len(df))]
    df["closed"] = True
    return df


def trade(side="LONG", entry=100.0, sl=98.0, plan="TP1", lev=5, margin=10.0, start=0):
    tph, tp1, tp2, tp3 = journal.targets_from(side, entry, sl)
    return {
        "side": side, "entry": entry, "sl": sl, "tp_half": tph, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "plan": plan, "leverage": lev, "margin": margin, "fee_pct": 0.05, "mmr_pct": 0.5,
        "start_time": start * TF, "status": "pending", "filled_time": None,
    }


def test_long_hits_tp1():
    c = candles([[100, 101, 99.5, 100.5], [100.5, 102.5, 100, 102]])
    t = journal.evaluate(trade(), c)
    assert t["status"] == "win" and t["outcome"] == "TP"
    qty = 10 * 5 / 100
    assert t["pnl"] == pytest.approx(2 * qty - 0.0005 * (100 + 102) * qty)


def test_long_hits_stop():
    c = candles([[100, 100.5, 99.5, 100], [100, 100.2, 97.5, 98]])
    t = journal.evaluate(trade(), c)
    assert t["status"] == "loss" and t["outcome"] == "SL"
    assert t["r"] == pytest.approx(-1, abs=0.06)


def test_liquidation_before_stop_loses_margin():
    c = candles([[100, 100.5, 99.5, 100], [100, 100.2, 97.5, 98]])
    t = journal.evaluate(trade(lev=100), c)
    assert t["outcome"] == "LIQ" and t["pnl"] == pytest.approx(-10.0)


def test_short_hits_tp2():
    c = candles([[100, 100.5, 99.5, 100], [99, 99.5, 95.5, 96]])
    t = journal.evaluate(trade(side="SHORT", sl=102.0, plan="TP2"), c)
    assert t["status"] == "win" and t["exit_price"] == pytest.approx(96.0)


def test_unfilled_limit_is_missed():
    rows = [[110, 111, 109, 110]] * journal.PENDING_BARS
    t = journal.evaluate(trade(), candles(rows))
    assert t["status"] == "missed"


def test_still_open():
    c = candles([[100, 100.5, 99.5, 100], [100, 101, 99, 100.5]])
    assert journal.evaluate(trade(), c)["status"] == "open"


def test_results_can_be_written_back(tmp_path):
    path = tmp_path / "trades.csv"
    journal.add_trade(source="manual", coin="SOL", market="futures", timeframe="1h", side="LONG", setup="Manual",
                      confidence=None, entry=100.0, sl=98.0, plan="TP1", leverage=5, margin=10.0, fee_pct=0.05,
                      mmr_pct=0.5, start_time=0, path=path)
    df = journal.load_journal(path)
    t = journal.evaluate(df.iloc[0].to_dict(), candles([[100, 101, 99.5, 100.5], [100.5, 102.5, 100, 102]]))
    for k, v in t.items():
        df.at[0, k] = v
    journal.save_journal(df, path)
    back = journal.load_journal(path).iloc[0]
    assert back["status"] == "win" and back["outcome"] == "TP" and back["pnl"] > 0
    assert isinstance(back["created"], float) and back["created"] > 0


def test_add_dedup_and_stats(tmp_path):
    path = tmp_path / "trades.csv"
    kw = dict(source="signal", coin="SOL", market="futures", timeframe="1h", side="LONG", setup="Breakout",
              confidence=70, entry=100.0, sl=98.0, plan="TP1", leverage=5, margin=10.0, fee_pct=0.05,
              mmr_pct=0.5, start_time=TF, signal_time=0, path=path)
    assert journal.add_trade(**kw)[0]
    assert not journal.add_trade(**kw)[0]
    df = journal.load_journal(path)
    df.loc[0, ["status", "r", "pnl", "exit_time"]] = ["win", 0.95, 0.95, TF * 2]
    s = journal.stats(df)
    assert s["n"] == 1 and s["wins"] == 1 and s["needed"] > 50
