const Backtest = (() => {
  function run(bars, signals, cfg, lastClosed) {
    const bt = cfg.backtest;
    const fee = cfg.risk.takerFeePct / 100;
    const sigAt = new Map(signals.map(s => [s.index, s]));
    const trades = [];
    let pos = null;
    let pending = null;

    const close = (i, price, reason) => {
      const dir = pos.side === 'LONG' ? 1 : -1;
      const grossR = (dir * (price - pos.entry)) / pos.risk;
      const feeR = (fee * (pos.entry + price)) / pos.risk;
      trades.push({
        side: pos.side,
        entryTime: bars[pos.entryIndex].openTime,
        exitTime: bars[i].openTime,
        entry: pos.entry,
        exit: price,
        r: grossR - feeR,
        reason,
        score: pos.score,
      });
      pos = null;
    };

    for (let i = 0; i <= lastClosed; i++) {
      const b = bars[i];

      if (pending) {
        if (pos) close(i, b.open, 'FLIP');
        const dir = pending.side === 'LONG' ? 1 : -1;
        pos = {
          side: pending.side,
          entry: b.open,
          entryIndex: i,
          risk: pending.risk,
          sl: b.open - dir * pending.risk,
          tp: b.open + dir * bt.targetR * pending.risk,
          score: pending.score,
        };
        pending = null;
      }

      if (pos) {
        const long = pos.side === 'LONG';
        if (long ? b.open <= pos.sl : b.open >= pos.sl) close(i, b.open, 'SL');
        else if (long ? b.low <= pos.sl : b.high >= pos.sl) close(i, pos.sl, 'SL');
        else if (long ? b.high >= pos.tp : b.low <= pos.tp) close(i, pos.tp, 'TP');
        else if (i - pos.entryIndex >= bt.maxBarsInTrade) close(i, b.close, 'TIME');
      }

      const sg = sigAt.get(i);
      if (sg && (!pos || (pos.side !== sg.side && bt.exitOnOppositeSignal))) pending = sg;
    }

    return {
      trades,
      openTrade: pos,
      stats: {
        all: stats(trades, cfg.risk.riskPct),
        long: stats(trades.filter(t => t.side === 'LONG'), cfg.risk.riskPct),
        short: stats(trades.filter(t => t.side === 'SHORT'), cfg.risk.riskPct),
      },
    };
  }

  function stats(trades, riskPct) {
    const n = trades.length;
    if (!n) return { n: 0 };
    let wins = 0;
    let grossWin = 0;
    let grossLoss = 0;
    let cum = 0;
    let peak = 0;
    let maxDD = 0;
    let equity = 1;
    let streak = 0;
    let maxStreak = 0;
    for (const t of trades) {
      if (t.r > 0) {
        wins++;
        grossWin += t.r;
        streak = 0;
      } else {
        grossLoss += -t.r;
        streak++;
        maxStreak = Math.max(maxStreak, streak);
      }
      cum += t.r;
      peak = Math.max(peak, cum);
      maxDD = Math.max(maxDD, peak - cum);
      equity *= 1 + (t.r * riskPct) / 100;
    }
    return {
      n,
      wins,
      winRate: (wins / n) * 100,
      profitFactor: grossLoss ? grossWin / grossLoss : Infinity,
      expectancy: cum / n,
      totalR: cum,
      maxDD,
      maxStreak,
      returnPct: (equity - 1) * 100,
    };
  }

  return { run };
})();
