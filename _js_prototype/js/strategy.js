const Strategy = (() => {
  const sign = x => (x > 0 ? 1 : x < 0 ? -1 : 0);

  function computeIndicators(bars, cfg) {
    const p = cfg.indicators;
    const h = bars.map(b => b.high);
    const l = bars.map(b => b.low);
    const c = bars.map(b => b.close);
    const v = bars.map(b => b.volume);
    return {
      emaFast: TA.ema(c, p.emaFast),
      emaSlow: TA.ema(c, p.emaSlow),
      emaTrend: TA.ema(c, p.emaTrend),
      emaLong: TA.ema(c, p.emaLong),
      rsi: TA.rsi(c, p.rsi),
      macd: TA.macd(c, p.macdFast, p.macdSlow, p.macdSignal),
      atr: TA.atr(h, l, c, p.atr),
      st: TA.supertrend(h, l, c, p.supertrendPeriod, p.supertrendMult),
      adx: TA.adx(h, l, c, p.adx).adx,
      volSma: TA.sma(v, p.volumeSma),
    };
  }

  function htfTrend(bars, htfBars, cfg) {
    const out = new Array(bars.length).fill(null);
    const closed = (htfBars || []).filter(b => b.closed);
    if (!closed.length) return out;
    const p = cfg.indicators;
    const h = closed.map(b => b.high);
    const l = closed.map(b => b.low);
    const c = closed.map(b => b.close);
    const ema = TA.ema(c, p.htfEma);
    const st = TA.supertrend(h, l, c, p.supertrendPeriod, p.supertrendMult);
    const val = closed.map((b, i) =>
      ema[i] == null || st.dir[i] == null ? null : (st.dir[i] + sign(b.close - ema[i])) / 2,
    );
    let j = -1;
    for (let i = 0; i < bars.length; i++) {
      while (j + 1 < closed.length && closed[j + 1].closeTime <= bars[i].closeTime) j++;
      out[i] = j >= 0 ? val[j] : null;
    }
    return out;
  }

  function scoreBar(i, ctx) {
    const { bars, I, htf, cfg, htfInterval } = ctx;
    if (i < 1) return null;
    const required = [
      I.emaFast[i], I.emaSlow[i], I.emaTrend[i], I.emaLong[i], I.rsi[i],
      I.macd.hist[i], I.macd.hist[i - 1], I.atr[i], I.st.dir[i], I.adx[i], I.volSma[i],
    ];
    if (required.some(x => x == null)) return null;

    const W = cfg.weights;
    const s = cfg.strategy;
    const b = bars[i];
    const c = b.close;
    const parts = [];
    const add = (key, label, value, detail) => parts.push({ key, label, value, weight: W[key], detail });

    if (htf && htf[i] != null) {
      const hv = htf[i];
      add('htf', `${htfInterval} trend`, hv,
        hv > 0 ? 'Higher timeframe bullish' : hv < 0 ? 'Higher timeframe bearish' : 'Higher timeframe mixed');
    }

    const above200 = c > I.emaLong[i];
    const golden = I.emaTrend[i] > I.emaLong[i];
    add('trend', 'EMA 50/200', (sign(I.emaTrend[i] - I.emaLong[i]) + sign(c - I.emaLong[i])) / 2,
      `EMA50 ${golden ? '>' : '<'} EMA200, price ${above200 ? 'above' : 'below'} EMA200`);

    add('supertrend', 'Supertrend', I.st.dir[i], I.st.dir[i] > 0 ? 'Uptrend' : 'Downtrend');

    const mom = sign(I.emaFast[i] - I.emaSlow[i]);
    add('emaMomentum', 'EMA 9/21', mom, `EMA9 ${mom > 0 ? 'above' : 'below'} EMA21`);

    const hist = I.macd.hist[i];
    const prevHist = I.macd.hist[i - 1];
    const rising = hist >= prevHist;
    const macdV = hist > 0 ? (rising ? 1 : 0.5) : hist < 0 ? (rising ? -0.5 : -1) : 0;
    add('macd', 'MACD', macdV, `Histogram ${hist >= 0 ? 'positive' : 'negative'}, ${rising ? 'rising' : 'falling'}`);

    const r = I.rsi[i];
    const rsiV = r >= 75 ? 0.25 : r >= 55 ? 1 : r >= 50 ? 0.5 : r > 45 ? -0.5 : r > 25 ? -1 : -0.25;
    const rsiNote = r >= 75 ? ' — overbought, late for longs' : r <= 25 ? ' — oversold, late for shorts' : '';
    add('rsi', 'RSI', rsiV, `RSI ${r.toFixed(1)}${rsiNote}`);

    const candleDir = sign(b.close - b.open);
    const volRatio = b.volume / I.volSma[i];
    const spike = volRatio > s.volumeSpike;
    add('volume', 'Volume', spike ? candleDir : 0,
      spike ? `${volRatio.toFixed(1)}× avg volume on ${candleDir > 0 ? 'green' : 'red'} candle` : 'No volume confirmation');

    let total = 0;
    let wsum = 0;
    for (const p of parts) {
      total += p.value * p.weight;
      wsum += p.weight;
    }
    for (const p of parts) p.contrib = wsum ? (p.value * p.weight * 100) / wsum : 0;
    const raw = wsum ? (total / wsum) * 100 : 0;
    const choppy = I.adx[i] < s.adxMin;
    const score = choppy ? raw * s.chopDampen : raw;
    return { score, raw, parts, adx: I.adx[i], choppy };
  }

  function buildLevels(side, entry, i, bars, I, cfg) {
    const s = cfg.strategy;
    const atr = I.atr[i];
    let risk = atr * s.slAtrMult;
    if (s.slMode === 'swing') {
      const from = Math.max(0, i - s.swingLookback + 1);
      const window = bars.slice(from, i + 1);
      const swing =
        side === 'LONG'
          ? Math.min(...window.map(b => b.low)) - 0.25 * atr
          : Math.max(...window.map(b => b.high)) + 0.25 * atr;
      risk = Math.max(Math.abs(entry - swing), 0.5 * atr);
    }
    const dir = side === 'LONG' ? 1 : -1;
    return {
      side,
      entry,
      risk,
      sl: entry - dir * risk,
      tps: s.tpR.map(r => entry + dir * r * risk),
    };
  }

  function generateSignals(bars, scores, I, cfg, lastClosed) {
    const s = cfg.strategy;
    const out = [];
    let armedLong = true;
    let armedShort = true;
    for (let i = 1; i <= lastClosed; i++) {
      const cur = scores[i];
      const prev = scores[i - 1];
      if (!cur || !prev) continue;
      if (cur.score <= s.rearmLevel) armedLong = true;
      if (cur.score >= -s.rearmLevel) armedShort = true;
      if (armedLong && prev.score < s.signalThreshold && cur.score >= s.signalThreshold) {
        out.push({ index: i, time: bars[i].openTime, score: cur.score, ...buildLevels('LONG', bars[i].close, i, bars, I, cfg) });
        armedLong = false;
      } else if (armedShort && prev.score > -s.signalThreshold && cur.score <= -s.signalThreshold) {
        out.push({ index: i, time: bars[i].openTime, score: cur.score, ...buildLevels('SHORT', bars[i].close, i, bars, I, cfg) });
        armedShort = false;
      }
    }
    return out;
  }

  function signalStatus(sig, bars, lastIndex, maxBars) {
    const long = sig.side === 'LONG';
    let maxTp = 0;
    for (let i = sig.index + 1; i <= lastIndex; i++) {
      const b = bars[i];
      if (long ? b.low <= sig.sl : b.high >= sig.sl) {
        return { open: false, text: maxTp ? `SL hit after TP${maxTp}` : 'SL hit', maxTp };
      }
      sig.tps.forEach((tp, k) => {
        if (long ? b.high >= tp : b.low <= tp) maxTp = Math.max(maxTp, k + 1);
      });
      if (maxTp === sig.tps.length) return { open: false, text: `TP${maxTp} hit — done`, maxTp };
    }
    if (lastIndex - sig.index > maxBars) return { open: false, text: 'Expired', maxTp };
    return { open: true, text: maxTp ? `TP${maxTp} hit — still running` : 'Running', maxTp };
  }

  function currentPlan(bars, I, scores, signals, cfg) {
    const lastIndex = bars.length - 1;
    const last = signals[signals.length - 1];
    let lastSignal = null;
    if (last) {
      const status = signalStatus(last, bars, lastIndex, cfg.backtest.maxBarsInTrade);
      lastSignal = { ...last, status, barsAgo: lastIndex - last.index };
      if (status.open) return { ...lastSignal, kind: 'signal' };
    }
    const sc = scores[lastIndex];
    if (!sc || I.atr[lastIndex] == null) return null;
    const side = sc.score >= 0 ? 'LONG' : 'SHORT';
    return {
      ...buildLevels(side, bars[lastIndex].close, lastIndex, bars, I, cfg),
      score: sc.score,
      kind: 'hypothetical',
      index: lastIndex,
      lastSignal,
    };
  }

  return { computeIndicators, htfTrend, scoreBar, generateSignals, currentPlan };
})();
