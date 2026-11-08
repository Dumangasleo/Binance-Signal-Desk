const TA = (() => {
  function sma(values, period) {
    const n = values.length;
    const out = new Array(n).fill(null);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += values[i];
      if (i >= period) sum -= values[i - period];
      if (i >= period - 1) out[i] = sum / period;
    }
    return out;
  }

  function seeded(values, period, step) {
    const n = values.length;
    const out = new Array(n).fill(null);
    const start = values.findIndex(v => v != null);
    if (start < 0 || start + period > n) return out;
    let sum = 0;
    for (let i = start; i < start + period; i++) sum += values[i];
    let prev = sum / period;
    out[start + period - 1] = prev;
    for (let i = start + period; i < n; i++) {
      prev = step(prev, values[i]);
      out[i] = prev;
    }
    return out;
  }

  function ema(values, period) {
    const k = 2 / (period + 1);
    return seeded(values, period, (prev, v) => v * k + prev * (1 - k));
  }

  function rma(values, period) {
    return seeded(values, period, (prev, v) => (prev * (period - 1) + v) / period);
  }

  function rsi(closes, period = 14) {
    const gains = closes.map((c, i) => (i === 0 ? null : Math.max(c - closes[i - 1], 0)));
    const losses = closes.map((c, i) => (i === 0 ? null : Math.max(closes[i - 1] - c, 0)));
    const ag = rma(gains, period);
    const al = rma(losses, period);
    return closes.map((_, i) => {
      if (ag[i] == null) return null;
      if (al[i] === 0) return ag[i] === 0 ? 50 : 100;
      return 100 - 100 / (1 + ag[i] / al[i]);
    });
  }

  function trueRange(h, l, c) {
    return h.map((hi, i) =>
      i === 0 ? hi - l[i] : Math.max(hi - l[i], Math.abs(hi - c[i - 1]), Math.abs(l[i] - c[i - 1])),
    );
  }

  function atr(h, l, c, period = 14) {
    return rma(trueRange(h, l, c), period);
  }

  function macd(closes, fast = 12, slow = 26, signalPeriod = 9) {
    const ef = ema(closes, fast);
    const es = ema(closes, slow);
    const line = closes.map((_, i) => (ef[i] != null && es[i] != null ? ef[i] - es[i] : null));
    const signal = ema(line, signalPeriod);
    const hist = line.map((v, i) => (v != null && signal[i] != null ? v - signal[i] : null));
    return { line, signal, hist };
  }

  function supertrend(h, l, c, period = 10, mult = 3) {
    const n = c.length;
    const a = atr(h, l, c, period);
    const dir = new Array(n).fill(null);
    const line = new Array(n).fill(null);
    let prevUp = null;
    let prevDn = null;
    let trend = 1;
    for (let i = 0; i < n; i++) {
      if (a[i] == null) continue;
      const hl2 = (h[i] + l[i]) / 2;
      let up = hl2 - mult * a[i];
      let dn = hl2 + mult * a[i];
      if (prevUp !== null) {
        if (c[i - 1] > prevUp) up = Math.max(up, prevUp);
        if (c[i - 1] < prevDn) dn = Math.min(dn, prevDn);
        if (trend === -1 && c[i] > prevDn) trend = 1;
        else if (trend === 1 && c[i] < prevUp) trend = -1;
      }
      dir[i] = trend;
      line[i] = trend === 1 ? up : dn;
      prevUp = up;
      prevDn = dn;
    }
    return { dir, line };
  }

  function adx(h, l, c, period = 14) {
    const n = c.length;
    const plus = new Array(n).fill(null);
    const minus = new Array(n).fill(null);
    const tr = new Array(n).fill(null);
    for (let i = 1; i < n; i++) {
      const up = h[i] - h[i - 1];
      const down = l[i - 1] - l[i];
      plus[i] = up > down && up > 0 ? up : 0;
      minus[i] = down > up && down > 0 ? down : 0;
      tr[i] = Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1]));
    }
    const trS = rma(tr, period);
    const pS = rma(plus, period);
    const mS = rma(minus, period);
    const pdi = new Array(n).fill(null);
    const mdi = new Array(n).fill(null);
    const dx = new Array(n).fill(null);
    for (let i = 0; i < n; i++) {
      if (trS[i] == null) continue;
      pdi[i] = trS[i] === 0 ? 0 : (100 * pS[i]) / trS[i];
      mdi[i] = trS[i] === 0 ? 0 : (100 * mS[i]) / trS[i];
      const s = pdi[i] + mdi[i];
      dx[i] = s === 0 ? 0 : (100 * Math.abs(pdi[i] - mdi[i])) / s;
    }
    return { adx: rma(dx, period), pdi, mdi };
  }

  return { sma, ema, rma, rsi, trueRange, atr, macd, supertrend, adx };
})();
