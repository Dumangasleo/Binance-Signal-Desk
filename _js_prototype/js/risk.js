const Risk = (() => {
  const dirOf = side => (side === 'LONG' ? 1 : -1);

  function liqPrice(side, entry, lev, mmr) {
    return side === 'LONG'
      ? (entry * (1 - 1 / lev)) / (1 - mmr)
      : (entry * (1 + 1 / lev)) / (1 + mmr);
  }

  function maxSafeLeverage(side, slDist, mmr, buffer, cap) {
    const d = slDist * buffer;
    const inv = side === 'LONG' ? 1 - (1 - d) * (1 - mmr) : (1 + d) * (1 + mmr) - 1;
    const lev = inv > 0 ? 1 / inv : cap;
    return Math.max(1, Math.min(cap, Math.floor(lev)));
  }

  function snapDown(x, steps) {
    let best = 0;
    for (const s of steps) if (s <= x + 1e-9) best = s;
    return best;
  }

  function strengthFactor(absScore, isSignal, cfg) {
    if (!isSignal) return cfg.noSignalFactor;
    for (const t of cfg.strength) if (absScore >= t.minScore) return t.factor;
    return cfg.noSignalFactor;
  }

  function pnl(side, entry, exit, notional, fee) {
    const qty = notional / entry;
    const gross = dirOf(side) * (exit - entry) * qty;
    const fees = fee * (notional + exit * qty);
    return { gross, fees, net: gross - fees };
  }

  function scenario({ side, entry, sl, tps, lev, margin, mmr, fee, balance }, buffer = 1.5) {
    const notional = margin * lev;
    const liq = liqPrice(side, entry, lev, mmr);
    const slDist = Math.abs(entry - sl) / entry;
    const liqDist = (dirOf(side) * (entry - liq)) / entry;
    const liqBeforeSl = liqDist <= slDist;
    const tight = !liqBeforeSl && liqDist < slDist * buffer;
    const atSl = liqBeforeSl
      ? { gross: -margin, fees: 0, net: -margin, liquidated: true }
      : pnl(side, entry, sl, notional, fee);
    const atTps = tps.map(tp => pnl(side, entry, tp, notional, fee));
    return {
      lev,
      margin,
      notional,
      qty: notional / entry,
      liq,
      liqDist,
      slDist,
      liqBeforeSl,
      tight,
      atSl,
      atTps,
      feesRoundTrip: fee * notional * 2,
      slPctOfBalance: balance > 0 ? (-atSl.net / balance) * 100 : NaN,
    };
  }

  function suggest({ side, slDist, absScore, isSignal, balance, riskPct, margin, mmr, fee, cfg }) {
    const maxSafe = maxSafeLeverage(side, slDist, mmr, cfg.liqBuffer, cfg.maxLeverage);
    const strength = strengthFactor(absScore, isSignal, cfg);
    const riskAmt = ((balance * riskPct) / 100) * strength;
    const riskNotional = riskAmt / (slDist + 2 * fee);
    const riskCap = margin > 0 ? riskNotional / margin : 0;
    const suggested = snapDown(Math.min(maxSafe, riskCap), cfg.niceLeverages);
    return {
      maxSafe,
      strength,
      riskAmt,
      riskNotional,
      riskCap,
      suggested,
      limitedBy: riskCap < maxSafe ? 'your risk rule' : 'liquidation safety',
    };
  }

  return { liqPrice, maxSafeLeverage, scenario, suggest };
})();
