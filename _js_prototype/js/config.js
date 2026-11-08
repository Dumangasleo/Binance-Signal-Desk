const CONFIG = {
  htfMap: {
    '1m': '15m', '3m': '1h', '5m': '1h', '15m': '4h', '30m': '4h',
    '1h': '4h', '2h': '1d', '4h': '1d', '6h': '1d', '12h': '1w', '1d': '1w',
  },

  indicators: {
    emaFast: 9,
    emaSlow: 21,
    emaTrend: 50,
    emaLong: 200,
    rsi: 14,
    macdFast: 12,
    macdSlow: 26,
    macdSignal: 9,
    atr: 14,
    supertrendPeriod: 10,
    supertrendMult: 3,
    adx: 14,
    volumeSma: 20,
    htfEma: 50,
  },

  weights: {
    htf: 20,
    trend: 15,
    supertrend: 20,
    emaMomentum: 15,
    macd: 15,
    rsi: 10,
    volume: 5,
  },

  strategy: {
    useHtf: true,
    signalThreshold: 60,
    rearmLevel: 30,
    adxMin: 20,
    chopDampen: 0.6,
    volumeSpike: 1.2,
    slMode: 'atr',
    slAtrMult: 1.5,
    swingLookback: 10,
    tpR: [1, 2, 3],
  },

  backtest: {
    targetR: 2,
    maxBarsInTrade: 96,
    exitOnOppositeSignal: true,
  },

  risk: {
    balance: 100,
    riskPct: 1,
    margin: 10,
    leverage: 20,
    mmrPct: 0.5,
    takerFeePct: 0.05,
    liqBuffer: 1.5,
    maxLeverage: 125,
    leverageTable: [5, 10, 20, 25, 50, 75, 100, 125],
    niceLeverages: [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 125],
    strength: [
      { minScore: 85, factor: 1 },
      { minScore: 70, factor: 0.75 },
      { minScore: 0, factor: 0.5 },
    ],
    noSignalFactor: 0.25,
  },

  ui: {
    recentBars: 180,
    renderThrottleMs: 1000,
  },
};
