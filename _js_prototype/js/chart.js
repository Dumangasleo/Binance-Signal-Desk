const ChartView = (() => {
  const LC = window.LightweightCharts;
  const tzShift = -new Date().getTimezoneOffset() * 60;
  const toTime = ms => Math.floor(ms / 1000) + tzShift;

  let main, osc, candles, emaTrend, emaLong, stUp, stDown, score;
  let planLines = [];
  let thresholdLines = [];
  let timeIndex = new Map();
  let syncing = false;

  const base = {
    layout: { background: { type: 'solid', color: '#0b0e11' }, textColor: '#848e9c', fontSize: 11 },
    grid: { vertLines: { color: '#15191e' }, horzLines: { color: '#15191e' } },
    rightPriceScale: { borderColor: '#2b3139', minimumWidth: 88 },
    timeScale: { borderColor: '#2b3139', timeVisible: true, secondsVisible: false, rightOffset: 8 },
    crosshair: { mode: LC.CrosshairMode.Normal },
    autoSize: true,
  };
  const quiet = { priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false };

  function init(mainEl, oscEl, onHover) {
    main = LC.createChart(mainEl, { ...base, timeScale: { ...base.timeScale, visible: false } });
    osc = LC.createChart(oscEl, {
      ...base,
      rightPriceScale: { ...base.rightPriceScale, scaleMargins: { top: 0.12, bottom: 0.08 } },
    });

    candles = main.addCandlestickSeries({
      upColor: '#0ecb81', downColor: '#f6465d', borderVisible: false,
      wickUpColor: '#0ecb81', wickDownColor: '#f6465d',
    });
    emaTrend = main.addLineSeries({ ...quiet, color: '#f0b90b', lineWidth: 1 });
    emaLong = main.addLineSeries({ ...quiet, color: '#b084f5', lineWidth: 2 });
    stUp = main.addLineSeries({ ...quiet, color: 'rgba(14,203,129,0.85)', lineWidth: 2, lineStyle: LC.LineStyle.Dotted });
    stDown = main.addLineSeries({ ...quiet, color: 'rgba(246,70,93,0.85)', lineWidth: 2, lineStyle: LC.LineStyle.Dotted });
    score = osc.addHistogramSeries({
      priceLineVisible: false,
      priceFormat: { type: 'price', precision: 0, minMove: 1 },
      autoscaleInfoProvider: () => ({ priceRange: { minValue: -100, maxValue: 100 } }),
    });

    link(main, osc);
    link(osc, main);
    main.subscribeCrosshairMove(p => onHover(p && p.time != null ? timeIndex.get(p.time) : null));
  }

  function link(a, b) {
    a.timeScale().subscribeVisibleLogicalRangeChange(range => {
      if (syncing || !range) return;
      syncing = true;
      b.timeScale().setVisibleLogicalRange(range);
      syncing = false;
    });
  }

  function setPrecision(p) {
    const priceFormat = { type: 'price', precision: p, minMove: Number((10 ** -p).toFixed(p)) };
    [candles, emaTrend, emaLong, stUp, stDown].forEach(s => s.applyOptions({ priceFormat }));
  }

  const candleData = b => ({ time: toTime(b.openTime), open: b.open, high: b.high, low: b.low, close: b.close });
  const point = (time, v) => (v == null ? { time } : { time, value: v });

  function scoreColor(v, thr, live) {
    const a = live ? 0.45 : 1;
    if (v >= thr) return `rgba(14,203,129,${a})`;
    if (v > 0) return `rgba(14,203,129,${0.35 * a})`;
    if (v <= -thr) return `rgba(246,70,93,${a})`;
    return `rgba(246,70,93,${0.35 * a})`;
  }

  function scorePoint(b, s, thr) {
    const time = toTime(b.openTime);
    return s ? { time, value: Math.round(s.score), color: scoreColor(s.score, thr, !b.closed) } : { time };
  }

  function stPoints(t, I, i) {
    const d = I.st.dir[i];
    return [d === 1 ? { time: t, value: I.st.line[i] } : { time: t }, d === -1 ? { time: t, value: I.st.line[i] } : { time: t }];
  }

  function render(state, cfg) {
    const { bars, I, scores, signals } = state;
    const thr = cfg.strategy.signalThreshold;
    timeIndex = new Map(bars.map((b, i) => [toTime(b.openTime), i]));

    candles.setData(bars.map(candleData));
    emaTrend.setData(bars.map((b, i) => point(toTime(b.openTime), I.emaTrend[i])));
    emaLong.setData(bars.map((b, i) => point(toTime(b.openTime), I.emaLong[i])));
    const st = bars.map((b, i) => stPoints(toTime(b.openTime), I, i));
    stUp.setData(st.map(x => x[0]));
    stDown.setData(st.map(x => x[1]));
    score.setData(bars.map((b, i) => scorePoint(b, scores[i], thr)));

    candles.setMarkers(
      signals.map(s => ({
        time: toTime(s.time),
        position: s.side === 'LONG' ? 'belowBar' : 'aboveBar',
        color: s.side === 'LONG' ? '#0ecb81' : '#f6465d',
        shape: s.side === 'LONG' ? 'arrowUp' : 'arrowDown',
        text: `${s.side === 'LONG' ? 'BUY' : 'SELL'} ${Math.round(Math.abs(s.score))}`,
      })),
    );

    thresholdLines.forEach(l => score.removePriceLine(l));
    thresholdLines = [thr, -thr].map(v =>
      score.createPriceLine({
        price: v, color: v > 0 ? '#0ecb81' : '#f6465d', lineWidth: 1,
        lineStyle: LC.LineStyle.Dashed, axisLabelVisible: false,
      }),
    );
  }

  function updateLast(state, cfg) {
    const { bars, I, scores } = state;
    const i = bars.length - 1;
    const b = bars[i];
    const t = toTime(b.openTime);
    candles.update(candleData(b));
    emaTrend.update(point(t, I.emaTrend[i]));
    emaLong.update(point(t, I.emaLong[i]));
    const [up, down] = stPoints(t, I, i);
    stUp.update(up);
    stDown.update(down);
    score.update(scorePoint(b, scores[i], cfg.strategy.signalThreshold));
  }

  function setPlanLines(lv) {
    planLines.forEach(l => candles.removePriceLine(l));
    planLines = [];
    if (!lv) return;
    const add = (price, color, title, style = LC.LineStyle.Dashed) => {
      if (!isFinite(price) || price <= 0) return;
      planLines.push(candles.createPriceLine({ price, color, lineWidth: 1, lineStyle: style, axisLabelVisible: true, title }));
    };
    add(lv.entry, '#3b82f6', 'Entry');
    add(lv.sl, '#f6465d', 'SL');
    lv.tps.forEach((tp, k) => add(tp, '#0ecb81', `TP${k + 1}`));
    if (lv.liq) add(lv.liq, '#ff8c00', `Liq ${lv.lev}x`, LC.LineStyle.Dotted);
  }

  function showRecent(total, count) {
    main.timeScale().setVisibleLogicalRange({ from: Math.max(0, total - count), to: total + 6 });
  }

  return { init, setPrecision, render, updateLast, setPlanLines, showRecent };
})();
