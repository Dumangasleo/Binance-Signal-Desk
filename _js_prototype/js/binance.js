const Binance = (() => {
  const REST = {
    futures: ['https://fapi.binance.com/fapi/v1'],
    spot: ['https://api.binance.com/api/v3', 'https://data-api.binance.vision/api/v3'],
  };
  const WS = {
    futures: 'wss://fstream.binance.com/ws',
    spot: 'wss://stream.binance.com:9443/ws',
  };
  const MAX_LIMIT = { futures: 1500, spot: 1000 };

  async function getJson(market, path) {
    let lastErr = null;
    for (const base of REST[market]) {
      let res;
      try {
        res = await fetch(base + path);
      } catch (e) {
        lastErr = e;
        continue;
      }
      const body = await res.json().catch(() => null);
      if (res.ok) return body;
      const err = new Error((body && body.msg) || `HTTP ${res.status}`);
      err.status = res.status;
      if (res.status === 400) throw err;
      lastErr = err;
    }
    throw lastErr;
  }

  function parseRest(k) {
    return {
      openTime: k[0],
      open: +k[1],
      high: +k[2],
      low: +k[3],
      close: +k[4],
      volume: +k[5],
      closeTime: k[6],
      raw: k[4],
      closed: false,
    };
  }

  async function fetchKlines(market, symbol, interval, total) {
    let bars = [];
    let endTime = null;
    while (bars.length < total) {
      const limit = Math.min(MAX_LIMIT[market], total - bars.length);
      const q =
        `/klines?symbol=${encodeURIComponent(symbol)}&interval=${interval}&limit=${limit}` +
        (endTime ? `&endTime=${endTime}` : '');
      const rows = await getJson(market, q);
      if (!Array.isArray(rows) || rows.length === 0) break;
      bars = rows.map(parseRest).concat(bars);
      endTime = rows[0][0] - 1;
      if (rows.length < limit) break;
    }
    const now = Date.now();
    bars.forEach(b => {
      b.closed = b.closeTime < now;
    });
    return bars;
  }

  async function topSymbols(market, count = 150) {
    const rows = await getJson(market, '/ticker/24hr');
    return rows
      .filter(r => /^[A-Z0-9]+USDT$/.test(r.symbol) && +r.quoteVolume > 0)
      .sort((a, b) => b.quoteVolume - a.quoteVolume)
      .slice(0, count)
      .map(r => ({ symbol: r.symbol, change: +r.priceChangePercent }));
  }

  function subscribe(market, symbol, interval, onKline, onStatus) {
    const url = `${WS[market]}/${symbol.toLowerCase()}@kline_${interval}`;
    let ws = null;
    let stopped = false;
    let retry = 0;
    let timer = null;

    const connect = () => {
      onStatus('connecting');
      ws = new WebSocket(url);
      ws.onopen = () => {
        retry = 0;
        onStatus('live');
      };
      ws.onmessage = ev => {
        const k = JSON.parse(ev.data).k;
        if (!k) return;
        onKline({
          openTime: k.t,
          open: +k.o,
          high: +k.h,
          low: +k.l,
          close: +k.c,
          volume: +k.v,
          closeTime: k.T,
          raw: k.c,
          closed: k.x,
        });
      };
      ws.onclose = () => {
        if (stopped) return;
        onStatus('reconnecting');
        timer = setTimeout(connect, Math.min(30000, 1000 * 2 ** retry++));
      };
      ws.onerror = () => {
        try {
          ws.close();
        } catch (_) {}
      };
    };

    connect();
    return {
      close() {
        stopped = true;
        clearTimeout(timer);
        if (ws) ws.close();
      },
    };
  }

  return { fetchKlines, topSymbols, subscribe };
})();
