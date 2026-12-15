import math
import os
from dataclasses import dataclass

import ccxt
import pandas as pd

MAX_LIMIT = {"futures": 1500, "spot": 1000}


@dataclass
class MarketData:
    symbol: str
    market: str
    timeframe: str
    htf: str | None
    df: pd.DataFrame
    htf_df: pd.DataFrame | None
    tick: float

    @property
    def decimals(self) -> int:
        return max(0, min(8, -math.floor(math.log10(self.tick)))) if self.tick > 0 else 4

    def fmt(self, price: float) -> str:
        if price is None or not math.isfinite(price):
            return "-"
        return f"{price:,.{self.decimals}f}"


def make_exchange(market: str):
    cls = ccxt.binanceusdm if market == "futures" else ccxt.binance
    config = {"enableRateLimit": True}

    proxy = os.environ.get("PROXY_URL")
    if proxy:
        config["proxies"] = {
            "http": proxy,
            "https": proxy,
        }

    return cls(config)


def normalize_symbol(raw: str, market: str) -> str:
    s = raw.upper().replace("/", "").replace(":USDT", "").replace("-", "").strip()
    if not s.endswith("USDT"):
        s += "USDT"
    base = s[:-4]
    return f"{base}/USDT:USDT" if market == "futures" else f"{base}/USDT"


def server_time(ex) -> int:
    try:
        return int(ex.fetch_time())
    except Exception:
        return ex.milliseconds()


KLINE_COLUMNS = [
    "time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy", "taker_buy_quote", "ignore",
]
FLOAT_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy", "taker_buy_quote"]


def _klines(ex, market: str, market_id: str, interval: str, start: int, limit: int) -> list:
    params = {"symbol": market_id, "interval": interval, "startTime": start, "limit": limit}
    return ex.fapiPublicGetKlines(params) if market == "futures" else ex.publicGetKlines(params)


def fetch_ohlcv(ex, symbol: str, timeframe: str, bars: int, market: str) -> pd.DataFrame:
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    now = server_time(ex)
    since = now - bars * tf_ms
    limit = MAX_LIMIT[market]
    market_id = ex.market(symbol)["id"]
    rows = []
    while True:
        batch = _klines(ex, market, market_id, timeframe, since, limit)
        if not batch:
            break
        rows.extend(batch)
        last = int(batch[-1][0])
        if last + tf_ms > now or last + tf_ms <= since:
            break
        since = last + tf_ms

    df = pd.DataFrame(rows, columns=KLINE_COLUMNS).drop(columns=["ignore"])
    df[FLOAT_COLUMNS] = df[FLOAT_COLUMNS].astype(float)
    df[["time", "close_time", "trades"]] = df[["time", "close_time", "trades"]].astype("int64")
    df = df.drop_duplicates("time").sort_values("time").tail(bars).reset_index(drop=True)
    df["taker_sell"] = df["volume"] - df["taker_buy"]
    df["closed"] = df["close_time"] < now
    df["dt"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def load(raw_symbol: str, timeframe: str, market: str, bars: int, htf: str | None, htf_bars: int, ex=None) -> MarketData:
    ex = ex or make_exchange(market)
    ex.load_markets()
    symbol = normalize_symbol(raw_symbol, market)
    if symbol not in ex.markets:
        raise ValueError(f"{raw_symbol.upper()} is not listed on Binance {market}.")
    tick = float(ex.market(symbol)["precision"]["price"] or 0)
    df = fetch_ohlcv(ex, symbol, timeframe, bars, market)
    htf_df = None
    if htf:
        span = math.ceil(bars * ex.parse_timeframe(timeframe) / ex.parse_timeframe(htf))
        htf_df = fetch_ohlcv(ex, symbol, htf, max(htf_bars, span + 250), market)
    return MarketData(symbol, market, timeframe, htf, df, htf_df, tick)
