from dataclasses import dataclass, field

HTF_MAP = {
    "1m": "15m", "3m": "1h", "5m": "1h", "15m": "4h", "30m": "4h",
    "1h": "4h", "2h": "1d", "4h": "1d", "6h": "1d", "12h": "1w", "1d": "1w",
}


@dataclass
class IndicatorParams:
    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50
    ema_long: int = 200
    rsi: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr: int = 14
    st_period: int = 10
    st_mult: float = 3.0
    adx: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    vol_sma: int = 20


@dataclass
class RegimeParams:
    adx_trend: float = 22.0
    adx_range: float = 18.0
    atr_baseline: int = 100
    volatile_ratio: float = 2.0
    slope_lookback: int = 10


@dataclass
class ScoreWeights:
    htf: float = 20
    trend: float = 15
    supertrend: float = 20
    ema_momentum: float = 15
    macd: float = 15
    rsi: float = 10
    volume: float = 5
    chop_adx: float = 20.0
    chop_dampen: float = 0.6
    volume_spike: float = 1.2


@dataclass
class PatternParams:
    pivot_bars: int = 5
    zone_lookback: int = 300
    zone_tol_atr: float = 0.5
    zone_min_touches: int = 2
    pattern_lookback: int = 120
    equal_tol_atr: float = 0.6
    flat_slope_atr: float = 0.15
    fresh_bars: int = 3
    flag_pole_atr: float = 3.0
    breakout_volume: float = 1.5


@dataclass
class SetupParams:
    sl_min_atr: float = 0.8
    sl_max_atr: float = 3.0
    tp_r: tuple = (1.0, 2.0, 3.0)
    pullback_band_atr: float = 0.3
    valid_bars: int = 3
    min_confidence: int = 45
    max_stop_pct: dict = field(default_factory=lambda: {
        "1m": 4.0, "3m": 5.0, "5m": 6.0, "15m": 10.0, "30m": 11.0, "1h": 12.0,
        "2h": 15.0, "4h": 20.0, "6h": 22.0, "12h": 25.0, "1d": 30.0, "1w": 30.0,
    })


@dataclass
class FlowParams:
    window: int = 20
    div_move_atr: float = 1.5
    div_imb: float = 0.05
    breakout_buy_ratio: float = 0.55
    sl_atr: float = 1.5


@dataclass
class BacktestParams:
    max_bars: int = 96
    trail_max_bars: int = 400
    trail_atr: float = 3.0
    cooldown_bars: int = 3
    plan: str = "TP2"
    buckets: tuple = (45, 60, 75)
    min_trades: int = 10


@dataclass
class RiskParams:
    balance: float = 100.0
    risk_pct: float = 1.0
    margin: float = 10.0
    leverage: int = 20
    mmr_pct: float = 0.5
    taker_fee_pct: float = 0.05
    liq_buffer: float = 1.5
    max_leverage: int = 10
    leverage_table: tuple = (2, 3, 5, 10, 20, 50, 100)
    nice_leverages: tuple = (1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 125)
    strength: tuple = ((85, 1.0), (70, 0.75), (0, 0.5))
    no_setup_factor: float = 0.25


@dataclass
class Config:
    market: str = "futures"
    timeframe: str = "15m"
    bars: int = 3000
    htf_bars: int = 500
    ind: IndicatorParams = field(default_factory=IndicatorParams)
    regime: RegimeParams = field(default_factory=RegimeParams)
    score: ScoreWeights = field(default_factory=ScoreWeights)
    pattern: PatternParams = field(default_factory=PatternParams)
    setup: SetupParams = field(default_factory=SetupParams)
    backtest: BacktestParams = field(default_factory=BacktestParams)
    flow: FlowParams = field(default_factory=FlowParams)
    risk: RiskParams = field(default_factory=RiskParams)

    @property
    def htf(self) -> str | None:
        return HTF_MAP.get(self.timeframe)
