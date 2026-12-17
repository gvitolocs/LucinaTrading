//! Deterministic strategy baselines and the backtest engine that judges them.

pub mod backtest;
pub mod bnf;
pub mod indicators;
pub mod meter;
pub mod quant;
pub mod registry;
pub mod scenarios;

pub use backtest::{
    buy_and_hold, copenhagen_day, max_drawdown, periods_per_year_of, run, sharpe_ratio,
    sharpe_ratio_annualised, synthetic_bars, BacktestError, BacktestOutcome, BacktestReport,
    BacktestSetup, Rejection, Trade, ANNUAL_TRADING_DAYS, CALENDAR_DAYS_PER_YEAR,
};
pub use bnf::{
    Action, BnfParams, BnfProfile, BnfStrategy, ExitReason, Holding, Signal, ATR_WINDOW,
    CRYPTO_ATR_STOP_MULTIPLE, CRYPTO_ENTRY_SIGMA, CRYPTO_EXIT_SIGMA, CRYPTO_SMA_WINDOW,
    CRYPTO_TREND_WINDOW, DEFAULT_ENTRY_DIVERGENCE, DEFAULT_EXIT_DIVERGENCE,
    DEFAULT_MAX_HOLDING_DAYS, DEFAULT_SMA_WINDOW, DEFAULT_STOP_LOSS_PCT,
};
// `registry::Signal` stays inside its module: a rule's stance on a bar is a different
// thing from the decision `bnf::Signal` journals, and one name for both would invite it.
pub use meter::{
    consensus, edge_weight, read, regime, technical, Label, MeterComponent, MeterConfig,
    MeterReading, TechnicalRating, Vote, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS,
};
pub use quant::{
    AzizVwapBreakout, BouchaudOrderFlow, CarteaOfiImpulse, CarverNoTradeBand, CarverVolTrend,
    ChanOuReversion, ChanShortHalflife, ElderTripleScreen, GrinoldIcAlpha, HasbrouckVrRegime,
    IlmanenRegime, IntradayConvexBreakout, IntradayVolExpansion, LopezCusumBarrier,
    OharaInventorySweep, TalebConvexTail, ThorpKellyMomentum, TsayGarchVol,
};
pub use registry::{
    BnfRules, DonchianBreakout, MacdTrend, Registry, Rsi2Reversion, RuleBacktest, RuleCosts,
    SmaCross, Strategy,
};
pub use scenarios::{
    simulate_scenarios, stochastic_ensemble, EnsembleMember, FeeHurdle, PriceFan,
    RandomBaselineStats, ScenarioConfig, ScenarioRegime, ScenarioReport, Stance,
    StochasticEnsemble, StrategyScenarioStats, DEFAULT_BLOCK_LEN, DEFAULT_CAPITAL,
    DEFAULT_HORIZON_BARS, DEFAULT_PATHS, MAX_BLOCK_LEN, MAX_HORIZON_BARS, MAX_PATHS,
    MIN_BLOCK_LEN, MIN_HISTORY_BARS, MIN_HORIZON_BARS, MIN_PATHS,
};
