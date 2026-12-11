//! Deterministic strategy baselines and the backtest engine that judges them.

pub mod backtest;
pub mod bnf;
pub mod indicators;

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
