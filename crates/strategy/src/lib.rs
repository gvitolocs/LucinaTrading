//! Deterministic strategy baselines and the backtest engine that judges them.

pub mod backtest;
pub mod bnf;

pub use backtest::{
    buy_and_hold, copenhagen_day, max_drawdown, run, sharpe_ratio, synthetic_bars, BacktestError,
    BacktestOutcome, BacktestReport, BacktestSetup, Rejection, Trade, ANNUAL_TRADING_DAYS,
};
pub use bnf::{Action, BnfParams, BnfStrategy, ExitReason, Holding, Signal};
