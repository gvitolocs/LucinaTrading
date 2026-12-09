//! Domain types, hardware scheduling policy and the risk engine.
//!
//! This crate holds no I/O. Everything here is deterministic and testable in
//! isolation, which is what makes the rest of the pipeline auditable.

pub mod policy;
pub mod scheduler;
pub mod types;

pub use policy::{
    floor_to_step, instrument_quantity_step, CapitalPolicy, PolicyError, RiskDecision, RiskEngine,
    ShutdownPolicy, DEFAULT_FRACTIONAL_QUANTITY_STEP,
};
pub use scheduler::{
    copenhagen, is_eu_market_hours, is_gpu_window_open, next_gpu_window_start, GpuJob, GpuJobQueue,
};
pub use types::{
    AccountSummary, Bar, DailyLogEntry, ExecutionMode, Fill, MarketContext, MarketObservation,
    OrderRequest, OrderState, OrderStatus, OrderType, PortfolioState, Position, RejectionCode,
    RejectionReason, Side, TimeValidity, TradeCandidate,
};
