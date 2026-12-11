//! Domain types shared by every LucinaTrading crate.
//!
//! Money convention: every aggregate amount that the risk engine compares
//! against a policy limit (`Bar`, `Position::market_value`,
//! `AccountSummary`, `TradeCandidate::expected_notional`) is expressed in the
//! account base currency declared by the policy. The instrument's own listing
//! currency is carried alongside as `currency` so FX costs and cross-currency
//! exposure stay auditable.

use std::fmt;

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};

/// How the pipeline is allowed to interact with the market.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Deterministic replay against historical bars. No broker traffic.
    Backtest,
    /// Real broker, demo account.
    Paper,
    /// Real broker, real money. Hard-gated behind owner policy.
    Live,
}

impl ExecutionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ExecutionMode::Backtest => "backtest",
            ExecutionMode::Paper => "paper",
            ExecutionMode::Live => "live",
        }
    }
}

impl fmt::Display for ExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Order direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    pub fn as_str(self) -> &'static str {
        match self {
            Side::Buy => "buy",
            Side::Sell => "sell",
        }
    }

    /// Trading 212 encodes direction in the sign of `quantity`.
    pub fn sign(self) -> f64 {
        match self {
            Side::Buy => 1.0,
            Side::Sell => -1.0,
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Order execution type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderType {
    Limit,
    Market,
    /// Becomes a market order once `stop_price` is reached.
    Stop,
    /// Becomes a limit order at `limit_price` once `stop_price` is reached.
    StopLimit,
    /// Becomes a market order once `stop_price` is reached, to close a gain.
    TakeProfit,
    /// Becomes a limit order at `limit_price` once `stop_price` is reached.
    TakeProfitLimit,
}

impl OrderType {
    pub fn as_str(self) -> &'static str {
        match self {
            OrderType::Limit => "limit",
            OrderType::Market => "market",
            OrderType::Stop => "stop",
            OrderType::StopLimit => "stop_limit",
            OrderType::TakeProfit => "take_profit",
            OrderType::TakeProfitLimit => "take_profit_limit",
        }
    }
}

impl fmt::Display for OrderType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How long a working order stays alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeValidity {
    Day,
    Gtc,
}

impl TimeValidity {
    pub fn as_str(self) -> &'static str {
        match self {
            TimeValidity::Day => "DAY",
            TimeValidity::Gtc => "GTC",
        }
    }
}

impl fmt::Display for TimeValidity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A request to submit a new order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderRequest {
    /// Locally generated identifier, echoed to the broker as `clientOrderId`.
    pub client_order_id: String,
    pub symbol: String,
    pub side: Side,
    pub order_type: OrderType,
    /// Number of instruments, always positive; direction comes from `side`.
    pub quantity: f64,
    pub limit_price: Option<f64>,
    /// Price at which a stop or take-profit order becomes live.
    #[serde(default)]
    pub stop_price: Option<f64>,
    /// Quote currency to spend (buy) or receive (sell) instead of a quantity.
    #[serde(default)]
    pub amount_quote: Option<f64>,
    /// Refuse a fill that would cross the book immediately.
    #[serde(default)]
    pub post_only: bool,
    pub time_validity: TimeValidity,
    /// Instrument listing currency, e.g. `EUR` for `VWCEd_EQ`.
    pub currency: String,
    pub created_at: DateTime<Utc>,
}

/// Extra cost assumed on top of a reference price when sizing a market order.
///
/// A market order fixes the quantity and not the price, so the policy must cost the
/// fill it might actually get: two percent is the worst slippage this engine is
/// willing to treat as still being the order the strategy asked for.
pub const MARKET_ORDER_SLIPPAGE: f64 = 0.02;

impl OrderRequest {
    /// New limit order request.
    #[allow(clippy::too_many_arguments)]
    pub fn limit(
        client_order_id: impl Into<String>,
        symbol: impl Into<String>,
        side: Side,
        quantity: f64,
        limit_price: f64,
        time_validity: TimeValidity,
        currency: impl Into<String>,
        created_at: DateTime<Utc>,
    ) -> Self {
        Self {
            client_order_id: client_order_id.into(),
            symbol: symbol.into(),
            side,
            order_type: OrderType::Limit,
            quantity,
            limit_price: Some(limit_price),
            stop_price: None,
            amount_quote: None,
            post_only: false,
            time_validity,
            currency: currency.into(),
            created_at,
        }
    }

    /// Quantity with the Trading 212 sign convention (positive buy, negative sell).
    pub fn signed_quantity(&self) -> f64 {
        self.quantity * self.side.sign()
    }

    /// Worst-case gross value of the order in the instrument currency.
    pub fn gross_value(&self) -> Option<f64> {
        self.limit_price.map(|price| self.quantity * price)
    }

    /// Worst-case gross value, given what the instrument is currently worth.
    ///
    /// Every order type has to be costed, because an order the caps cannot see is an
    /// order the caps do not apply:
    ///
    /// * a resting order (`limit`, `stop_limit`, `take_profit_limit`) can never fill
    ///   worse than its own limit price, so that is the cost;
    /// * a `stop` or `take_profit` becomes a market order once the trigger is crossed,
    ///   and could gap away from it, so the worse of the trigger and the current
    ///   reference price is the cost;
    /// * a `market` order either already says how much currency it spends — that amount
    ///   is the cost, exactly — or is bought at whatever the book offers, costed as the
    ///   reference price plus [`MARKET_ORDER_SLIPPAGE`].
    ///
    /// `None` means the order cannot be costed at all, which is a refusal rather than a
    /// free pass.
    pub fn gross_value_with(&self, reference_price: Option<f64>) -> Option<f64> {
        let usable = |value: Option<f64>| value.filter(|value| value.is_finite() && *value > 0.0);
        let product = |price: f64| usable(Some(self.quantity * price));
        match self.order_type {
            OrderType::Limit | OrderType::StopLimit | OrderType::TakeProfitLimit => {
                product(usable(self.limit_price)?)
            }
            OrderType::Stop | OrderType::TakeProfit => {
                let trigger = usable(self.stop_price)?;
                let away = usable(reference_price).unwrap_or(trigger);
                product(trigger.max(away))
            }
            OrderType::Market => match usable(self.amount_quote) {
                Some(amount_quote) => Some(amount_quote),
                None => product(usable(reference_price)? * (1.0 + MARKET_ORDER_SLIPPAGE)),
            },
        }
    }

    /// Structural validity, independent of any policy or market state. Every
    /// problem is reported, so a refusal names all of them at once.
    ///
    /// A price the chosen order type has no field for is a refusal rather than a
    /// silent drop: no venue accepts one, and an order that arrives with less than
    /// the caller asked for is the kind of surprise this type exists to prevent.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors: Vec<String> = Vec::new();

        if self.symbol.trim().is_empty() {
            errors.push("order symbol is empty".to_string());
        }
        if self.client_order_id.trim().is_empty() {
            errors.push("order client_order_id is empty".to_string());
        }
        if !is_currency_code(&self.currency) {
            errors.push(format!(
                "order currency '{}' is not a 3 letter code",
                self.currency
            ));
        }

        let has_quantity = self.quantity.is_finite() && self.quantity > 0.0;
        let has_quote = self.amount_quote.is_some();
        if let Some(amount) = self.amount_quote {
            if !amount.is_finite() || amount <= 0.0 {
                errors.push(format!(
                    "amount_quote must be a positive finite number, got {amount}"
                ));
            }
        }
        if has_quantity == has_quote {
            errors.push(if has_quote {
                format!(
                    "an order sizes itself with quantity or amount_quote, never both: got quantity {}, amount_quote {:?}",
                    self.quantity, self.amount_quote
                )
            } else {
                format!(
                    "order quantity must be a positive finite number, got {}",
                    self.quantity
                )
            });
        }

        let order = self.order_type.as_str();
        let limit = self.limit_price;
        let stop = self.stop_price;
        match self.order_type {
            OrderType::Limit => {
                Self::require_price(&mut errors, "limit", limit);
                Self::forbid_price(&mut errors, order, "stop", stop);
            }
            OrderType::Market => {
                Self::forbid_price(&mut errors, order, "limit", limit);
                Self::forbid_price(&mut errors, order, "stop", stop);
            }
            OrderType::Stop | OrderType::TakeProfit => {
                Self::require_price(&mut errors, "stop", stop);
                Self::forbid_price(&mut errors, order, "limit", limit);
            }
            OrderType::StopLimit | OrderType::TakeProfitLimit => {
                Self::require_price(&mut errors, "stop", stop);
                Self::require_price(&mut errors, "limit", limit);
            }
        }
        if has_quote && self.order_type != OrderType::Market {
            errors.push(format!(
                "amount_quote sizes a market order, not a {order} one"
            ));
        }
        if self.post_only && self.order_type != OrderType::Limit {
            errors.push(format!(
                "post_only is only meaningful for a limit order, not a {order} one"
            ));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    fn require_price(errors: &mut Vec<String>, name: &str, price: Option<f64>) {
        match price {
            Some(price) if price.is_finite() && price > 0.0 => {}
            Some(price) => errors.push(format!(
                "{name} price must be a positive finite number, got {price}"
            )),
            None => errors.push(format!("{name} orders require a {name} price")),
        }
    }

    fn forbid_price(errors: &mut Vec<String>, order: &str, name: &str, price: Option<f64>) {
        if let Some(price) = price {
            errors.push(format!(
                "a {order} order has no {name} price, but {price} was given"
            ));
        }
    }
}

/// Lifecycle state of an order at the broker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderState {
    Pending,
    PartiallyFilled,
    Filled,
    Cancelled,
    Rejected,
}

impl OrderState {
    pub fn as_str(self) -> &'static str {
        match self {
            OrderState::Pending => "pending",
            OrderState::PartiallyFilled => "partially_filled",
            OrderState::Filled => "filled",
            OrderState::Cancelled => "cancelled",
            OrderState::Rejected => "rejected",
        }
    }

    /// No further fills are possible.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            OrderState::Filled | OrderState::Cancelled | OrderState::Rejected
        )
    }
}

impl fmt::Display for OrderState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Broker-reported status of a submitted order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderStatus {
    /// Broker-assigned identifier.
    pub order_id: String,
    pub client_order_id: Option<String>,
    pub symbol: String,
    pub side: Side,
    pub order_type: OrderType,
    pub time_validity: TimeValidity,
    /// Instrument listing currency.
    pub currency: String,
    pub requested_quantity: f64,
    pub filled_quantity: f64,
    pub limit_price: Option<f64>,
    /// Price at which a stop or take-profit order becomes a live order. Read back from
    /// the venue, never invented: an order with no trigger reports `None`.
    #[serde(default)]
    pub stop_price: Option<f64>,
    /// Volume weighted average price of everything filled so far.
    pub average_fill_price: Option<f64>,
    pub state: OrderState,
    pub status_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl OrderStatus {
    pub fn unfilled_quantity(&self) -> f64 {
        (self.requested_quantity - self.filled_quantity).max(0.0)
    }

    pub fn fill_ratio(&self) -> f64 {
        if self.requested_quantity > 0.0 {
            (self.filled_quantity / self.requested_quantity).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// A single execution against an order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fill {
    pub fill_id: String,
    pub order_id: String,
    pub symbol: String,
    pub side: Side,
    pub quantity: f64,
    pub price: f64,
    /// Broker commission in the account base currency.
    pub commission: f64,
    /// Fees for converting the fill currency into the base currency.
    pub fx_fee: f64,
    pub currency: String,
    pub timestamp: DateTime<Utc>,
}

/// A held instrument position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub symbol: String,
    pub quantity: f64,
    /// Average acquisition price in the instrument currency.
    pub average_price: f64,
    /// Last observed price in the instrument currency.
    pub current_price: Option<f64>,
    /// Market value expressed in the account base currency.
    pub market_value: f64,
    /// Unrealised profit and loss expressed in the account base currency.
    pub unrealised_pnl: f64,
    pub currency: String,
}

impl Position {
    pub fn is_open(&self) -> bool {
        self.quantity > 0.0
    }
}

/// Broker account snapshot. All amounts are in the account base currency;
/// unrealised profit and loss lives per position, not in the summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccountSummary {
    /// Account base currency.
    pub currency: String,
    pub cash: f64,
    /// Market value of all holdings.
    pub equities: f64,
    /// Cash plus holdings.
    pub total: f64,
    pub available_cash_to_trade: f64,
    pub margin_exposure: f64,
}

/// One OHLCV bar. `timestamp` is the bar's open time in UTC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bar {
    pub symbol: String,
    pub timestamp: DateTime<Utc>,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    /// Instrument listing currency, when known.
    pub currency: Option<String>,
}

impl Bar {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        symbol: impl Into<String>,
        timestamp: DateTime<Utc>,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
        currency: Option<impl Into<String>>,
    ) -> Self {
        Self {
            symbol: symbol.into(),
            timestamp,
            open,
            high,
            low,
            close,
            volume,
            currency: currency.map(Into::into),
        }
    }

    /// Rejects bars that cannot come from a real session.
    pub fn validate(&self) -> Result<(), String> {
        if self.symbol.trim().is_empty() {
            return Err("bar symbol is empty".to_string());
        }
        for (name, value) in [
            ("open", self.open),
            ("high", self.high),
            ("low", self.low),
            ("close", self.close),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!(
                    "bar {name} must be a positive finite number, got {value}"
                ));
            }
        }
        if !self.volume.is_finite() || self.volume < 0.0 {
            return Err(format!(
                "bar volume must be finite and non-negative, got {}",
                self.volume
            ));
        }
        if self.high < self.low {
            return Err(format!("bar high {} is below low {}", self.high, self.low));
        }
        if self.high < self.open || self.high < self.close {
            return Err(format!(
                "bar high {} does not contain open/close",
                self.high
            ));
        }
        if self.low > self.open || self.low > self.close {
            return Err(format!("bar low {} does not contain open/close", self.low));
        }
        if let Some(currency) = &self.currency {
            if !is_currency_code(currency) {
                return Err(format!("bar currency '{currency}' is not a 3 letter code"));
            }
        }
        Ok(())
    }
}

/// What the pipeline saw in the market at one point in time, journaled for every
/// cycle whether or not a trade followed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketObservation {
    pub symbol: String,
    pub observed_at: DateTime<Utc>,
    pub last_price: f64,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub spread_bps: Option<f64>,
    pub daily_volume: f64,
    pub sma: Option<f64>,
    pub divergence: Option<f64>,
    pub mode: ExecutionMode,
}

impl MarketObservation {
    /// Quoted spread in basis points of the mid price.
    pub fn spread_bps_from_quote(bid: f64, ask: f64) -> Option<f64> {
        let mid = (bid + ask) / 2.0;
        if bid > 0.0 && ask >= bid && mid > 0.0 {
            Some((ask - bid) / mid * 10_000.0)
        } else {
            None
        }
    }
}

/// A signal the strategy wants to act on, before the risk engine sees it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TradeCandidate {
    pub candidate_id: String,
    pub symbol: String,
    pub side: Side,
    pub quantity: f64,
    pub limit_price: f64,
    /// Gross value in the account base currency.
    pub expected_notional: f64,
    pub currency: String,
    pub sma: f64,
    pub divergence: f64,
    pub rationale: String,
    pub created_at: DateTime<Utc>,
    pub mode: ExecutionMode,
}

/// Machine readable code for why an opportunity was not taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionCode {
    /// Request fails structural validation.
    InvalidOrder,
    /// Policy is not acceptable for the requested execution mode.
    ModeNotAuthorized,
    UnauthorizedInstrument,
    /// MyBook is not writable, so trades could not be durably audited.
    StorageUnavailable,
    TotalLossBreached,
    DailyLossBreached,
    /// A shutdown policy is in force.
    ShutdownActive,
    PositionSizeLimit,
    PortfolioExposureLimit,
    SectorExposureLimit,
    OrderFrequencyLimit,
    LiquidityBelowMinimum,
    SpreadAboveMaximum,
    /// Phase 1 is long only; a sell cannot exceed the held quantity.
    LongOnlyViolation,
    /// Instrument currency differs from base currency with no rate available.
    FxRateUnavailable,
    /// Nothing prices the order: no limit, no trigger, no quote amount and no reference
    /// price, so no cap can be applied to it.
    NoPriceToSize,
}

impl RejectionCode {
    pub fn as_str(self) -> &'static str {
        match self {
            RejectionCode::InvalidOrder => "invalid_order",
            RejectionCode::ModeNotAuthorized => "mode_not_authorized",
            RejectionCode::UnauthorizedInstrument => "unauthorized_instrument",
            RejectionCode::StorageUnavailable => "storage_unavailable",
            RejectionCode::TotalLossBreached => "total_loss_breached",
            RejectionCode::DailyLossBreached => "daily_loss_breached",
            RejectionCode::ShutdownActive => "shutdown_active",
            RejectionCode::PositionSizeLimit => "position_size_limit",
            RejectionCode::PortfolioExposureLimit => "portfolio_exposure_limit",
            RejectionCode::SectorExposureLimit => "sector_exposure_limit",
            RejectionCode::OrderFrequencyLimit => "order_frequency_limit",
            RejectionCode::LiquidityBelowMinimum => "liquidity_below_minimum",
            RejectionCode::SpreadAboveMaximum => "spread_above_maximum",
            RejectionCode::LongOnlyViolation => "long_only_violation",
            RejectionCode::FxRateUnavailable => "fx_rate_unavailable",
            RejectionCode::NoPriceToSize => "no_price_to_size",
        }
    }
}

impl fmt::Display for RejectionCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One reason an order or candidate was refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectionReason {
    pub code: RejectionCode,
    pub detail: String,
}

impl RejectionReason {
    pub fn new(code: RejectionCode, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for RejectionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

/// Book state the risk engine reads before approving anything.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioState {
    /// False whenever MyBook is disconnected or read-only. New orders must pause.
    pub mybook_durable_available: bool,
    /// Cumulative realised loss breached the policy ceiling.
    pub total_loss_breached: bool,
    /// Loss inside the current Copenhagen calendar day breached the ceiling.
    pub daily_loss_breached: bool,
    /// A shutdown policy is in force for the experiment.
    pub shutdown_active: bool,
    /// Orders submitted today (Copenhagen calendar day).
    pub orders_today: u32,
    /// Cumulative realised profit and loss in the base currency. Negative is a loss.
    pub realised_pnl: f64,
    /// Realised profit and loss for the current day in the base currency.
    pub realised_pnl_today: f64,
    pub positions: Vec<Position>,
}

impl Default for PortfolioState {
    fn default() -> Self {
        Self {
            mybook_durable_available: true,
            total_loss_breached: false,
            daily_loss_breached: false,
            shutdown_active: false,
            orders_today: 0,
            realised_pnl: 0.0,
            realised_pnl_today: 0.0,
            positions: Vec::new(),
        }
    }
}

impl PortfolioState {
    /// Sum of absolute market values of open positions, in the base currency.
    pub fn gross_exposure(&self) -> f64 {
        self.positions
            .iter()
            .filter(|position| position.is_open())
            .map(|position| position.market_value.abs())
            .sum()
    }

    pub fn position_for(&self, symbol: &str) -> Option<&Position> {
        self.positions
            .iter()
            .find(|position| position.symbol == symbol)
    }
}

/// Microstructure context for one instrument at one instant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketContext {
    pub symbol: String,
    /// Instrument listing currency.
    pub currency: String,
    /// Conversion rate from `currency` into the policy base currency. Required
    /// when the two differ, ignored when they match.
    pub fx_rate_to_base: Option<f64>,
    pub daily_volume: f64,
    pub spread_bps: Option<f64>,
    pub reference_price: Option<f64>,
    pub as_of: DateTime<Utc>,
}

impl MarketContext {
    /// Base-currency value of an amount quoted in the instrument currency.
    pub fn to_base(&self, amount: f64, base_currency: Option<&str>) -> Option<f64> {
        match base_currency {
            None => Some(amount),
            Some(base) => {
                if base.eq_ignore_ascii_case(&self.currency) {
                    Some(amount)
                } else {
                    self.fx_rate_to_base
                        .filter(|rate| rate.is_finite() && *rate > 0.0)
                        .map(|rate| amount * rate)
                }
            }
        }
    }
}

/// One experiment day, written once per session and replicated to MyBook.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DailyLogEntry {
    pub day: NaiveDate,
    pub mode: ExecutionMode,
    pub starting_capital: f64,
    pub ending_capital: f64,
    pub realised_pnl: f64,
    pub unrealised_pnl: f64,
    pub commission_total: f64,
    /// FX conversion fees paid because instruments were listed outside the base currency.
    pub fx_fee_total: f64,
    pub orders_submitted: u32,
    pub orders_filled: u32,
    pub candidates_rejected: u32,
    pub gpu_window_open_at_log: bool,
    pub notes: String,
}

/// True for an ISO style three letter currency code, upper or lower case.
pub fn is_currency_code(value: &str) -> bool {
    value.len() == 3 && value.chars().all(|ch| ch.is_ascii_alphabetic())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn ts() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
    }

    fn bar(open: f64, high: f64, low: f64, close: f64, volume: f64) -> Bar {
        Bar::new(
            "VWCEd_EQ",
            ts(),
            open,
            high,
            low,
            close,
            volume,
            Some("EUR"),
        )
    }

    #[test]
    fn mode_and_enum_names_are_stable() {
        assert_eq!(ExecutionMode::Backtest.as_str(), "backtest");
        assert_eq!(ExecutionMode::Paper.to_string(), "paper");
        assert_eq!(ExecutionMode::Live.as_str(), "live");
        assert_eq!(Side::Buy.sign(), 1.0);
        assert_eq!(Side::Sell.sign(), -1.0);
        assert_eq!(TimeValidity::Day.as_str(), "DAY");
        assert_eq!(TimeValidity::Gtc.as_str(), "GTC");
        assert_eq!(OrderType::Limit.as_str(), "limit");
        assert_eq!(
            serde_json::to_string(&ExecutionMode::Paper).unwrap(),
            "\"paper\""
        );
        let parsed: ExecutionMode = serde_json::from_str("\"live\"").unwrap();
        assert_eq!(parsed, ExecutionMode::Live);
    }

    #[test]
    fn order_states_report_terminality() {
        assert!(!OrderState::Pending.is_terminal());
        assert!(!OrderState::PartiallyFilled.is_terminal());
        for state in [
            OrderState::Filled,
            OrderState::Cancelled,
            OrderState::Rejected,
        ] {
            assert!(state.is_terminal(), "{state} is terminal");
        }
    }

    #[test]
    fn signed_quantity_follows_the_trading212_convention() {
        let buy = OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            Side::Buy,
            2.0,
            11.5,
            TimeValidity::Day,
            "EUR",
            ts(),
        );
        let sell = OrderRequest {
            side: Side::Sell,
            ..buy.clone()
        };
        assert_eq!(buy.signed_quantity(), 2.0);
        assert_eq!(sell.signed_quantity(), -2.0);
        assert_eq!(buy.gross_value(), Some(23.0));
        assert_eq!(
            buy.time_validity,
            TimeValidity::Day,
            "constructors keep the validity"
        );
    }

    #[test]
    fn order_validation_covers_structure_only() {
        let valid = OrderRequest::limit(
            "cid-1",
            "SAPd_EQ",
            Side::Buy,
            1.0,
            200.0,
            TimeValidity::Gtc,
            "EUR",
            ts(),
        );
        assert_eq!(valid.validate(), Ok(()));
        assert!(OrderRequest {
            quantity: 0.0,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            quantity: f64::NAN,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            limit_price: None,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            limit_price: Some(-1.0),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            order_type: OrderType::Market,
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            symbol: " ".to_string(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            client_order_id: String::new(),
            ..valid.clone()
        }
        .validate()
        .is_err());
        assert!(OrderRequest {
            currency: "EU".to_string(),
            ..valid.clone()
        }
        .validate()
        .is_err());
    }

    /// A request with only the prices its order type can carry.
    fn ticket(order_type: OrderType) -> OrderRequest {
        OrderRequest {
            client_order_id: "cid-1".to_string(),
            symbol: "BTC-EUR".to_string(),
            side: Side::Buy,
            order_type,
            quantity: 1.0,
            limit_price: None,
            stop_price: None,
            amount_quote: None,
            post_only: false,
            time_validity: TimeValidity::Gtc,
            currency: "EUR".to_string(),
            created_at: ts(),
        }
    }

    #[test]
    fn every_order_type_names_the_prices_it_needs() {
        assert_eq!(OrderType::Stop.as_str(), "stop");
        assert_eq!(OrderType::StopLimit.as_str(), "stop_limit");
        assert_eq!(OrderType::TakeProfit.as_str(), "take_profit");
        assert_eq!(OrderType::TakeProfitLimit.as_str(), "take_profit_limit");
        assert_eq!(
            serde_json::to_string(&OrderType::TakeProfitLimit).unwrap(),
            "\"take_profit_limit\""
        );

        assert_eq!(ticket(OrderType::Market).validate(), Ok(()));
        assert_eq!(
            OrderRequest {
                stop_price: Some(9.0),
                ..ticket(OrderType::Stop)
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            OrderRequest {
                stop_price: Some(9.0),
                limit_price: Some(8.5),
                ..ticket(OrderType::StopLimit)
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            OrderRequest {
                stop_price: Some(12.0),
                ..ticket(OrderType::TakeProfit)
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            OrderRequest {
                stop_price: Some(12.0),
                limit_price: Some(12.5),
                ..ticket(OrderType::TakeProfitLimit)
            }
            .validate(),
            Ok(())
        );

        // A trigger order without its trigger, and a limit without its price.
        for order_type in [
            OrderType::Stop,
            OrderType::StopLimit,
            OrderType::TakeProfit,
            OrderType::TakeProfitLimit,
        ] {
            let mut errors = ticket(order_type).validate().unwrap_err();
            assert!(
                errors.iter().any(|error| error.starts_with("stop orders")),
                "{order_type}: {errors:?}"
            );
            errors = OrderRequest {
                stop_price: Some(0.0),
                ..ticket(order_type)
            }
            .validate()
            .unwrap_err();
            assert!(
                errors.iter().any(|error| error.contains("stop price")),
                "{order_type}: {errors:?}"
            );
        }
        assert!(ticket(OrderType::Limit)
            .validate()
            .unwrap_err()
            .iter()
            .any(|error| error == "limit orders require a limit price"));

        // A price no venue could take for that type is a refusal, not a drop.
        for (order_type, limit_price, stop_price) in [
            (OrderType::Market, Some(9.0), None),
            (OrderType::Market, None, Some(9.0)),
            (OrderType::Stop, Some(9.0), Some(8.0)),
            (OrderType::Limit, Some(9.0), Some(8.0)),
        ] {
            let errors = OrderRequest {
                limit_price,
                stop_price,
                ..ticket(order_type)
            }
            .validate()
            .unwrap_err();
            assert!(
                errors.iter().any(|error| error.contains("has no")),
                "{order_type}: {errors:?}"
            );
        }
    }

    #[test]
    fn an_order_is_sized_by_quantity_or_by_quote_amount() {
        assert_eq!(
            OrderRequest {
                quantity: 0.0,
                amount_quote: Some(250.0),
                ..ticket(OrderType::Market)
            }
            .validate(),
            Ok(())
        );
        for (label, request) in [
            (
                "both",
                OrderRequest {
                    amount_quote: Some(250.0),
                    ..ticket(OrderType::Market)
                },
            ),
            (
                "neither",
                OrderRequest {
                    quantity: 0.0,
                    ..ticket(OrderType::Market)
                },
            ),
            (
                "zero quote",
                OrderRequest {
                    quantity: 0.0,
                    amount_quote: Some(0.0),
                    ..ticket(OrderType::Market)
                },
            ),
            (
                "infinite quote",
                OrderRequest {
                    quantity: 0.0,
                    amount_quote: Some(f64::INFINITY),
                    ..ticket(OrderType::Market)
                },
            ),
            (
                "quote on a limit",
                OrderRequest {
                    quantity: 0.0,
                    amount_quote: Some(250.0),
                    limit_price: Some(9.0),
                    ..ticket(OrderType::Limit)
                },
            ),
        ] {
            assert!(request.validate().is_err(), "{label} must be refused");
        }
    }

    #[test]
    fn post_only_belongs_to_a_resting_limit_only() {
        assert_eq!(
            OrderRequest {
                post_only: true,
                limit_price: Some(9.0),
                ..ticket(OrderType::Limit)
            }
            .validate(),
            Ok(())
        );
        for order_type in [OrderType::Market, OrderType::Stop] {
            let request = OrderRequest {
                post_only: true,
                stop_price: (order_type == OrderType::Stop).then_some(9.0),
                ..ticket(order_type)
            };
            assert!(request.validate().is_err(), "{order_type}");
        }
    }

    #[test]
    fn validation_reports_every_problem_at_once() {
        let errors = OrderRequest {
            client_order_id: String::new(),
            symbol: " ".to_string(),
            currency: "EUR".repeat(4),
            quantity: -1.0,
            ..ticket(OrderType::Stop)
        }
        .validate()
        .expect_err("nothing about this order is usable");
        assert_eq!(errors.len(), 5, "{errors:?}");
    }

    #[test]
    fn an_old_order_request_still_deserializes() {
        let legacy = r#"{"client_order_id":"cid-1","symbol":"BTC-EUR","side":"buy",
            "order_type":"limit","quantity":1.0,"limit_price":9.0,"time_validity":"gtc",
            "currency":"EUR","created_at":"2026-01-15T10:00:00Z"}"#;
        let parsed: OrderRequest = serde_json::from_str(legacy).expect("phase 1 payload");
        assert_eq!(parsed.stop_price, None);
        assert_eq!(parsed.amount_quote, None);
        assert!(!parsed.post_only);
        assert_eq!(parsed.validate(), Ok(()));
    }

    #[test]
    fn an_old_order_status_still_deserializes() {
        let legacy = r#"{"order_id":"o-1","client_order_id":null,"symbol":"VWCEd_EQ",
            "side":"buy","order_type":"limit","time_validity":"day","currency":"EUR",
            "requested_quantity":4.0,"filled_quantity":0.0,"limit_price":11.0,
            "average_fill_price":null,"state":"pending","status_message":null,
            "created_at":"2026-01-15T10:00:00Z","updated_at":"2026-01-15T10:00:00Z"}"#;
        let parsed: OrderStatus = serde_json::from_str(legacy).expect("journal payload");
        assert_eq!(parsed.stop_price, None, "a status with no trigger field");
        assert_eq!(parsed.state, OrderState::Pending);
        let round_trip: OrderStatus =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(round_trip, parsed);
    }

    #[test]
    fn bar_validation_rejects_impossible_sessions() {
        assert_eq!(bar(10.0, 11.0, 9.0, 10.5, 1000.0).validate(), Ok(()));
        // Zero volume bars happen in thin Nordic listings and stay valid.
        assert!(bar(10.0, 10.0, 10.0, 10.0, 0.0).validate().is_ok());
        for reject in [
            bar(10.0, 9.0, 11.0, 10.5, 1.0),  // high below low
            bar(10.0, 11.0, 9.0, 12.0, 1.0),  // close above high
            bar(10.0, 11.0, 10.5, 9.5, 1.0),  // open below low
            bar(-10.0, 11.0, 9.0, 10.5, 1.0), // negative price
            bar(10.0, f64::NAN, 9.0, 10.5, 1.0),
            bar(10.0, 11.0, 9.0, 10.5, -1.0), // negative volume
            Bar {
                symbol: String::new(),
                ..bar(10.0, 11.0, 9.0, 10.5, 1.0)
            },
            Bar {
                currency: Some("dollars".to_string()),
                ..bar(10.0, 11.0, 9.0, 10.5, 1.0)
            },
        ] {
            assert!(
                reject.validate().is_err(),
                "expected rejection for {reject:?}"
            );
        }
    }

    #[test]
    fn order_status_tracks_partial_fills() {
        let status = OrderStatus {
            order_id: "o-1".to_string(),
            client_order_id: Some("cid-1".to_string()),
            symbol: "VWCEd_EQ".to_string(),
            side: Side::Buy,
            order_type: OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 4.0,
            filled_quantity: 1.0,
            limit_price: Some(10.0),
            stop_price: None,
            average_fill_price: Some(9.9),
            state: OrderState::PartiallyFilled,
            status_message: None,
            created_at: ts(),
            updated_at: ts(),
        };
        assert!((status.fill_ratio() - 0.25).abs() < 1e-12);
        assert_eq!(status.unfilled_quantity(), 3.0);
        let zero = OrderStatus {
            requested_quantity: 0.0,
            ..status
        };
        assert_eq!(zero.fill_ratio(), 0.0);
        assert_eq!(zero.unfilled_quantity(), 0.0);
    }

    #[test]
    fn quoted_spread_in_basis_points() {
        let spread = MarketObservation::spread_bps_from_quote(99.0, 101.0).unwrap();
        assert!((spread - 200.0).abs() < 1e-9, "2 on a 100 mid is 200 bps");
        assert_eq!(MarketObservation::spread_bps_from_quote(0.0, 1.0), None);
        assert_eq!(MarketObservation::spread_bps_from_quote(101.0, 99.0), None);
    }

    #[test]
    fn portfolio_state_aggregates_exposure() {
        let state = PortfolioState {
            positions: vec![
                Position {
                    symbol: "VWCEd_EQ".to_string(),
                    quantity: 2.0,
                    average_price: 10.0,
                    current_price: Some(11.0),
                    market_value: 22.0,
                    unrealised_pnl: 2.0,
                    currency: "EUR".to_string(),
                },
                Position {
                    symbol: "SAPd_EQ".to_string(),
                    quantity: 0.0,
                    average_price: 10.0,
                    current_price: None,
                    market_value: 0.0,
                    unrealised_pnl: 0.0,
                    currency: "EUR".to_string(),
                },
            ],
            ..PortfolioState::default()
        };
        assert!((state.gross_exposure() - 22.0).abs() < 1e-9);
        assert!(state.position_for("VWCEd_EQ").is_some());
        assert!(state.position_for("ASMLa_EQ").is_none());
        assert!(state.position_for("SAPd_EQ").map(Position::is_open) == Some(false));
        assert!(
            state.mybook_durable_available,
            "default assumes durable storage"
        );
        assert_eq!(state.orders_today, 0);
    }

    #[test]
    fn currency_conversion_is_explicit_or_absent() {
        let ctx = MarketContext {
            symbol: "Novo-B_EQ".to_string(),
            currency: "DKK".to_string(),
            fx_rate_to_base: Some(0.134),
            daily_volume: 100_000.0,
            spread_bps: Some(12.0),
            reference_price: Some(300.0),
            as_of: ts(),
        };
        assert_eq!(ctx.to_base(100.0, Some("DKK")), Some(100.0));
        assert!(ctx.to_base(100.0, Some("EUR")).unwrap() - 13.4 < 1e-9);
        assert_eq!(ctx.to_base(100.0, None), Some(100.0));
        let ctx = MarketContext {
            fx_rate_to_base: None,
            ..ctx
        };
        assert_eq!(ctx.to_base(100.0, Some("EUR")), None);
        let ctx = MarketContext {
            fx_rate_to_base: Some(-1.0),
            ..ctx
        };
        assert_eq!(ctx.to_base(100.0, Some("EUR")), None);
    }

    #[test]
    fn rejection_codes_have_unique_serialisable_names() {
        let codes = [
            RejectionCode::InvalidOrder,
            RejectionCode::ModeNotAuthorized,
            RejectionCode::UnauthorizedInstrument,
            RejectionCode::StorageUnavailable,
            RejectionCode::TotalLossBreached,
            RejectionCode::DailyLossBreached,
            RejectionCode::ShutdownActive,
            RejectionCode::PositionSizeLimit,
            RejectionCode::PortfolioExposureLimit,
            RejectionCode::SectorExposureLimit,
            RejectionCode::OrderFrequencyLimit,
            RejectionCode::LiquidityBelowMinimum,
            RejectionCode::SpreadAboveMaximum,
            RejectionCode::LongOnlyViolation,
            RejectionCode::FxRateUnavailable,
        ];
        let mut names: Vec<&str> = codes.iter().map(|code| code.as_str()).collect();
        names.sort_unstable();
        let unique = names.len();
        names.dedup();
        assert_eq!(names.len(), unique, "rejection codes must not collide");
        assert!(
            RejectionReason::new(RejectionCode::ShutdownActive, "detail")
                .to_string()
                .starts_with("shutdown_active:")
        );
    }

    #[test]
    fn currency_code_helper() {
        assert!(is_currency_code("EUR"));
        assert!(is_currency_code("dkk"));
        assert!(!is_currency_code("EU"));
        assert!(!is_currency_code("EURO"));
        assert!(!is_currency_code("E1R"));
    }

    #[test]
    fn core_types_round_trip_through_json() {
        let candidate = TradeCandidate {
            candidate_id: "cand-1".to_string(),
            symbol: "ASMLa_EQ".to_string(),
            side: Side::Buy,
            quantity: 0.5,
            limit_price: 700.0,
            expected_notional: 350.0,
            currency: "EUR".to_string(),
            sma: 760.0,
            divergence: -0.0789,
            rationale: "price 7.9% below 25 day SMA".to_string(),
            created_at: ts(),
            mode: ExecutionMode::Paper,
        };
        let json = serde_json::to_string(&candidate).unwrap();
        let back: TradeCandidate = serde_json::from_str(&json).unwrap();
        assert_eq!(back, candidate);

        let observation = MarketObservation {
            symbol: "VWCEd_EQ".to_string(),
            observed_at: ts(),
            last_price: 11.0,
            bid: Some(10.99),
            ask: Some(11.01),
            spread_bps: Some(18.2),
            daily_volume: 250_000.0,
            sma: Some(11.4),
            divergence: Some(-0.035),
            mode: ExecutionMode::Backtest,
        };
        let back: MarketObservation =
            serde_json::from_str(&serde_json::to_string(&observation).unwrap()).unwrap();
        assert_eq!(back, observation);

        let entry = DailyLogEntry {
            day: ts().date_naive(),
            mode: ExecutionMode::Paper,
            starting_capital: 500.0,
            ending_capital: 497.5,
            realised_pnl: -2.5,
            unrealised_pnl: 0.0,
            commission_total: 2.0,
            fx_fee_total: 0.5,
            orders_submitted: 1,
            orders_filled: 1,
            candidates_rejected: 3,
            gpu_window_open_at_log: true,
            notes: "one limit fill".to_string(),
        };
        let back: DailyLogEntry =
            serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn every_order_type_can_be_costed_for_the_risk_engine() {
        let base = OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            Side::Buy,
            2.0,
            10.0,
            TimeValidity::Day,
            "EUR",
            ts(),
        );
        let priced = |order_type, limit_price, stop_price, amount_quote, quantity| OrderRequest {
            order_type,
            limit_price,
            stop_price,
            amount_quote,
            quantity,
            ..base.clone()
        };

        // A resting order is costed at its own limit price, whatever the market says.
        for order_type in [
            OrderType::Limit,
            OrderType::StopLimit,
            OrderType::TakeProfitLimit,
        ] {
            let order = priced(order_type, Some(10.0), Some(11.0), None, 2.0);
            assert_eq!(
                order.gross_value_with(Some(10_000.0)),
                Some(20.0),
                "a {order_type} fills no worse than its limit price"
            );
            assert_eq!(order.gross_value_with(None), Some(20.0));
            // Without the limit price there is nothing to cost, not even a reference.
            let order = priced(order_type, None, Some(11.0), None, 2.0);
            assert_eq!(order.gross_value_with(Some(10.0)), None);
        }

        // A bare trigger order pays the worse of its trigger and the going price.
        for order_type in [OrderType::Stop, OrderType::TakeProfit] {
            let order = priced(order_type, None, Some(10.0), None, 2.0);
            assert_eq!(
                order.gross_value_with(Some(12.0)),
                Some(24.0),
                "a {order_type} can gap away from its trigger"
            );
            assert_eq!(order.gross_value_with(Some(8.0)), Some(20.0));
            assert_eq!(order.gross_value_with(None), Some(20.0));
            let order = priced(order_type, None, None, None, 2.0);
            assert_eq!(order.gross_value_with(Some(10.0)), None);
        }

        // A market order is either its quote amount, or quantity at reference + buffer.
        let order = priced(OrderType::Market, None, None, Some(25.12), 0.0);
        assert_eq!(order.gross_value_with(None), Some(25.12));
        assert_eq!(order.gross_value_with(Some(10_000.0)), Some(25.12));
        let order = priced(OrderType::Market, None, None, None, 2.0);
        let gross = order.gross_value_with(Some(50.0)).expect("costable");
        assert!(
            (gross - 102.0).abs() < 1e-9 && gross > 100.0,
            "the slippage buffer, not spot: {gross}"
        );
        assert_eq!(order.gross_value_with(None), None);
        assert_eq!(order.gross_value_with(Some(f64::NAN)), None);
        assert!(
            priced(OrderType::Market, None, None, None, 0.0)
                .gross_value_with(Some(50.0))
                .is_none(),
            "zero quantity is not a costable order"
        );

        // The old view stays put: it only ever knew limit prices.
        assert_eq!(base.gross_value(), Some(20.0));
        assert_eq!(
            priced(OrderType::Market, None, None, None, 2.0).gross_value(),
            None
        );
    }
}
