//! Immutable experimental capital policy and the risk engine that enforces it.
//!
//! Phase 1 treats the policy as a hard contract: a limit that is absent is simply
//! unknown, and unknown limits are never silently replaced by a number invented
//! in code. `LIVE` therefore refuses to run unless every risk parameter was
//! written down by the owner.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::types::{
    ExecutionMode, MarketContext, OrderRequest, PortfolioState, RejectionCode, RejectionReason,
    Side,
};

/// What to do with the book when the experiment is halted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShutdownPolicy {
    /// Keep positions, stop taking new ones.
    #[default]
    HoldExisting,
    /// Pull every working order, keep the fills.
    CancelOpenOrdersAndHold,
    /// Exit all positions on the next European session.
    FlattenOnNextSession,
}

impl ShutdownPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            ShutdownPolicy::HoldExisting => "hold-existing",
            ShutdownPolicy::CancelOpenOrdersAndHold => "cancel-open-orders-and-hold",
            ShutdownPolicy::FlattenOnNextSession => "flatten-on-next-session",
        }
    }

    /// Whether working orders must be cancelled as part of the shutdown.
    pub fn cancels_open_orders(self) -> bool {
        !matches!(self, ShutdownPolicy::HoldExisting)
    }
}

impl fmt::Display for ShutdownPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ShutdownPolicy {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "hold-existing" | "hold" => Ok(ShutdownPolicy::HoldExisting),
            "cancel-open-orders-and-hold" => Ok(ShutdownPolicy::CancelOpenOrdersAndHold),
            "flatten-on-next-session" => Ok(ShutdownPolicy::FlattenOnNextSession),
            other => Err(format!("unknown shutdown policy '{other}'")),
        }
    }
}

/// Owner-authored limits for one experiment.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CapitalPolicy {
    /// Account currency every monetary field is expressed in.
    pub base_currency: Option<String>,
    pub experimental_capital: Option<f64>,
    pub maximum_position_size: Option<f64>,
    pub maximum_daily_loss: Option<f64>,
    pub maximum_total_loss: Option<f64>,
    pub maximum_portfolio_exposure: Option<f64>,
    pub maximum_sector_exposure: Option<f64>,
    pub maximum_order_frequency_per_day: Option<u32>,
    pub minimum_liquidity_daily_volume: Option<f64>,
    pub maximum_spread_bps: Option<f64>,
    /// Leverage is never permitted in Phase 1, in any mode.
    pub allow_leverage: bool,
    /// Separate, deliberate owner decision required before any LIVE order.
    pub live_authorized: bool,
    pub authorized_instruments: Vec<String>,
    /// Instruments that may be bought in fractions, e.g. `["BTCEUR"]`. A 100 EUR
    /// budget buys no whole bitcoin, so without an entry here the sizing floors
    /// to zero and the instrument is untradeable (LTSIM-02). Every instrument
    /// missing from this list keeps whole-unit sizing.
    pub fractional_instruments: Vec<String>,
    /// Quantity step a fractional instrument is rounded down to. Defaults to 1e-8.
    pub fractional_quantity_step: Option<f64>,
    /// Optional instrument -> sector map backing `maximum_sector_exposure`.
    /// Instruments missing from the map are exempt from the sector limit.
    pub sector_map: std::collections::HashMap<String, String>,
    pub shutdown_policy: ShutdownPolicy,
}

/// Errors produced while reading a policy document.
#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("cannot read policy: {0}")]
    Io(#[from] std::io::Error),
    #[error("cannot parse policy: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid policy: {0}")]
    Invalid(String),
}

impl CapitalPolicy {
    /// Parse a TOML policy document.
    pub fn from_toml(text: &str) -> Result<Self, PolicyError> {
        toml::from_str(text).map_err(PolicyError::Parse)
    }

    /// Read and parse a TOML policy file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PolicyError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_toml(&text)
    }

    pub fn base_currency(&self) -> Option<&str> {
        self.base_currency.as_deref()
    }

    /// Every numeric risk parameter, for uniform validation and reporting.
    pub fn numeric_limits(&self) -> Vec<(&'static str, Option<f64>)> {
        vec![
            ("experimental_capital", self.experimental_capital),
            ("maximum_position_size", self.maximum_position_size),
            ("maximum_daily_loss", self.maximum_daily_loss),
            ("maximum_total_loss", self.maximum_total_loss),
            (
                "maximum_portfolio_exposure",
                self.maximum_portfolio_exposure,
            ),
            ("maximum_sector_exposure", self.maximum_sector_exposure),
            (
                "minimum_liquidity_daily_volume",
                self.minimum_liquidity_daily_volume,
            ),
            ("maximum_spread_bps", self.maximum_spread_bps),
        ]
    }

    /// Whether `symbol` is inside the authorized universe. Comparison is
    /// case-insensitive because broker feeds differ on casing.
    pub fn is_authorized_instrument(&self, symbol: &str) -> bool {
        let trimmed = symbol.trim();
        self.authorized_instruments
            .iter()
            .any(|instrument| instrument.trim().eq_ignore_ascii_case(trimmed))
    }

    /// Smallest quantity `symbol` is traded in: the fractional step where the
    /// owner declared one, one whole unit everywhere else.
    pub fn quantity_step(&self, symbol: &str) -> f64 {
        instrument_quantity_step(
            &self.fractional_instruments,
            self.fractional_quantity_step,
            symbol,
        )
    }

    /// Round a computed quantity down to `symbol`'s step (LTSIM-02). A 100 EUR
    /// budget buys a fraction of a bitcoin and no part of a fund unit.
    pub fn floor_quantity(&self, symbol: &str, raw: f64) -> f64 {
        floor_to_step(raw, self.quantity_step(symbol))
    }

    /// Sector of an instrument, when the owner mapped it.
    pub fn sector_of(&self, symbol: &str) -> Option<&str> {
        self.sector_map
            .get(symbol.trim())
            .or_else(|| {
                self.sector_map
                    .iter()
                    .find(|(key, _)| key.trim().eq_ignore_ascii_case(symbol.trim()))
                    .map(|(_, value)| value)
            })
            .map(String::as_str)
    }
}

/// Default quantity step for an instrument the owner declared fractional.
pub const DEFAULT_FRACTIONAL_QUANTITY_STEP: f64 = 1e-8;

/// The step a policy actually offers: an unusable value never reaches sizing.
fn sane_step(step: Option<f64>) -> f64 {
    match step {
        Some(step) if step.is_finite() && step > 0.0 => step,
        _ => DEFAULT_FRACTIONAL_QUANTITY_STEP,
    }
}

/// Smallest tradable quantity of `symbol`: the configured step for an instrument
/// the owner declared fractional, one whole unit for anything else.
///
/// Keys are matched ignoring case and separator, because the same listing is
/// `BTCEUR` in a policy and `BTC-EUR` at the venue.
pub fn instrument_quantity_step(fractional: &[String], step: Option<f64>, symbol: &str) -> f64 {
    let wanted = instrument_key(symbol);
    let is_fractional = !wanted.is_empty()
        && fractional
            .iter()
            .map(|instrument| instrument_key(instrument))
            .any(|listed| listed == wanted);
    if is_fractional {
        sane_step(step)
    } else {
        1.0
    }
}

fn instrument_key(symbol: &str) -> String {
    symbol
        .trim()
        .chars()
        .filter(|ch| *ch != '-' && *ch != '_')
        .flat_map(char::to_uppercase)
        .collect()
}

/// Round `raw` down to a whole multiple of `step`, never up.
///
/// Every sizing site shares this helper, so a budget can never buy a quantity the
/// venue would reject. `step` 1.0 is whole-unit sizing: the behaviour a fund share
/// has always had.
pub fn floor_to_step(raw: f64, step: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        return 0.0;
    }
    if !step.is_finite() || step <= 0.0 {
        return raw.floor();
    }
    (raw / step).floor() * step
}

/// Outcome of a risk evaluation. Rejections carry every rule that fired, in a
/// deterministic order, so the journal can group them later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskDecision {
    Approved,
    Rejected(Vec<RejectionReason>),
}

impl RiskDecision {
    /// `Approved` when no rule fired.
    pub fn from_reasons(reasons: Vec<RejectionReason>) -> Self {
        if reasons.is_empty() {
            RiskDecision::Approved
        } else {
            RiskDecision::Rejected(reasons)
        }
    }

    pub fn is_approved(&self) -> bool {
        matches!(self, RiskDecision::Approved)
    }

    pub fn rejections(&self) -> &[RejectionReason] {
        match self {
            RiskDecision::Approved => &[],
            RiskDecision::Rejected(reasons) => reasons,
        }
    }

    pub fn codes(&self) -> Vec<RejectionCode> {
        self.rejections().iter().map(|reason| reason.code).collect()
    }
}

/// Deterministic gatekeeper between strategy intent and broker submission.
#[derive(Debug, Clone)]
pub struct RiskEngine {
    policy: CapitalPolicy,
}

impl RiskEngine {
    pub fn new(policy: CapitalPolicy) -> Self {
        Self { policy }
    }

    pub fn policy(&self) -> &CapitalPolicy {
        &self.policy
    }

    /// Refuse to operate in `mode` unless the policy is complete enough for it.
    ///
    /// `LIVE` rejects the policy when any monetary or risk parameter is missing,
    /// non-positive or non-finite, when leverage is allowed, when
    /// `live_authorized` is false, or when the instrument universe is empty.
    /// `PAPER` and `BACKTEST` may run on explicitly written test values, but
    /// still refuse `allow_leverage = true`.
    pub fn validate_for_mode(&self, mode: ExecutionMode) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();

        if self.policy.allow_leverage {
            errors.push(format!(
                "allow_leverage = true is never permitted ({} is long-only, unlevered)",
                mode
            ));
        }
        if let Some(currency) = self.policy.base_currency() {
            if !crate::types::is_currency_code(currency) {
                errors.push(format!(
                    "base_currency '{currency}' is not a 3 letter ISO code"
                ));
            }
        }
        for (name, value) in self.policy.numeric_limits() {
            if let Some(value) = value {
                if !value.is_finite() || value <= 0.0 {
                    errors.push(format!("{name} = {value} must be a positive finite number"));
                }
            }
        }
        if let Some(frequency) = self.policy.maximum_order_frequency_per_day {
            if frequency == 0 {
                errors.push("maximum_order_frequency_per_day = 0 blocks every order".to_string());
            }
        }
        if let Some(step) = self.policy.fractional_quantity_step {
            if !step.is_finite() || step <= 0.0 || step > 1.0 {
                errors.push(format!(
                    "fractional_quantity_step = {step} must be a finite positive step no larger than 1"
                ));
            }
        }

        if mode == ExecutionMode::Live {
            for (name, value) in self.policy.numeric_limits() {
                match value {
                    None => errors.push(format!("{name} must be set explicitly for LIVE")),
                    Some(value) if !value.is_finite() || value <= 0.0 => errors.push(format!(
                        "{name} = {value} must be positive and finite for LIVE"
                    )),
                    Some(_) => {}
                }
            }
            match self.policy.maximum_order_frequency_per_day {
                None => errors.push("maximum_order_frequency_per_day must be set for LIVE".into()),
                Some(0) => {
                    errors.push("maximum_order_frequency_per_day must be positive for LIVE".into())
                }
                Some(_) => {}
            }
            if !self.policy.live_authorized {
                errors.push("live_authorized = false, LIVE is hard-gated".to_string());
            }
            if self.policy.authorized_instruments.is_empty() {
                errors.push("authorized_instruments is empty, LIVE has no universe".to_string());
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Evaluate one order request against the policy, book state and market data.
    pub fn evaluate_order(
        &self,
        mode: ExecutionMode,
        req: &OrderRequest,
        state: &PortfolioState,
        ctx: &MarketContext,
    ) -> RiskDecision {
        let mut reasons: Vec<RejectionReason> = Vec::new();
        let policy = &self.policy;

        if let Err(errors) = self.validate_for_mode(mode) {
            reasons.push(RejectionReason::new(
                RejectionCode::ModeNotAuthorized,
                errors.join("; "),
            ));
        }

        if let Err(details) = req.validate() {
            reasons.push(RejectionReason::new(
                RejectionCode::InvalidOrder,
                details.join("; "),
            ));
        }

        if ctx.symbol.trim() != req.symbol.trim() {
            reasons.push(RejectionReason::new(
                RejectionCode::InvalidOrder,
                format!(
                    "market context is for '{}' but the order is for '{}'",
                    ctx.symbol, req.symbol
                ),
            ));
        }

        if !req.currency.eq_ignore_ascii_case(&ctx.currency) {
            reasons.push(RejectionReason::new(
                RejectionCode::InvalidOrder,
                format!(
                    "order currency '{}' does not match market data currency '{}'",
                    req.currency, ctx.currency
                ),
            ));
        }

        if !policy.is_authorized_instrument(&req.symbol) {
            reasons.push(RejectionReason::new(
                RejectionCode::UnauthorizedInstrument,
                format!("'{}' is not in authorized_instruments", req.symbol),
            ));
        }

        // Durable audit storage is a precondition for taking risk.
        if !state.mybook_durable_available {
            reasons.push(RejectionReason::new(
                RejectionCode::StorageUnavailable,
                "MyBook is unavailable, pausing all new orders",
            ));
        }
        if state.total_loss_breached {
            reasons.push(RejectionReason::new(
                RejectionCode::TotalLossBreached,
                "cumulative loss breached maximum_total_loss",
            ));
        }
        if state.daily_loss_breached {
            reasons.push(RejectionReason::new(
                RejectionCode::DailyLossBreached,
                "daily loss breached maximum_daily_loss",
            ));
        }
        if state.shutdown_active {
            reasons.push(RejectionReason::new(
                RejectionCode::ShutdownActive,
                format!("shutdown policy '{}' is in force", policy.shutdown_policy),
            ));
        }

        if let Some(frequency) = policy.maximum_order_frequency_per_day {
            if state.orders_today >= frequency {
                reasons.push(RejectionReason::new(
                    RejectionCode::OrderFrequencyLimit,
                    format!(
                        "{} orders submitted today, limit is {frequency}",
                        state.orders_today
                    ),
                ));
            }
        }

        if let Some(minimum) = policy.minimum_liquidity_daily_volume {
            if !ctx.daily_volume.is_finite() || ctx.daily_volume < minimum {
                reasons.push(RejectionReason::new(
                    RejectionCode::LiquidityBelowMinimum,
                    format!(
                        "daily volume {} is below minimum {minimum}",
                        ctx.daily_volume
                    ),
                ));
            }
        }

        if let Some(maximum) = policy.maximum_spread_bps {
            match ctx.spread_bps {
                None => reasons.push(RejectionReason::new(
                    RejectionCode::SpreadAboveMaximum,
                    format!("spread is unknown, cannot verify against {maximum} bps limit"),
                )),
                Some(spread) if spread > maximum => reasons.push(RejectionReason::new(
                    RejectionCode::SpreadAboveMaximum,
                    format!("spread {spread} bps exceeds limit {maximum} bps"),
                )),
                Some(_) => {}
            }
        }

        // Phase 1 is long only: a sell can never exceed what is held.
        if req.side == Side::Sell {
            let held = state
                .position_for(&req.symbol)
                .map(|position| position.quantity)
                .unwrap_or(0.0);
            if req.quantity > held {
                reasons.push(RejectionReason::new(
                    RejectionCode::LongOnlyViolation,
                    format!(
                        "selling {} of {} but only {} is held",
                        req.quantity, req.symbol, held
                    ),
                ));
            }
        }

        // Worst-case gross value at the prices the order itself declares, or at the
        // market's reference price when the order declares none, in base currency.
        let gross = req.gross_value_with(ctx.reference_price);
        let notional = match gross.and_then(|gross| ctx.to_base(gross, policy.base_currency())) {
            Some(notional) if notional.is_finite() && notional > 0.0 => Some(notional),
            _ => None,
        };
        let Some(notional) = notional else {
            if gross.is_some() {
                reasons.push(RejectionReason::new(
                    RejectionCode::FxRateUnavailable,
                    format!(
                        "no conversion rate from '{}' to '{}'",
                        ctx.currency,
                        policy.base_currency().unwrap_or("base")
                    ),
                ));
            } else {
                // Fail closed: an order that cannot be costed is an order the exposure
                // caps would silently let through, so it is refused instead.
                reasons.push(RejectionReason::new(
                    RejectionCode::NoPriceToSize,
                    format!(
                        "a {} order on '{}' has no price to size it with: no limit price, no \
                         trigger, no quote amount and no reference price",
                        req.order_type, req.symbol
                    ),
                ));
            }
            return RiskDecision::from_reasons(reasons);
        };

        if req.side == Side::Buy {
            if let Some(maximum) = policy.maximum_position_size {
                if notional > maximum {
                    reasons.push(RejectionReason::new(
                        RejectionCode::PositionSizeLimit,
                        format!("position value {notional:.2} exceeds maximum_position_size {maximum:.2}"),
                    ));
                }
            }

            if let Some(maximum) = policy.maximum_portfolio_exposure {
                let projected = state.gross_exposure() + notional;
                if projected > maximum {
                    reasons.push(RejectionReason::new(
                        RejectionCode::PortfolioExposureLimit,
                        format!("projected exposure {projected:.2} exceeds maximum_portfolio_exposure {maximum:.2}"),
                    ));
                }
            }

            if let Some(maximum) = policy.maximum_sector_exposure {
                if let Some(sector) = policy.sector_of(&req.symbol) {
                    let current: f64 = state
                        .positions
                        .iter()
                        .filter(|position| position.is_open())
                        .filter(|position| policy.sector_of(&position.symbol) == Some(sector))
                        .map(|position| position.market_value.abs())
                        .sum();
                    let projected = current + notional;
                    if projected > maximum {
                        reasons.push(RejectionReason::new(
                            RejectionCode::SectorExposureLimit,
                            format!("projected {sector} exposure {projected:.2} exceeds maximum_sector_exposure {maximum:.2}"),
                        ));
                    }
                }
            }
        }

        RiskDecision::from_reasons(reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{OrderType, TimeValidity};
    use chrono::{TimeZone, Utc};
    use std::collections::HashMap;

    fn now() -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
    }

    /// A fully specified policy: 100 EUR per position, 500 EUR gross, 5 orders a day.
    fn base_policy() -> CapitalPolicy {
        CapitalPolicy {
            base_currency: Some("EUR".to_string()),
            experimental_capital: Some(1_000.0),
            maximum_position_size: Some(100.0),
            maximum_daily_loss: Some(50.0),
            maximum_total_loss: Some(200.0),
            maximum_portfolio_exposure: Some(500.0),
            maximum_sector_exposure: Some(200.0),
            maximum_order_frequency_per_day: Some(5),
            minimum_liquidity_daily_volume: Some(10_000.0),
            maximum_spread_bps: Some(25.0),
            allow_leverage: false,
            live_authorized: false,
            authorized_instruments: vec![
                "VWCEd_EQ".to_string(),
                "SAPd_EQ".to_string(),
                "ASMLa_EQ".to_string(),
            ],
            fractional_instruments: Vec::new(),
            fractional_quantity_step: None,
            sector_map: HashMap::from([
                ("VWCEd_EQ".to_string(), "global-equities".to_string()),
                ("SAPd_EQ".to_string(), "software".to_string()),
                ("ASMLa_EQ".to_string(), "software".to_string()),
            ]),
            shutdown_policy: ShutdownPolicy::HoldExisting,
        }
    }

    fn engine() -> RiskEngine {
        RiskEngine::new(base_policy())
    }

    fn buy(symbol: &str, quantity: f64, price: f64) -> OrderRequest {
        OrderRequest {
            client_order_id: "c-1".to_string(),
            symbol: symbol.to_string(),
            side: Side::Buy,
            order_type: OrderType::Limit,
            quantity,
            limit_price: Some(price),
            stop_price: None,
            amount_quote: None,
            post_only: false,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            created_at: now(),
        }
    }

    fn context(symbol: &str) -> MarketContext {
        MarketContext {
            symbol: symbol.to_string(),
            currency: "EUR".to_string(),
            fx_rate_to_base: None,
            daily_volume: 1_000_000.0,
            spread_bps: Some(8.0),
            reference_price: Some(50.0),
            as_of: now(),
        }
    }

    fn position(symbol: &str, quantity: f64, market_value: f64) -> crate::types::Position {
        crate::types::Position {
            symbol: symbol.to_string(),
            quantity,
            average_price: 50.0,
            current_price: Some(50.0),
            market_value,
            unrealised_pnl: 0.0,
            currency: "EUR".to_string(),
        }
    }

    fn rejection_codes(decision: &RiskDecision) -> Vec<RejectionCode> {
        decision.codes()
    }

    #[test]
    fn paper_and_backtest_accept_a_complete_policy() {
        let engine = engine();
        assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
        assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
        // LIVE stays gated until the owner authorizes it explicitly.
        assert!(engine.validate_for_mode(ExecutionMode::Live).is_err());
    }

    #[test]
    fn live_requires_every_risk_parameter() {
        type Clearable = (&'static str, fn(&mut CapitalPolicy));
        let clearables: Vec<Clearable> = vec![
            ("experimental_capital", |p| p.experimental_capital = None),
            ("maximum_position_size", |p| p.maximum_position_size = None),
            ("maximum_daily_loss", |p| p.maximum_daily_loss = None),
            ("maximum_total_loss", |p| p.maximum_total_loss = None),
            ("maximum_portfolio_exposure", |p| {
                p.maximum_portfolio_exposure = None
            }),
            ("maximum_sector_exposure", |p| {
                p.maximum_sector_exposure = None
            }),
            ("minimum_liquidity_daily_volume", |p| {
                p.minimum_liquidity_daily_volume = None
            }),
            ("maximum_spread_bps", |p| p.maximum_spread_bps = None),
            ("maximum_order_frequency_per_day", |p| {
                p.maximum_order_frequency_per_day = None
            }),
        ];
        assert_eq!(clearables.len(), 9);
        for (name, clear) in clearables {
            let mut policy = base_policy();
            policy.live_authorized = true;
            clear(&mut policy);
            let engine = RiskEngine::new(policy);
            let errors = engine
                .validate_for_mode(ExecutionMode::Live)
                .expect_err("{name} must be mandatory for LIVE");
            assert!(
                errors.iter().any(|error| error.contains(name)),
                "LIVE should complain about {name}, got {errors:?}"
            );
            // The same gap is tolerated for paper and backtest, which is exactly
            // why LIVE needs the explicit number.
            assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
            assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
        }
    }

    #[test]
    fn live_refuses_a_policy_that_is_only_missing_live_authorization() {
        let engine = engine();
        let errors = engine
            .validate_for_mode(ExecutionMode::Live)
            .expect_err("live_authorized defaults to false");
        assert!(errors.iter().any(|error| error.contains("live_authorized")));
    }

    #[test]
    fn live_refuses_an_empty_instrument_universe() {
        let mut policy = base_policy();
        policy.live_authorized = true;
        policy.authorized_instruments.clear();
        let errors = RiskEngine::new(policy)
            .validate_for_mode(ExecutionMode::Live)
            .expect_err("LIVE needs an authorized universe");
        assert!(errors
            .iter()
            .any(|error| error.contains("authorized_instruments")));
    }

    #[test]
    fn live_is_permitted_once_the_owner_signs_off() {
        let mut policy = base_policy();
        policy.live_authorized = true;
        assert!(RiskEngine::new(policy)
            .validate_for_mode(ExecutionMode::Live)
            .is_ok());
    }

    #[test]
    fn leverage_is_rejected_in_every_mode() {
        for mode in [
            ExecutionMode::Backtest,
            ExecutionMode::Paper,
            ExecutionMode::Live,
        ] {
            let mut policy = base_policy();
            policy.allow_leverage = true;
            policy.live_authorized = true;
            let errors = RiskEngine::new(policy)
                .validate_for_mode(mode)
                .expect_err("leverage is never allowed");
            assert!(
                errors.iter().any(|error| error.contains("allow_leverage")),
                "{mode} should reject leverage, got {errors:?}"
            );
        }
    }

    #[test]
    fn non_positive_limits_are_rejected_in_every_mode() {
        for mode in [
            ExecutionMode::Backtest,
            ExecutionMode::Paper,
            ExecutionMode::Live,
        ] {
            for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
                let mut policy = base_policy();
                policy.maximum_position_size = Some(value);
                let errors = RiskEngine::new(policy)
                    .validate_for_mode(mode)
                    .expect_err("{value} is not a usable limit");
                assert!(errors
                    .iter()
                    .any(|error| error.contains("maximum_position_size")));
            }
        }
    }

    #[test]
    fn baseline_order_is_approved_in_paper_and_backtest() {
        let engine = engine();
        for mode in [ExecutionMode::Backtest, ExecutionMode::Paper] {
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 2.0, 50.0),
                &PortfolioState::default(),
                &context("VWCEd_EQ"),
            );
            assert_eq!(decision, RiskDecision::Approved, "{mode} should approve");
        }
    }

    #[test]
    fn live_orders_are_refused_until_the_policy_is_authorized() {
        let decision = engine().evaluate_order(
            ExecutionMode::Live,
            &buy("VWCEd_EQ", 2.0, 50.0),
            &PortfolioState::default(),
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::ModeNotAuthorized]
        );
    }

    #[test]
    fn unauthorized_instrument_is_refused() {
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("TSLA_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &context("TSLA_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::UnauthorizedInstrument]
        );
        // Authorization is case-insensitive across feeds.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy(" vwcEd_eq ", 1.0, 50.0),
            &PortfolioState::default(),
            &context(" vwcEd_eq "),
        );
        assert!(decision.is_approved());
    }

    #[test]
    fn missing_durable_storage_pauses_new_orders() {
        let state = PortfolioState {
            mybook_durable_available: false,
            ..PortfolioState::default()
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &state,
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::StorageUnavailable]
        );
    }

    #[test]
    fn breached_loss_limits_stop_new_positions() {
        for (state, expected) in [
            (
                PortfolioState {
                    total_loss_breached: true,
                    ..PortfolioState::default()
                },
                RejectionCode::TotalLossBreached,
            ),
            (
                PortfolioState {
                    daily_loss_breached: true,
                    ..PortfolioState::default()
                },
                RejectionCode::DailyLossBreached,
            ),
            (
                PortfolioState {
                    shutdown_active: true,
                    ..PortfolioState::default()
                },
                RejectionCode::ShutdownActive,
            ),
        ] {
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &state,
                &context("VWCEd_EQ"),
            );
            assert_eq!(
                rejection_codes(&decision),
                vec![expected],
                "{expected} must halt"
            );
        }
    }

    #[test]
    fn oversized_position_is_refused() {
        // 2 * 60 = 120 EUR against a 100 EUR ceiling.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 2.0, 60.0),
            &PortfolioState::default(),
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::PositionSizeLimit]
        );
        // Exactly on the limit is allowed.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 2.0, 50.0),
            &PortfolioState::default(),
            &context("VWCEd_EQ"),
        );
        assert!(decision.is_approved());
    }

    #[test]
    fn portfolio_exposure_ceiling_is_enforced() {
        let state = PortfolioState {
            positions: vec![position("ASMLa_EQ", 9.0, 450.0)],
            ..PortfolioState::default()
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 2.0, 50.0),
            &state,
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::PortfolioExposureLimit]
        );
        // Staying inside the ceiling with a smaller order is fine.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &state,
            &context("VWCEd_EQ"),
        );
        assert!(decision.is_approved());
    }

    #[test]
    fn sector_exposure_ceiling_is_enforced_per_sector() {
        let state = PortfolioState {
            positions: vec![position("ASMLa_EQ", 3.0, 150.0)],
            ..PortfolioState::default()
        };
        // SAPd_EQ shares the software sector with ASMLa_EQ.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("SAPd_EQ", 2.0, 50.0),
            &state,
            &context("SAPd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::SectorExposureLimit]
        );
        // VWCEd_EQ lives in another sector, so the same order is fine.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 2.0, 50.0),
            &state,
            &context("VWCEd_EQ"),
        );
        assert!(decision.is_approved());
    }

    #[test]
    fn instruments_without_a_sector_are_exempt_from_the_sector_ceiling() {
        let mut policy = base_policy();
        policy.sector_map.clear();
        let state = PortfolioState {
            positions: vec![position("ASMLa_EQ", 6.0, 300.0)],
            ..PortfolioState::default()
        };
        let decision = RiskEngine::new(policy).evaluate_order(
            ExecutionMode::Paper,
            &buy("SAPd_EQ", 1.0, 50.0),
            &state,
            &context("SAPd_EQ"),
        );
        assert!(decision.is_approved());
    }

    #[test]
    fn order_frequency_ceiling_is_enforced() {
        for (orders_today, approved) in [(4u32, true), (5, false), (6, false)] {
            let state = PortfolioState {
                orders_today,
                ..PortfolioState::default()
            };
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &state,
                &context("VWCEd_EQ"),
            );
            assert_eq!(
                decision.is_approved(),
                approved,
                "orders_today={orders_today}"
            );
            if !approved {
                assert_eq!(decision.codes(), vec![RejectionCode::OrderFrequencyLimit]);
            }
        }
    }

    #[test]
    fn illiquid_instruments_are_refused() {
        let ctx = MarketContext {
            daily_volume: 500.0,
            ..context("VWCEd_EQ")
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &ctx,
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::LiquidityBelowMinimum]
        );
    }

    /// A Danish listing is quoted in krone, and the ticket a trader would actually
    /// submit matches it. Without a conversion rate the engine has to refuse, and the
    /// FX gap must be the only reason it gives.
    #[test]
    fn a_dkk_listing_without_a_rate_is_refused_and_says_why() {
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &OrderRequest {
                currency: "DKK".to_string(),
                ..buy("VWCEd_EQ", 1.0, 112.0)
            },
            &PortfolioState::default(),
            &MarketContext {
                currency: "DKK".to_string(),
                ..context("VWCEd_EQ")
            },
        );
        let reasons = match decision {
            RiskDecision::Rejected(reasons) => reasons,
            other => panic!("a DKK listing with no rate must be refused, got {other:?}"),
        };
        assert_eq!(
            reasons[0].code,
            RejectionCode::FxRateUnavailable,
            "the FX gap is what stops this order: {reasons:?}"
        );
        assert_eq!(
            reasons.len(),
            1,
            "nothing else may fire: context() prices a liquid, tight-spread listing"
        );
        assert!(
            reasons[0]
                .detail
                .ends_with("no conversion rate from 'DKK' to 'EUR'"),
            "{:?}",
            reasons[0]
        );
    }

    #[test]
    fn wide_spreads_are_refused_and_unknown_spreads_are_treated_as_risk() {
        let ctx = MarketContext {
            spread_bps: Some(250.0),
            ..context("VWCEd_EQ")
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &ctx,
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::SpreadAboveMaximum]
        );

        let ctx = MarketContext {
            spread_bps: None,
            ..context("VWCEd_EQ")
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &ctx,
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::SpreadAboveMaximum]
        );
    }

    #[test]
    fn selling_more_than_is_held_is_refused() {
        let state = PortfolioState {
            positions: vec![position("VWCEd_EQ", 2.0, 100.0)],
            ..PortfolioState::default()
        };
        let mut order = buy("VWCEd_EQ", 3.0, 50.0);
        order.side = Side::Sell;
        let decision =
            engine().evaluate_order(ExecutionMode::Paper, &order, &state, &context("VWCEd_EQ"));
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::LongOnlyViolation]
        );

        order.quantity = 2.0;
        let decision =
            engine().evaluate_order(ExecutionMode::Paper, &order, &state, &context("VWCEd_EQ"));
        assert!(
            decision.is_approved(),
            "closing a held position is always allowed"
        );
    }

    #[test]
    fn cross_currency_orders_need_an_explicit_rate() {
        let mut policy = base_policy();
        policy.authorized_instruments.push("Novo-B_EQ".to_string());
        let engine = RiskEngine::new(policy);
        // 2 units at 50 DKK = 100 DKK gross.
        let order = OrderRequest {
            currency: "DKK".to_string(),
            ..buy("Novo-B_EQ", 2.0, 50.0)
        };
        let without_rate = MarketContext {
            currency: "DKK".to_string(),
            ..context("Novo-B_EQ")
        };
        let decision = engine.evaluate_order(
            ExecutionMode::Paper,
            &order,
            &PortfolioState::default(),
            &without_rate,
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::FxRateUnavailable],
            "guessing an FX rate is worse than skipping the trade"
        );

        // 100 DKK at 0.134 EUR/DKK = 13.40 EUR, comfortably inside every limit.
        let ctx = MarketContext {
            fx_rate_to_base: Some(0.134),
            ..without_rate.clone()
        };
        assert!(engine
            .evaluate_order(
                ExecutionMode::Paper,
                &order,
                &PortfolioState::default(),
                &ctx
            )
            .is_approved());

        // A rate that makes the order too large is still caught.
        let ctx = MarketContext {
            fx_rate_to_base: Some(1.2),
            ..without_rate.clone()
        };
        assert_eq!(
            engine
                .evaluate_order(
                    ExecutionMode::Paper,
                    &order,
                    &PortfolioState::default(),
                    &ctx
                )
                .codes(),
            vec![RejectionCode::PositionSizeLimit]
        );
    }

    #[test]
    fn fx_rate_scales_the_position_size_check() {
        // 2.4 units at 50 DKK = 120 DKK gross.
        let order = OrderRequest {
            currency: "DKK".to_string(),
            ..buy("ASMLa_EQ", 2.4, 50.0)
        };
        let ctx = MarketContext {
            currency: "DKK".to_string(),
            fx_rate_to_base: Some(1.0),
            ..context("ASMLa_EQ")
        };
        assert_eq!(
            engine()
                .evaluate_order(
                    ExecutionMode::Paper,
                    &order,
                    &PortfolioState::default(),
                    &ctx
                )
                .codes(),
            vec![RejectionCode::PositionSizeLimit]
        );
        // Half the rate halves the base-currency notional: 60 EUR, inside the cap.
        let ctx = MarketContext {
            fx_rate_to_base: Some(0.5),
            ..ctx
        };
        assert!(engine()
            .evaluate_order(
                ExecutionMode::Paper,
                &order,
                &PortfolioState::default(),
                &ctx
            )
            .is_approved());
    }

    #[test]
    fn order_currency_must_match_the_market_data_currency() {
        let order = OrderRequest {
            currency: "USD".to_string(),
            ..buy("VWCEd_EQ", 1.0, 50.0)
        };
        assert_eq!(
            engine()
                .evaluate_order(
                    ExecutionMode::Paper,
                    &order,
                    &PortfolioState::default(),
                    &context("VWCEd_EQ"),
                )
                .codes(),
            vec![RejectionCode::InvalidOrder]
        );
    }

    #[test]
    fn structurally_invalid_orders_are_refused_before_anything_else() {
        let engine = engine();
        let state = PortfolioState::default();
        let cases: Vec<(&str, OrderRequest)> = vec![
            ("zero quantity", buy("VWCEd_EQ", 0.0, 50.0)),
            ("negative quantity", buy("VWCEd_EQ", -1.0, 50.0)),
            ("nan quantity", buy("VWCEd_EQ", f64::NAN, 50.0)),
            ("zero price", buy("VWCEd_EQ", 1.0, 0.0)),
            (
                "missing price",
                OrderRequest {
                    limit_price: None,
                    ..buy("VWCEd_EQ", 1.0, 50.0)
                },
            ),
            (
                "market order",
                OrderRequest {
                    order_type: OrderType::Market,
                    ..buy("VWCEd_EQ", 1.0, 50.0)
                },
            ),
            ("empty ticker", buy("", 1.0, 50.0)),
            (
                "bad currency",
                OrderRequest {
                    currency: "eur".repeat(4),
                    ..buy("VWCEd_EQ", 1.0, 50.0)
                },
            ),
        ];
        for (label, order) in cases {
            let ctx = context(if order.symbol.is_empty() {
                "VWCEd_EQ"
            } else {
                &order.symbol
            });
            let decision = engine.evaluate_order(ExecutionMode::Paper, &order, &state, &ctx);
            assert!(
                decision.codes().contains(&RejectionCode::InvalidOrder),
                "{label} should be refused as invalid"
            );
        }
    }

    #[test]
    fn mismatched_market_context_is_refused() {
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("SAPd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::InvalidOrder]
        );
    }

    #[test]
    fn every_firing_rule_is_reported_in_a_stable_order() {
        let state = PortfolioState {
            mybook_durable_available: false,
            daily_loss_breached: true,
            orders_today: 9,
            ..PortfolioState::default()
        };
        let ctx = MarketContext {
            daily_volume: 1.0,
            spread_bps: Some(900.0),
            ..context("TSLA_EQ")
        };
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("TSLA_EQ", 10.0, 100.0),
            &state,
            &ctx,
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![
                RejectionCode::UnauthorizedInstrument,
                RejectionCode::StorageUnavailable,
                RejectionCode::DailyLossBreached,
                RejectionCode::OrderFrequencyLimit,
                RejectionCode::LiquidityBelowMinimum,
                RejectionCode::SpreadAboveMaximum,
                RejectionCode::PositionSizeLimit,
                RejectionCode::PortfolioExposureLimit,
            ]
        );
        // Repeated evaluation is byte-identical: the engine has no hidden state.
        let again = engine().evaluate_order(
            ExecutionMode::Paper,
            &buy("TSLA_EQ", 10.0, 100.0),
            &state,
            &ctx,
        );
        assert_eq!(decision, again);
    }

    #[test]
    fn decision_helpers() {
        assert_eq!(
            RiskDecision::from_reasons(Vec::new()),
            RiskDecision::Approved
        );
        let decision = RiskDecision::from_reasons(vec![RejectionReason::new(
            RejectionCode::ShutdownActive,
            "halted",
        )]);
        assert!(!decision.is_approved());
        assert_eq!(decision.rejections().len(), 1);
        assert_eq!(decision.rejections()[0].detail, "halted");
        assert_eq!(
            decision.rejections()[0].to_string(),
            "shutdown_active: halted"
        );
    }

    #[test]
    fn example_policy_template_parses_and_refuses_live() {
        let path = format!(
            "{}/../../config/policy.example.toml",
            env!("CARGO_MANIFEST_DIR")
        );
        let policy = CapitalPolicy::load(&path).expect("example policy must parse");
        assert_eq!(policy.base_currency(), Some("EUR"));
        assert!(!policy.allow_leverage);
        assert!(!policy.live_authorized);
        assert_eq!(policy.shutdown_policy, ShutdownPolicy::HoldExisting);
        assert!(policy
            .authorized_instruments
            .contains(&"VWCEd_EQ".to_string()));
        // Every monetary field is commented out on purpose, so LIVE must refuse.
        for (name, value) in policy.numeric_limits() {
            assert_eq!(value, None, "{name} must not have a template default");
        }
        let engine = RiskEngine::new(policy);
        assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
        assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
        let errors = engine
            .validate_for_mode(ExecutionMode::Live)
            .expect_err("template policy must never authorize LIVE");
        assert!(errors.len() >= 9);
    }

    #[test]
    fn policy_deserialization_rules() {
        let policy = CapitalPolicy::from_toml(
            r#"
base_currency = "DKK"
experimental_capital = 250.0
authorized_instruments = ["VWCEd_EQ"]
shutdown_policy = "flatten-on-next-session"
[sector_map]
VWCEd_EQ = "global-equities"
"#,
        )
        .expect("minimal policy");
        assert_eq!(policy.base_currency(), Some("DKK"));
        assert_eq!(policy.experimental_capital, Some(250.0));
        assert_eq!(policy.maximum_position_size, None);
        assert!(!policy.allow_leverage);
        assert!(!policy.live_authorized);
        assert_eq!(policy.shutdown_policy, ShutdownPolicy::FlattenOnNextSession);
        assert_eq!(policy.sector_of("VWCEd_EQ"), Some("global-equities"));
        assert_eq!(policy.sector_of("SAPd_EQ"), None);

        let error = CapitalPolicy::from_toml("maximum_position_size = 1.0\nunknown_field = 2")
            .expect_err("typos in a risk policy must not pass silently");
        assert!(error.to_string().contains("unknown_field"));

        let error = CapitalPolicy::from_toml("live_authorized = \"yes\"")
            .expect_err("booleans must be booleans");
        assert!(error.to_string().contains("live_authorized"));
    }

    #[test]
    fn default_policy_is_inert() {
        let policy = CapitalPolicy::default();
        assert!(!policy.allow_leverage);
        assert!(!policy.live_authorized);
        assert_eq!(policy.shutdown_policy, ShutdownPolicy::HoldExisting);
        assert!(policy.authorized_instruments.is_empty());
        for (_, value) in policy.numeric_limits() {
            assert_eq!(value, None);
        }
        // Inert means safe: backtest and paper run, live does not.
        let engine = RiskEngine::new(policy);
        assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
        assert!(engine.validate_for_mode(ExecutionMode::Live).is_err());
    }

    #[test]
    fn shutdown_policy_names_round_trip() {
        for (text, expected) in [
            ("hold-existing", ShutdownPolicy::HoldExisting),
            (
                "cancel-open-orders-and-hold",
                ShutdownPolicy::CancelOpenOrdersAndHold,
            ),
            (
                "flatten-on-next-session",
                ShutdownPolicy::FlattenOnNextSession,
            ),
        ] {
            let parsed: ShutdownPolicy = text.parse().expect("known policy name");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), text);
        }
        assert!("liquidate-now".parse::<ShutdownPolicy>().is_err());
        assert!(!ShutdownPolicy::HoldExisting.cancels_open_orders());
        assert!(ShutdownPolicy::CancelOpenOrdersAndHold.cancels_open_orders());
        assert!(ShutdownPolicy::FlattenOnNextSession.cancels_open_orders());
    }

    #[test]
    fn a_fractional_instrument_is_sized_in_steps_and_everything_else_in_units() {
        // LTSIM-02: 100 EUR at 46,855.68 buys no whole bitcoin, so the order was
        // rejected as "buys nothing" instead of buying a fraction of one.
        let mut policy = base_policy();
        assert_eq!(policy.quantity_step("VWCEd_EQ"), 1.0, "whole units");
        assert_eq!(policy.floor_quantity("VWCEd_EQ", 9.99), 9.0);
        assert_eq!(policy.floor_quantity("VWCEd_EQ", 100.0 / 46_855.68), 0.0);

        policy.fractional_instruments = vec!["BTCEUR".to_string()];
        assert_eq!(
            policy.quantity_step("btceur"),
            DEFAULT_FRACTIONAL_QUANTITY_STEP,
            "matched ignoring case"
        );
        assert_eq!(
            policy.quantity_step("BTC-EUR"),
            DEFAULT_FRACTIONAL_QUANTITY_STEP,
            "matched ignoring the venue separator"
        );
        let bought = policy.floor_quantity("BTCEUR", 100.0 / 46_855.68);
        assert!((bought - 0.00213421).abs() < 1e-11, "{bought}");
        assert!(
            bought * 46_855.68 <= 100.0,
            "rounding down never spends more than the budget"
        );
        assert!(
            (bought + DEFAULT_FRACTIONAL_QUANTITY_STEP) * 46_855.68 > 100.0,
            "and never leaves a whole step of budget unused"
        );
        assert_eq!(policy.floor_quantity("BTCEUR", 0.0), 0.0);
        assert_eq!(policy.floor_quantity("BTCEUR", -3.0), 0.0);
        assert_eq!(policy.floor_quantity("BTCEUR", f64::NAN), 0.0);
        assert_eq!(policy.floor_quantity("BTCEUR", f64::INFINITY), 0.0);

        policy.fractional_quantity_step = Some(0.001);
        assert!((policy.floor_quantity("BTCEUR", 2.3456) - 2.345).abs() < 1e-12);
    }

    #[test]
    fn a_policy_written_before_fractional_sizing_still_parses_and_buy_units() {
        let policy = CapitalPolicy::from_toml(
            r#"
base_currency = "EUR"
experimental_capital = 1000.0
authorized_instruments = ["BTCEUR"]
"#,
        )
        .expect("the old keys are still a complete policy");
        assert_eq!(policy.quantity_step("BTCEUR"), 1.0);
        assert!(policy.fractional_instruments.is_empty());
        assert_eq!(policy.fractional_quantity_step, None);
    }

    #[test]
    fn an_impossible_fractional_step_is_refused() {
        let mut policy = base_policy();
        policy.fractional_instruments = vec!["BTCEUR".to_string()];
        for step in [0.0, -1.0, f64::NAN, f64::INFINITY, 2.0] {
            policy.fractional_quantity_step = Some(step);
            let errors = RiskEngine::new(policy.clone())
                .validate_for_mode(ExecutionMode::Paper)
                .expect_err("{step} cannot be a quantity step");
            assert!(
                errors
                    .iter()
                    .any(|error| error.contains("fractional_quantity_step")),
                "{errors:?}"
            );
        }
        policy.fractional_quantity_step = Some(DEFAULT_FRACTIONAL_QUANTITY_STEP);
        assert!(RiskEngine::new(policy.clone())
            .validate_for_mode(ExecutionMode::Paper)
            .is_ok());
        // The step is sizing, not a risk limit: LIVE still asks for the eight
        // monetary parameters and nothing more.
        assert_eq!(policy.numeric_limits().len(), 8);
    }

    /// An order that names whichever prices its type uses, so the sizing rules can be
    /// exercised one order type at a time.
    fn sized(
        symbol: &str,
        order_type: OrderType,
        quantity: f64,
        limit_price: Option<f64>,
        stop_price: Option<f64>,
        amount_quote: Option<f64>,
    ) -> OrderRequest {
        OrderRequest {
            client_order_id: "c-sizing".to_string(),
            symbol: symbol.to_string(),
            side: Side::Buy,
            order_type,
            quantity,
            limit_price,
            stop_price,
            amount_quote,
            post_only: false,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            created_at: now(),
        }
    }

    fn reference(symbol: &str, price: Option<f64>) -> MarketContext {
        MarketContext {
            reference_price: price,
            ..context(symbol)
        }
    }

    #[test]
    fn a_market_order_is_costed_with_slippage_and_the_caps_apply() {
        let state = PortfolioState::default();
        // Two units of a 50 EUR reference price is exactly the 100 EUR ceiling, and a
        // market order is not filled at the reference price: the slippage buffer is what
        // makes this order over budget.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Market, 2.0, None, None, None),
            &state,
            &context("VWCEd_EQ"),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::PositionSizeLimit]
        );
        assert!(
            decision.rejections()[0].detail.contains("102.00"),
            "{}",
            decision.rejections()[0].detail
        );
        // A little less quantity is inside the ceiling even with the buffer on top.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Market, 1.9, None, None, None),
            &state,
            &context("VWCEd_EQ"),
        );
        assert!(decision.is_approved(), "{:?}", decision.rejections());
    }

    #[test]
    fn an_order_that_cannot_be_costed_is_refused_rather_than_skipped() {
        let state = PortfolioState::default();
        // A market order with neither a quote amount nor a reference price has no cost
        // the engine can name, so it is refused instead of sailing past the caps.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Market, 1.0, None, None, None),
            &state,
            &reference("VWCEd_EQ", None),
        );
        assert!(!decision.is_approved(), "an uncostable order must not pass");
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::NoPriceToSize],
            "{:?}",
            decision.rejections()
        );
        assert!(
            decision.rejections()[0]
                .detail
                .contains(&format!("{}", OrderType::Market)),
            "{}",
            decision.rejections()[0].detail
        );
        // The same hole in a trigger order is refused too, next to the structural error.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Stop, 1.0, None, None, None),
            &state,
            &reference("VWCEd_EQ", None),
        );
        assert!(!decision.is_approved());
        assert!(
            rejection_codes(&decision).contains(&RejectionCode::NoPriceToSize),
            "{:?}",
            decision.rejections()
        );
    }

    #[test]
    fn a_trigger_order_is_costed_at_the_worse_of_its_trigger_and_the_reference() {
        let state = PortfolioState::default();
        for order_type in [OrderType::Stop, OrderType::TakeProfit] {
            // Trigger 40 while the instrument trades at 60: the order turns into a
            // market order when it fires, so 60 is the cost and 2 units exceed 100.
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &sized("SAPd_EQ", order_type, 2.0, None, Some(40.0), None),
                &state,
                &reference("SAPd_EQ", Some(60.0)),
            );
            assert_eq!(
                rejection_codes(&decision),
                vec![RejectionCode::PositionSizeLimit],
                "{order_type} should be costed at the reference price"
            );
            // A trigger above the reference price is the worse case on its own.
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &sized("SAPd_EQ", order_type, 2.0, None, Some(60.0), None),
                &state,
                &reference("SAPd_EQ", Some(20.0)),
            );
            assert_eq!(
                rejection_codes(&decision),
                vec![RejectionCode::PositionSizeLimit],
                "{order_type} should be costed at the trigger price"
            );
            // Both prices inside the ceiling, and the order is approved.
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &sized("SAPd_EQ", order_type, 2.0, None, Some(40.0), None),
                &state,
                &reference("SAPd_EQ", Some(30.0)),
            );
            assert!(
                decision.is_approved(),
                "{order_type}: {:?}",
                decision.rejections()
            );
        }
    }

    #[test]
    fn a_quote_amount_sizes_a_market_order_exactly() {
        let state = PortfolioState::default();
        // The strategy already said how much currency it spends, so that number is the
        // cost and the ceiling bites even with no reference price in the context.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Market, 0.0, None, None, Some(150.0)),
            &state,
            &reference("VWCEd_EQ", None),
        );
        assert_eq!(
            rejection_codes(&decision),
            vec![RejectionCode::PositionSizeLimit]
        );
        assert!(
            decision.rejections()[0].detail.contains("150.00"),
            "{}",
            decision.rejections()[0].detail
        );
        // Inside the ceiling the same shape is approved with no reference price at all.
        let decision = engine().evaluate_order(
            ExecutionMode::Paper,
            &sized("VWCEd_EQ", OrderType::Market, 0.0, None, None, Some(90.0)),
            &state,
            &reference("VWCEd_EQ", None),
        );
        assert!(decision.is_approved(), "{:?}", decision.rejections());
    }

    #[test]
    fn a_limit_order_is_still_costed_at_its_limit_price_alone() {
        let state = PortfolioState::default();
        // Regression guard for the orders the engine already sized: a resting order can
        // never fill worse than its own limit price, so the reference price — and its
        // absence — must not move the answer.
        for price in [None, Some(0.01), Some(50.0), Some(100_000.0)] {
            let ctx = reference("VWCEd_EQ", price);
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &buy("VWCEd_EQ", 2.0, 60.0),
                &state,
                &ctx,
            );
            assert_eq!(
                rejection_codes(&decision),
                vec![RejectionCode::PositionSizeLimit],
                "reference price {price:?} must not change a limit order's cost"
            );
            let decision = engine().evaluate_order(
                ExecutionMode::Paper,
                &buy("VWCEd_EQ", 2.0, 50.0),
                &state,
                &ctx,
            );
            assert!(
                decision.is_approved(),
                "reference price {price:?}: {:?}",
                decision.rejections()
            );
        }
    }
}
