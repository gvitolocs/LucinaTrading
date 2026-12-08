//! LT-C005 — singular property suite: **Capital Policy & Immutable Risk Bounds**.
//!
//! Every test here is named `prop_*` so CI selects exactly this suite with
//! `cargo test --workspace --locked prop_`.
//!
//! The suite is checked against an *oracle* (`oracle_well_formed`,
//! `oracle_live_authorized`) transcribed from the specification rather than from
//! `policy.rs`. Agreement between the two is evidence; an oracle copied from the
//! implementation would only restate it.
//!
//! Verified clauses:
//!
//! 1. LIVE refuses a policy with any missing (`None`), non-positive or
//!    non-finite monetary/risk parameter, with `allow_leverage`, with
//!    `live_authorized = false`, or with an empty instrument universe.
//! 2. `allow_leverage = true` is refused in `Backtest`, `Paper` *and* `Live`.
//! 3. `evaluate_order` never approves while durable storage is disconnected, a
//!    loss ceiling is breached, the instrument is unauthorized, or a position /
//!    portfolio / sector / frequency / liquidity / spread bound is breached —
//!    including the exact boundary and NaN/inf inputs.
//! 4. `LiveAuthorization` soundness is proven where the type is defined, in
//!    `crates/broker/tests/prop_live_authorization.rs`: `core` is a dependency of
//!    `broker`, so it cannot name that type in the other direction.

use std::collections::HashMap;

use chrono::{DateTime, TimeZone, Utc};

use lucina_trading_core::{
    CapitalPolicy, ExecutionMode, MarketContext, OrderRequest, OrderType, PortfolioState, Position,
    RejectionCode, RiskDecision, RiskEngine, ShutdownPolicy, Side, TimeValidity,
};

const MODES: [ExecutionMode; 3] = [
    ExecutionMode::Backtest,
    ExecutionMode::Paper,
    ExecutionMode::Live,
];

/// The eight f64 limits, in the order `CapitalPolicy::numeric_limits()` reports them.
const F64_LIMITS: [&str; 8] = [
    "experimental_capital",
    "maximum_position_size",
    "maximum_daily_loss",
    "maximum_total_loss",
    "maximum_portfolio_exposure",
    "maximum_sector_exposure",
    "minimum_liquidity_daily_volume",
    "maximum_spread_bps",
];

/// The nine parameters LIVE demands an explicit, usable value for.
const ALL_PARAMS: [&str; 9] = [
    "experimental_capital",
    "maximum_position_size",
    "maximum_daily_loss",
    "maximum_total_loss",
    "maximum_portfolio_exposure",
    "maximum_sector_exposure",
    "minimum_liquidity_daily_volume",
    "maximum_spread_bps",
    "maximum_order_frequency_per_day",
];

/// Values no risk bound can meaningfully hold.
const NON_POSITIVE: [f64; 5] = [0.0, -0.0, -1.0, f64::MIN, f64::NEG_INFINITY];
const NON_FINITE: [f64; 4] = [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
/// Values every risk bound must accept, including the extremes of f64.
const POSITIVE_FINITE: [f64; 5] = [f64::MIN_POSITIVE, 5e-324, 1e-9, 1.0, f64::MAX];

fn now() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
}

/// A complete, well-formed policy that is *not* signed for LIVE.
///
/// EUR 100 per position, EUR 500 gross, EUR 200 per sector, five orders a day,
/// EUR 10 000 of daily volume and 25 bps of spread.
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
        sector_map: HashMap::from([
            ("VWCEd_EQ".to_string(), "global-equities".to_string()),
            ("SAPd_EQ".to_string(), "software".to_string()),
            ("ASMLa_EQ".to_string(), "software".to_string()),
        ]),
        shutdown_policy: ShutdownPolicy::HoldExisting,
    }
}

/// The same policy with the owner's LIVE signature applied.
fn signed_policy() -> CapitalPolicy {
    CapitalPolicy {
        live_authorized: true,
        ..base_policy()
    }
}

/// The two safety switches, crossed with a complete or an unwritten policy.
fn policy_with(allow_leverage: bool, live_authorized: bool, complete: bool) -> CapitalPolicy {
    if complete {
        CapitalPolicy {
            allow_leverage,
            live_authorized,
            ..base_policy()
        }
    } else {
        CapitalPolicy {
            base_currency: Some("EUR".to_string()),
            allow_leverage,
            live_authorized,
            authorized_instruments: vec!["VWCEd_EQ".to_string()],
            ..CapitalPolicy::default()
        }
    }
}

fn set_limit(policy: &mut CapitalPolicy, name: &str, value: Option<f64>) {
    match name {
        "experimental_capital" => policy.experimental_capital = value,
        "maximum_position_size" => policy.maximum_position_size = value,
        "maximum_daily_loss" => policy.maximum_daily_loss = value,
        "maximum_total_loss" => policy.maximum_total_loss = value,
        "maximum_portfolio_exposure" => policy.maximum_portfolio_exposure = value,
        "maximum_sector_exposure" => policy.maximum_sector_exposure = value,
        "minimum_liquidity_daily_volume" => policy.minimum_liquidity_daily_volume = value,
        "maximum_spread_bps" => policy.maximum_spread_bps = value,
        other => panic!("'{other}' is not one of the f64 risk limits"),
    }
}

fn clear_param(policy: &mut CapitalPolicy, name: &str) {
    if name == "maximum_order_frequency_per_day" {
        policy.maximum_order_frequency_per_day = None;
    } else {
        set_limit(policy, name, None);
    }
}

fn buy(symbol: &str, quantity: f64, price: f64) -> OrderRequest {
    OrderRequest {
        client_order_id: "prop-1".to_string(),
        symbol: symbol.to_string(),
        side: Side::Buy,
        order_type: OrderType::Limit,
        quantity,
        limit_price: Some(price),
        time_validity: TimeValidity::Day,
        currency: "EUR".to_string(),
        created_at: now(),
    }
}

fn sell(symbol: &str, quantity: f64, price: f64) -> OrderRequest {
    OrderRequest {
        side: Side::Sell,
        ..buy(symbol, quantity, price)
    }
}

/// A liquid, tight-spread, base-currency quote for `symbol`.
fn quote(symbol: &str) -> MarketContext {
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

fn holding(symbol: &str, quantity: f64, market_value: f64) -> Position {
    Position {
        symbol: symbol.to_string(),
        quantity,
        average_price: 50.0,
        current_price: Some(50.0),
        market_value,
        unrealised_pnl: 0.0,
        currency: "EUR".to_string(),
    }
}

/// The next representable-ish value above `x`, computed so no float literal in
/// this file depends on how much precision the source keeps.
fn just_above(x: f64) -> f64 {
    x + x.abs() * 1e-9 + f64::MIN_POSITIVE
}

/// The value just below `x`.
fn just_below(x: f64) -> f64 {
    x - x.abs() * 1e-9
}

fn is_iso_currency(value: &str) -> bool {
    value.len() == 3 && value.chars().all(|ch| ch.is_ascii_alphabetic())
}

fn codes(decision: &RiskDecision) -> Vec<RejectionCode> {
    decision.codes()
}

// ---------------------------------------------------------------------------
// The oracle: the specification, written down independently of the engine.
// ---------------------------------------------------------------------------

/// Mode-independent well-formedness: never leveraged, and every limit that *is*
/// written down must be a positive finite number.
fn oracle_well_formed(policy: &CapitalPolicy) -> bool {
    if policy.allow_leverage {
        return false;
    }
    if let Some(currency) = policy.base_currency() {
        if !is_iso_currency(currency) {
            return false;
        }
    }
    policy
        .numeric_limits()
        .iter()
        .all(|(_, value)| value.is_none_or(|value| value.is_finite() && value > 0.0))
        && policy
            .maximum_order_frequency_per_day
            .is_none_or(|frequency| frequency > 0)
}

/// LIVE additionally requires every parameter written down, the owner signature
/// and a non-empty instrument universe.
fn oracle_live_authorized(policy: &CapitalPolicy) -> bool {
    oracle_well_formed(policy)
        && policy
            .numeric_limits()
            .iter()
            .all(|(_, value)| value.is_some())
        && policy.maximum_order_frequency_per_day.is_some()
        && policy.live_authorized
        && !policy.authorized_instruments.is_empty()
}

fn oracle_accepts(policy: &CapitalPolicy, mode: ExecutionMode) -> bool {
    match mode {
        ExecutionMode::Live => oracle_live_authorized(policy),
        ExecutionMode::Backtest | ExecutionMode::Paper => oracle_well_formed(policy),
    }
}

/// `Err` must always arrive non-empty, and must never contradict the oracle.
fn assert_matches_oracle(policy: &CapitalPolicy, mode: ExecutionMode, label: &str) {
    let engine = RiskEngine::new(policy.clone());
    let result = engine.validate_for_mode(mode);
    assert_eq!(
        result.is_ok(),
        oracle_accepts(policy, mode),
        "{label}: engine and oracle disagree in {mode} for {policy:?}"
    );
    if let Err(errors) = result {
        assert!(!errors.is_empty(), "{label}: an Err must carry reasons");
        assert!(
            errors.iter().all(|error| !error.trim().is_empty()),
            "{label}: every refusal carries text"
        );
    }
}

/// Deterministic xorshift64\*, so every combinatorial sweep below is byte-for-byte
/// reproducible across machines and runs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> usize {
        (self.next_u64() % bound) as usize
    }
}

// ---------------------------------------------------------------------------
// Clause 0 — the set of parameters the engine enforces is complete.
// ---------------------------------------------------------------------------

#[test]
fn prop_numeric_limit_manifest_is_complete() {
    let reported: Vec<&str> = base_policy()
        .numeric_limits()
        .iter()
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(
        reported, F64_LIMITS,
        "a monetary field added to CapitalPolicy must be registered in \
         numeric_limits(), or LIVE would stop requiring it"
    );
    let mut deduped = reported.clone();
    deduped.sort_unstable();
    deduped.dedup();
    assert_eq!(
        deduped.len(),
        reported.len(),
        "a limit must not be listed twice"
    );

    // Each of the nine parameters is individually reachable in a refusal, which
    // is what makes the manifest more than a lookup table.
    for name in ALL_PARAMS {
        let mut policy = signed_policy();
        clear_param(&mut policy, name);
        let errors = RiskEngine::new(policy)
            .validate_for_mode(ExecutionMode::Live)
            .expect_err("{name} must be mandatory for LIVE");
        assert!(
            errors.iter().any(|error| error.contains(name)),
            "LIVE must name {name} when it is missing, got {errors:?}"
        );
    }
}

#[test]
fn prop_default_policy_is_inert_and_refuses_live() {
    let engine = RiskEngine::new(CapitalPolicy::default());
    assert_eq!(engine.policy(), &CapitalPolicy::default());
    for mode in [ExecutionMode::Backtest, ExecutionMode::Paper] {
        assert!(
            engine.validate_for_mode(mode).is_ok(),
            "an unset policy must still allow {mode}"
        );
    }
    let errors = engine
        .validate_for_mode(ExecutionMode::Live)
        .expect_err("an unset policy must never allow LIVE");
    for name in ALL_PARAMS {
        assert!(
            errors.iter().any(|error| error.contains(name)),
            "the default policy leaves {name} unset and LIVE must say so: {errors:?}"
        );
    }
    assert!(errors.iter().any(|error| error.contains("live_authorized")));
    assert!(errors
        .iter()
        .any(|error| error.contains("authorized_instruments")));
}

// ---------------------------------------------------------------------------
// Clause 1 — LIVE refuses every unusable monetary/risk parameter.
// ---------------------------------------------------------------------------

#[test]
fn prop_live_refuses_any_missing_parameter() {
    for name in ALL_PARAMS {
        let mut policy = signed_policy();
        clear_param(&mut policy, name);
        let engine = RiskEngine::new(policy);
        let errors = engine
            .validate_for_mode(ExecutionMode::Live)
            .expect_err("LIVE must refuse a policy missing {name}");
        assert!(
            errors.iter().any(|error| error.contains(name)),
            "the refusal must name {name}, got {errors:?}"
        );
        // The same gap is tolerated off-line, which is exactly why LIVE differs.
        assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
        assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
    }
}

#[test]
fn prop_non_positive_parameters_are_refused_in_every_mode() {
    for mode in MODES {
        for name in F64_LIMITS {
            for value in NON_POSITIVE {
                let mut policy = signed_policy();
                set_limit(&mut policy, name, Some(value));
                let errors = RiskEngine::new(policy.clone())
                    .validate_for_mode(mode)
                    .expect_err("{name}={value} must be refused in {mode}");
                let named = errors.iter().filter(|error| error.contains(name)).count();
                assert!(
                    named >= 1,
                    "{mode} must name {name}={value}, got {errors:?}"
                );
                if mode != ExecutionMode::Live {
                    assert_eq!(
                        named, 1,
                        "{mode} should report one defect for {name}: {errors:?}"
                    );
                }
                assert!(!oracle_accepts(&policy, mode));
            }
        }
        // A zero order budget blocks every order, so it is not a usable limit.
        let mut policy = signed_policy();
        policy.maximum_order_frequency_per_day = Some(0);
        let errors = RiskEngine::new(policy.clone())
            .validate_for_mode(mode)
            .expect_err("frequency 0 must be refused");
        assert!(errors
            .iter()
            .any(|error| error.contains("maximum_order_frequency_per_day")));
        assert!(!oracle_accepts(&policy, mode));
    }
}

#[test]
fn prop_non_finite_parameters_are_refused_in_every_mode() {
    for mode in MODES {
        for name in F64_LIMITS {
            for value in NON_FINITE {
                let mut policy = signed_policy();
                set_limit(&mut policy, name, Some(value));
                let errors = RiskEngine::new(policy.clone())
                    .validate_for_mode(mode)
                    .expect_err("{name}={value} is not a number a bound can hold");
                assert!(
                    errors.iter().any(|error| error.contains(name)),
                    "{mode} must name {name}={value}, got {errors:?}"
                );
                assert!(!oracle_accepts(&policy, mode));
            }
        }
    }
}

#[test]
fn prop_positive_finite_parameters_are_accepted_in_every_mode() {
    // The gate is well-formedness, not plausibility. Without this witness the
    // suite could pass by refusing everything.
    for mode in MODES {
        for name in F64_LIMITS {
            for value in POSITIVE_FINITE {
                let mut policy = signed_policy();
                set_limit(&mut policy, name, Some(value));
                assert_eq!(
                    RiskEngine::new(policy.clone()).validate_for_mode(mode).ok(),
                    Some(()),
                    "{name}={value} is positive and finite, so {mode} must accept it"
                );
                assert!(oracle_accepts(&policy, mode));
            }
        }
    }
    for frequency in [1u32, 5, u32::MAX] {
        let mut policy = signed_policy();
        policy.maximum_order_frequency_per_day = Some(frequency);
        for mode in MODES {
            assert!(
                RiskEngine::new(policy.clone())
                    .validate_for_mode(mode)
                    .is_ok(),
                "frequency {frequency} is a usable limit in {mode}"
            );
        }
    }
}

#[test]
fn prop_missing_live_authorization_alone_refuses_live() {
    let engine = RiskEngine::new(base_policy());
    assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
    let errors = engine
        .validate_for_mode(ExecutionMode::Live)
        .expect_err("live_authorized defaults to false");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("live_authorized"));
    // Nothing else distinguishes the two policies, so the flag is the cause.
    let mut unsigned = signed_policy();
    unsigned.live_authorized = false;
    assert_eq!(unsigned, base_policy());
    assert!(RiskEngine::new(unsigned)
        .validate_for_mode(ExecutionMode::Live)
        .is_err());
}

#[test]
fn prop_empty_instrument_universe_refuses_live() {
    let mut policy = signed_policy();
    policy.authorized_instruments.clear();
    let errors = RiskEngine::new(policy.clone())
        .validate_for_mode(ExecutionMode::Live)
        .expect_err("LIVE needs a universe");
    assert!(errors
        .iter()
        .any(|error| error.contains("authorized_instruments")));
    assert!(
        errors
            .iter()
            .filter(|error| error.contains("authorized_instruments"))
            .count()
            == 1,
        "exactly one universe refusal: {errors:?}"
    );
    assert!(!oracle_accepts(&policy, ExecutionMode::Live));
    assert!(oracle_accepts(&policy, ExecutionMode::Paper));
    // Paper still runs, but the empty universe refuses every single order.
    let decision = RiskEngine::new(policy).evaluate_order(
        ExecutionMode::Paper,
        &buy("VWCEd_EQ", 1.0, 50.0),
        &PortfolioState::default(),
        &quote("VWCEd_EQ"),
    );
    assert_eq!(
        codes(&decision),
        vec![RejectionCode::UnauthorizedInstrument],
        "no instrument may trade when the universe is empty"
    );
}

#[test]
fn prop_blank_universe_entry_refuses_every_order_in_live() {
    let mut policy = signed_policy();
    policy.authorized_instruments = vec!["   ".to_string()];
    // A whitespace-only entry *is* present, so clause 1's emptiness test passes.
    assert!(RiskEngine::new(policy.clone())
        .validate_for_mode(ExecutionMode::Live)
        .is_ok());
    // The per-order universe check is what stops execution, in LIVE as in paper.
    for mode in MODES {
        let decision = RiskEngine::new(policy.clone()).evaluate_order(
            mode,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &quote("VWCEd_EQ"),
        );
        assert_eq!(
            codes(&decision),
            vec![RejectionCode::UnauthorizedInstrument],
            "a blank universe must refuse every instrument in {mode}"
        );
    }
}

#[test]
fn prop_malformed_base_currency_is_refused_in_every_mode() {
    for mode in MODES {
        for currency in ["EU", "EURO", "E1R", "e1r", ""] {
            let mut policy = signed_policy();
            policy.base_currency = Some(currency.to_string());
            let errors = RiskEngine::new(policy.clone())
                .validate_for_mode(mode)
                .expect_err("'{currency}' is not an ISO code");
            assert!(
                errors.iter().any(|error| error.contains("base_currency")),
                "{mode} must name base_currency, got {errors:?}"
            );
            assert!(!oracle_accepts(&policy, mode));
        }
        for currency in ["EUR", "eur", "Dkk"] {
            let mut policy = signed_policy();
            policy.base_currency = Some(currency.to_string());
            assert!(
                RiskEngine::new(policy.clone())
                    .validate_for_mode(mode)
                    .is_ok(),
                "'{currency}' is a well-formed code, so {mode} must accept it"
            );
        }
    }
    // Leaving the base currency unset is not one of clause 1's missing monetary
    // parameters: a single-currency account needs no conversion to size an order.
    let mut policy = signed_policy();
    policy.base_currency = None;
    for mode in MODES {
        assert!(
            RiskEngine::new(policy.clone())
                .validate_for_mode(mode)
                .is_ok(),
            "{mode} accepts an unset base currency"
        );
    }
    assert!(oracle_accepts(&policy, ExecutionMode::Live));
}

// ---------------------------------------------------------------------------
// Clause 2 — leverage is refused in all three modes.
// ---------------------------------------------------------------------------

#[test]
fn prop_leverage_is_refused_in_all_modes() {
    for mode in MODES {
        for live_authorized in [false, true] {
            for complete in [true, false] {
                let mut policy = policy_with(false, live_authorized, complete);
                assert!(
                    !policy.allow_leverage,
                    "the unmutated shape must be leverage-free"
                );
                assert_matches_oracle(&policy, mode, "leverage off");
                policy.allow_leverage = true;
                let errors = RiskEngine::new(policy.clone())
                    .validate_for_mode(mode)
                    .expect_err("allow_leverage = true must be refused in {mode}");
                assert!(
                    errors.iter().any(|error| error.contains("allow_leverage")),
                    "{mode} must name allow_leverage, got {errors:?}"
                );
                assert!(
                    errors.iter().any(|error| error.contains(mode.as_str())),
                    "the refusal should name the mode, got {errors:?}"
                );
                assert!(!oracle_accepts(&policy, mode));
            }
        }
    }
}

#[test]
fn prop_leverage_from_a_policy_document_is_refused_in_all_modes() {
    let policy = CapitalPolicy::from_toml(
        "base_currency = \"EUR\"\nallow_leverage = true\nlive_authorized = true\n\
         experimental_capital = 500.0\nmaximum_position_size = 100.0\n\
         maximum_daily_loss = 25.0\nmaximum_total_loss = 100.0\n\
         maximum_portfolio_exposure = 400.0\nmaximum_sector_exposure = 200.0\n\
         maximum_order_frequency_per_day = 5\nminimum_liquidity_daily_volume = 10000.0\n\
         maximum_spread_bps = 25.0\nauthorized_instruments = [\"VWCEd_EQ\"]\n",
    )
    .expect("a fully written leverage document parses");
    assert!(policy.allow_leverage);
    let engine = RiskEngine::new(policy.clone());
    for mode in MODES {
        let errors = engine
            .validate_for_mode(mode)
            .expect_err("a policy that allows leverage is unusable in {mode}");
        assert!(errors.iter().any(|error| error.contains("allow_leverage")));
    }
    assert!(!oracle_accepts(&policy, ExecutionMode::Live));

    // An omitted flag means unlevered and unauthorized, never an inferred true.
    let implicit = CapitalPolicy::from_toml("base_currency = \"EUR\"").expect("parses");
    assert!(!implicit.allow_leverage);
    assert!(!implicit.live_authorized);
    assert!(implicit.authorized_instruments.is_empty());
    assert!(RiskEngine::new(implicit.clone())
        .validate_for_mode(ExecutionMode::Backtest)
        .is_ok());
    assert!(RiskEngine::new(implicit)
        .validate_for_mode(ExecutionMode::Live)
        .is_err());
    assert!(
        CapitalPolicy::from_toml("live_authorized = \"yes\"").is_err(),
        "a boolean flag must be a boolean, never a string the loader guesses at"
    );
}

// ---------------------------------------------------------------------------
// Clauses 1 and 2 — the engine agrees with the oracle across the whole space.
// ---------------------------------------------------------------------------

struct Defect {
    label: String,
    apply: Box<dyn Fn(&mut CapitalPolicy)>,
}

const LIMIT_VALUES: [(&str, Option<f64>); 7] = [
    ("missing", None),
    ("zero", Some(0.0)),
    ("negative", Some(-3.5)),
    ("nan", Some(f64::NAN)),
    ("inf", Some(f64::INFINITY)),
    ("neg-inf", Some(f64::NEG_INFINITY)),
    ("usable", Some(250.0)),
];

fn defects() -> Vec<Defect> {
    let mut out: Vec<Defect> = Vec::new();
    for name in F64_LIMITS {
        for (tag, value) in LIMIT_VALUES {
            out.push(Defect {
                label: format!("{name}={tag}"),
                apply: Box::new(move |policy| set_limit(policy, name, value)),
            });
        }
    }
    for (tag, frequency) in [
        ("missing", None),
        ("zero", Some(0)),
        ("usable", Some(4)),
        ("max", Some(u32::MAX)),
    ] {
        let label = format!("frequency={tag}");
        out.push(Defect {
            label,
            apply: Box::new(move |policy| policy.maximum_order_frequency_per_day = frequency),
        });
    }
    out.push(Defect {
        label: "leverage".to_string(),
        apply: Box::new(|policy| policy.allow_leverage = true),
    });
    out.push(Defect {
        label: "unsigned".to_string(),
        apply: Box::new(|policy| policy.live_authorized = false),
    });
    out.push(Defect {
        label: "empty-universe".to_string(),
        apply: Box::new(|policy| policy.authorized_instruments.clear()),
    });
    out.push(Defect {
        label: "bad-currency".to_string(),
        apply: Box::new(|policy| policy.base_currency = Some("EUR".repeat(4))),
    });
    out
}

#[test]
fn prop_validate_matches_oracle_for_single_defects_and_pairs() {
    let catalogue = defects();
    assert_eq!(catalogue.len(), 64, "defect catalogue looks truncated");
    for mode in MODES {
        for defect in &catalogue {
            let mut policy = signed_policy();
            (defect.apply)(&mut policy);
            assert_matches_oracle(&policy, mode, &defect.label);
        }
        // Two defects at once: the second must not hide the first, and a
        // combination must never flip the verdict the single defects imply.
        for first in 0..catalogue.len() {
            for second in first + 1..catalogue.len() {
                let mut policy = signed_policy();
                (catalogue[first].apply)(&mut policy);
                (catalogue[second].apply)(&mut policy);
                assert_matches_oracle(
                    &policy,
                    mode,
                    &format!("{} + {}", catalogue[first].label, catalogue[second].label),
                );
            }
        }
    }
}

#[test]
fn prop_validate_matches_oracle_for_random_defect_triples() {
    let catalogue = defects();
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    for _ in 0..20_000 {
        let mut policy = signed_policy();
        for pick in 0..3 {
            let index = rng.below(catalogue.len() as u64);
            // Order matters only through last-write-wins on the same field, so
            // apply each pick against both a signed and an unsigned starting point.
            (catalogue[index].apply)(&mut policy);
            if pick == 0 {
                policy.live_authorized = true;
            }
        }
        for mode in MODES {
            assert_matches_oracle(&policy, mode, "random triple");
        }
    }
}

#[test]
fn prop_validate_matches_oracle_over_randomized_full_product() {
    let f64_pool: [Option<f64>; 8] = [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(75.0),
        Some(1.0e6),
    ];
    let usable_pool: [Option<f64>; 4] = [Some(75.0), Some(1.0e6), Some(1.0), Some(f64::MAX)];
    let freq_pool: [Option<u32>; 4] = [None, Some(0), Some(3), Some(u32::MAX)];
    let currencies: [Option<&str>; 5] = [Some("EUR"), Some("eur"), None, Some("EURO"), Some("E1R")];
    let universes: [Vec<String>; 3] = [
        Vec::new(),
        vec!["VWCEd_EQ".to_string()],
        vec!["SAPd_EQ".to_string(), "ASMLa_EQ".to_string()],
    ];
    let mut rng = Rng(0x243F_6A88_85A3_08D3);
    let mut live_ok = 0usize;
    let mut live_no = 0usize;
    for round in 0..20_000 {
        let mut policy = base_policy();
        for name in F64_LIMITS {
            // Most parameters stay usable so the sweep reaches valid LIVE
            // policies often enough to be a witness and not only a refutation.
            let pool = if rng.below(10) < 7 {
                &usable_pool[..]
            } else {
                &f64_pool[..]
            };
            let index = rng.below(pool.len() as u64);
            set_limit(&mut policy, name, pool[index]);
        }
        policy.maximum_order_frequency_per_day = freq_pool[rng.below(4)];
        policy.allow_leverage = rng.below(10) < 3;
        policy.live_authorized = rng.below(10) < 6;
        policy.authorized_instruments = universes[rng.below(3)].clone();
        policy.base_currency = currencies[rng.below(5)].map(str::to_string);
        for mode in MODES {
            assert_matches_oracle(&policy, mode, &format!("round {round}"));
        }
        if oracle_accepts(&policy, ExecutionMode::Live) {
            live_ok += 1;
        } else {
            live_no += 1;
        }
    }
    assert!(live_ok > 50, "the sweep must reach valid LIVE policies");
    assert!(
        live_no > 1_000,
        "the sweep must reach refused LIVE policies"
    );
    println!("prop_validate sweep: {live_ok} valid, {live_no} refused for LIVE");
}

#[test]
fn prop_validate_for_mode_never_panics_and_is_deterministic() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for round in 0..5_000 {
        let mut policy = signed_policy();
        for name in F64_LIMITS {
            set_limit(&mut policy, name, Some(rng.next_u64() as f64 / 1e12));
        }
        policy.allow_leverage = rng.below(4) == 0;
        policy.live_authorized = rng.below(2) == 0;
        let engine = RiskEngine::new(policy.clone());
        for mode in MODES {
            let first = engine.validate_for_mode(mode);
            let second = engine.validate_for_mode(mode);
            assert_eq!(
                first.is_ok(),
                second.is_ok(),
                "round {round}: validation of the same policy flipped in {mode}"
            );
            assert_eq!(first.err(), second.err(), "round {round}: reasons changed");
            assert_eq!(
                engine.validate_for_mode(mode).is_ok(),
                oracle_accepts(&policy, mode)
            );
        }
        assert_eq!(engine.policy(), &policy, "validation must not edit bounds");
    }
}

// ---------------------------------------------------------------------------
// Clause 3 — evaluate_order. First the witnesses that it can approve at all.
// ---------------------------------------------------------------------------

#[test]
fn prop_clean_request_is_approved_in_every_mode() {
    let engine = RiskEngine::new(signed_policy());
    for mode in MODES {
        let decision = engine.evaluate_order(
            mode,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &quote("VWCEd_EQ"),
        );
        assert_eq!(
            decision,
            RiskDecision::Approved,
            "{mode} baseline must approve"
        );
    }
    // An unsigned policy still approves off-line, and refuses LIVE.
    let paper = RiskEngine::new(base_policy());
    assert!(paper
        .evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", 1.0, 50.0),
            &PortfolioState::default(),
            &quote("VWCEd_EQ")
        )
        .is_approved());
}

#[test]
fn prop_live_execution_is_refused_for_every_policy_defect() {
    let order = buy("VWCEd_EQ", 1.0, 50.0);
    let state = PortfolioState::default();
    let ctx = quote("VWCEd_EQ");
    let mut cases: Vec<(String, CapitalPolicy, bool)> = Vec::new();
    for name in ALL_PARAMS {
        let mut policy = signed_policy();
        clear_param(&mut policy, name);
        cases.push((format!("{name} missing"), policy, true));
    }
    for name in F64_LIMITS {
        for value in NON_POSITIVE.into_iter().chain(NON_FINITE) {
            let mut policy = signed_policy();
            set_limit(&mut policy, name, Some(value));
            cases.push((format!("{name}={value}"), policy, false));
        }
    }
    for value in [Some(0u32), None] {
        let mut policy = signed_policy();
        policy.maximum_order_frequency_per_day = value;
        cases.push((format!("frequency={value:?}"), policy, value.is_none()));
    }
    let mut policy = signed_policy();
    policy.allow_leverage = true;
    cases.push(("leverage".to_string(), policy, false));
    let mut policy = signed_policy();
    policy.authorized_instruments.clear();
    cases.push(("empty universe".to_string(), policy, false));
    let mut policy = signed_policy();
    policy.base_currency = Some("EURO".to_string());
    cases.push(("bad currency".to_string(), policy, false));

    assert!(cases.len() > 80, "expected a wide defect catalogue");
    for (label, policy, paper_may_run) in cases {
        let engine = RiskEngine::new(policy.clone());
        let decision = engine.evaluate_order(ExecutionMode::Live, &order, &state, &ctx);
        assert!(
            !decision.is_approved(),
            "LIVE must execute nothing while {label}: {decision:?}"
        );
        assert!(
            decision.codes().contains(&RejectionCode::ModeNotAuthorized),
            "{label} must be reported as a mode refusal in LIVE: {:?}",
            decision.codes()
        );
        let paper = engine.evaluate_order(ExecutionMode::Paper, &order, &state, &ctx);
        assert_eq!(
            paper.is_approved(),
            paper_may_run,
            "{label} should {} be runnable off-line: {paper:?}",
            if paper_may_run { "still" } else { "not" }
        );
    }
}

// ---------------------------------------------------------------------------
// Clause 3 — the exhaustive "never approves" product over every bound.
// ---------------------------------------------------------------------------

/// Eleven independent ways to breach a bound, one bit each.
const DEFECT_NAMES: [&str; 11] = [
    "storage_unavailable",
    "total_loss_breached",
    "daily_loss_breached",
    "shutdown_active",
    "unauthorized_instrument",
    "order_frequency_limit",
    "liquidity_below_minimum",
    "spread_above_maximum",
    "position_size_limit",
    "portfolio_exposure_limit",
    "sector_exposure_limit",
];

fn scenario(combo: u32) -> (OrderRequest, PortfolioState, MarketContext) {
    let defect = |bit: u32| combo & (1 << bit) != 0;
    let mut state = PortfolioState {
        mybook_durable_available: !defect(0),
        total_loss_breached: defect(1),
        daily_loss_breached: defect(2),
        shutdown_active: defect(3),
        orders_today: if defect(5) { 5 } else { 2 },
        ..PortfolioState::default()
    };
    if defect(9) {
        state.positions.push(holding("SAPd_EQ", 9.6, 480.0));
    }
    if defect(10) {
        state.positions.push(holding("ASMLa_EQ", 3.2, 160.0));
    }
    let symbol = if defect(4) {
        "TSLA_EQ"
    } else if defect(10) {
        "SAPd_EQ"
    } else {
        "VWCEd_EQ"
    };
    let (quantity, price) = if defect(8) { (2.4, 50.0) } else { (1.0, 50.0) };
    let ctx = MarketContext {
        daily_volume: if defect(6) { 100.0 } else { 1_000_000.0 },
        spread_bps: Some(if defect(7) { 900.0 } else { 8.0 }),
        ..quote(symbol)
    };
    (buy(symbol, quantity, price), state, ctx)
}

#[test]
fn prop_no_breached_bound_ever_approves_in_any_mode() {
    let engine = RiskEngine::new(signed_policy());
    let mut approvals = 0usize;
    let mut refusals = 0usize;
    for combo in 0u32..(1 << DEFECT_NAMES.len() as u32) {
        let (order, state, ctx) = scenario(combo);
        for mode in MODES {
            let decision = engine.evaluate_order(mode, &order, &state, &ctx);
            let breached = combo != 0;
            assert_eq!(
                decision.is_approved(),
                !breached,
                "combo {combo:011b} in {mode} must {}",
                if breached {
                    "be refused"
                } else {
                    "be approved"
                }
            );
            if breached {
                refusals += 1;
            } else {
                approvals += 1;
            }
        }
    }
    assert_eq!(
        (approvals, refusals),
        (3, 3 * ((1 << DEFECT_NAMES.len() as u32) - 1) as usize),
        "the product must cover every combination of the eleven bounds"
    );
}

#[test]
fn prop_each_breached_bound_reports_its_own_code() {
    // A rejection that arrives for the wrong reason proves nothing, so each
    // defect is fired alone and must name itself.
    let expected = [
        RejectionCode::StorageUnavailable,
        RejectionCode::TotalLossBreached,
        RejectionCode::DailyLossBreached,
        RejectionCode::ShutdownActive,
        RejectionCode::UnauthorizedInstrument,
        RejectionCode::OrderFrequencyLimit,
        RejectionCode::LiquidityBelowMinimum,
        RejectionCode::SpreadAboveMaximum,
        RejectionCode::PositionSizeLimit,
        RejectionCode::PortfolioExposureLimit,
        RejectionCode::SectorExposureLimit,
    ];
    let engine = RiskEngine::new(signed_policy());
    for (bit, code) in expected.iter().enumerate() {
        let (order, state, ctx) = scenario(1 << bit);
        for mode in MODES {
            let decision = engine.evaluate_order(mode, &order, &state, &ctx);
            assert!(!decision.is_approved(), "{code} must halt {mode}");
            assert!(
                decision.codes().contains(code),
                "bit {bit} ({}) must report {code}, got {:?}",
                DEFECT_NAMES[bit],
                decision.codes()
            );
        }
    }
}

#[test]
fn prop_durable_storage_disconnect_never_approves() {
    let engine = RiskEngine::new(signed_policy());
    for available in [false, true] {
        for quantity in [0.2, 1.0, 2.0] {
            for orders_today in [0u32, 5] {
                let state = PortfolioState {
                    mybook_durable_available: available,
                    orders_today,
                    ..PortfolioState::default()
                };
                for mode in MODES {
                    let decision = engine.evaluate_order(
                        mode,
                        &buy("VWCEd_EQ", quantity, 50.0),
                        &state,
                        &quote("VWCEd_EQ"),
                    );
                    assert_eq!(
                        decision.is_approved(),
                        available && orders_today < 5,
                        "mybook_durable_available={available} orders_today={orders_today} {mode}"
                    );
                    if !available {
                        assert!(decision
                            .codes()
                            .contains(&RejectionCode::StorageUnavailable));
                    }
                }
            }
        }
    }
}

#[test]
fn prop_loss_and_shutdown_flags_never_approve() {
    let engine = RiskEngine::new(signed_policy());
    for flags in 0u32..8 {
        let state = PortfolioState {
            total_loss_breached: flags & 1 != 0,
            daily_loss_breached: flags & 2 != 0,
            shutdown_active: flags & 4 != 0,
            ..PortfolioState::default()
        };
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &state,
                &quote("VWCEd_EQ"),
            );
            assert_eq!(
                decision.is_approved(),
                flags == 0,
                "flags {flags:03b} must halt {mode}: {decision:?}"
            );
            if flags & 1 != 0 {
                assert!(decision.codes().contains(&RejectionCode::TotalLossBreached));
            }
            if flags & 2 != 0 {
                assert!(decision.codes().contains(&RejectionCode::DailyLossBreached));
            }
            if flags & 4 != 0 {
                assert!(decision.codes().contains(&RejectionCode::ShutdownActive));
            }
        }
    }
}

#[test]
fn prop_unauthorized_instrument_never_approves() {
    let engine = RiskEngine::new(signed_policy());
    let unauthorized = [
        "TSLA_EQ",
        "tsla_eq",
        "NVDA_EQ",
        "",
        "  ",
        "VWCEd",
        "VWCEd_EQx",
        "SAPd",
        "ASMLa",
    ];
    for symbol in unauthorized {
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy(symbol, 1.0, 50.0),
                &PortfolioState::default(),
                &quote(symbol),
            );
            assert!(
                !decision.is_approved(),
                "'{symbol}' is outside the universe, so {mode} must refuse"
            );
            assert!(
                decision
                    .codes()
                    .contains(&RejectionCode::UnauthorizedInstrument),
                "'{symbol}' must be refused as unauthorized in {mode}: {:?}",
                decision.codes()
            );
        }
    }
    // The universe itself is matched case- and whitespace-insensitively, so the
    // refusals above are about membership and not about spelling.
    for (symbol, authorized) in [
        ("VWCEd_EQ", true),
        ("vwcEd_eq", true),
        (" VWCEd_EQ ", true),
        ("SAPd_EQ", true),
        ("ASMLa_EQ", true),
        ("Novo-B_EQ", false),
    ] {
        assert_eq!(
            engine.policy().is_authorized_instrument(symbol),
            authorized,
            "universe membership for '{symbol}'"
        );
        let decision = engine.evaluate_order(
            ExecutionMode::Paper,
            &buy(symbol, 1.0, 50.0),
            &PortfolioState::default(),
            &quote(symbol),
        );
        assert_eq!(decision.is_approved(), authorized, "'{symbol}' approval");
    }
}

// ---------------------------------------------------------------------------
// Clause 3 — the boundaries themselves.
// ---------------------------------------------------------------------------

#[test]
fn prop_position_size_boundary_is_exact() {
    let engine = RiskEngine::new(signed_policy());
    let maximum = engine.policy().maximum_position_size.expect("100");
    let mut grid: Vec<(f64, f64)> = Vec::new();
    for quantity in [0.2, 0.4, 1.0, 2.0, 2.5, 3.0, 4.0] {
        for price in [10.0, 25.0, 50.0] {
            grid.push((quantity, price));
        }
    }
    grid.push((2.0, 50.0));
    grid.push((4.0, 25.0));
    for (quantity, price) in grid {
        let notional = quantity * price;
        let order = buy("VWCEd_EQ", quantity, price);
        for mode in MODES {
            let decision =
                engine.evaluate_order(mode, &order, &PortfolioState::default(), &quote("VWCEd_EQ"));
            assert_eq!(
                decision.is_approved(),
                notional <= maximum,
                "notional {notional} against a {maximum} ceiling in {mode}"
            );
            assert_eq!(
                decision.codes().contains(&RejectionCode::PositionSizeLimit),
                notional > maximum,
                "notional {notional} must {}",
                if notional > maximum {
                    "report PositionSizeLimit"
                } else {
                    "clear the position ceiling"
                }
            );
        }
    }
    // Exactly on the ceiling is inside it; one ulp above is outside.
    for (quantity, price, approved) in [
        (2.0, 50.0, true),
        (4.0, 25.0, true),
        (1.0, 100.0, true),
        (2.0, just_above(50.0), false),
        (just_above(2.0), 50.0, false),
    ] {
        let decision = engine.evaluate_order(
            ExecutionMode::Paper,
            &buy("VWCEd_EQ", quantity, price),
            &PortfolioState::default(),
            &quote("VWCEd_EQ"),
        );
        assert_eq!(
            decision.is_approved(),
            approved,
            "boundary {quantity}x{price}"
        );
    }
}

#[test]
fn prop_portfolio_exposure_boundary_is_exact() {
    let engine = RiskEngine::new(signed_policy());
    let maximum = engine.policy().maximum_portfolio_exposure.expect("500");
    for held in [0.0, 100.0, 400.0, 450.0, 460.0, 500.0, 900.0] {
        for notional in [10.0, 50.0] {
            let state = PortfolioState {
                positions: vec![holding("ASMLa_EQ", notional, held)],
                ..PortfolioState::default()
            };
            for mode in MODES {
                let decision = engine.evaluate_order(
                    mode,
                    &buy("VWCEd_EQ", notional / 50.0, 50.0),
                    &state,
                    &quote("VWCEd_EQ"),
                );
                let projected = state.gross_exposure() + notional;
                assert_eq!(
                    decision.is_approved(),
                    projected <= maximum,
                    "held {held} + {notional} = {projected} against {maximum} in {mode}"
                );
                assert_eq!(
                    decision
                        .codes()
                        .contains(&RejectionCode::PortfolioExposureLimit),
                    projected > maximum,
                    "projected exposure {projected} must {}",
                    if projected > maximum {
                        "report PortfolioExposureLimit"
                    } else {
                        "clear the exposure ceiling"
                    }
                );
            }
        }
    }
}

#[test]
fn prop_sector_exposure_boundary_is_exact_and_per_sector() {
    let engine = RiskEngine::new(signed_policy());
    let maximum = engine.policy().maximum_sector_exposure.expect("200");
    assert_eq!(engine.policy().sector_of("ASMLa_EQ"), Some("software"));
    assert_eq!(engine.policy().sector_of("SAPd_EQ"), Some("software"));
    assert_eq!(
        engine.policy().sector_of("VWCEd_EQ"),
        Some("global-equities")
    );
    for held in [0.0, 50.0, 100.0, 150.0, 155.0, 200.0] {
        for notional in [10.0, 25.0, 50.0] {
            let state = PortfolioState {
                positions: vec![holding("ASMLa_EQ", notional, held)],
                ..PortfolioState::default()
            };
            for mode in MODES {
                // SAPd_EQ shares the software sector with ASMLa_EQ.
                let decision = engine.evaluate_order(
                    mode,
                    &buy("SAPd_EQ", notional / 50.0, 50.0),
                    &state,
                    &quote("SAPd_EQ"),
                );
                let projected = held + notional;
                assert_eq!(
                    decision.is_approved(),
                    projected <= maximum,
                    "software {held} + {notional} = {projected} against {maximum} in {mode}"
                );
                assert_eq!(
                    decision
                        .codes()
                        .contains(&RejectionCode::SectorExposureLimit),
                    projected > maximum,
                    "projected sector exposure {projected} must {}",
                    if projected > maximum {
                        "report SectorExposureLimit"
                    } else {
                        "clear the sector ceiling"
                    }
                );
            }
            // An instrument in another sector is not charged against this one.
            let decision = engine.evaluate_order(
                ExecutionMode::Paper,
                &buy("VWCEd_EQ", notional / 50.0, 50.0),
                &state,
                &quote("VWCEd_EQ"),
            );
            assert!(
                decision.is_approved(),
                "global-equities exposure is untouched by {held} of software: {decision:?}"
            );
        }
    }
    // No sector mapping means no sector ceiling can be evaluated, which is the
    // documented exemption, not a hole in the other bounds.
    let mut unmapped = signed_policy();
    unmapped.sector_map.clear();
    let unmapped_engine = RiskEngine::new(unmapped);
    let state = PortfolioState {
        positions: vec![holding("ASMLa_EQ", 6.0, 300.0)],
        ..PortfolioState::default()
    };
    let decision = unmapped_engine.evaluate_order(
        ExecutionMode::Paper,
        &buy("SAPd_EQ", 1.0, 50.0),
        &state,
        &quote("SAPd_EQ"),
    );
    assert!(
        decision.is_approved(),
        "an unmapped instrument is exempt from the sector limit: {decision:?}"
    );
    // Still exempt when the map is keyed with different casing or padding.
    let mut remapped = signed_policy();
    remapped.sector_map = HashMap::from([(" asmla_eq ".to_string(), "software".to_string())]);
    let decision = RiskEngine::new(remapped).evaluate_order(
        ExecutionMode::Paper,
        &buy("SAPd_EQ", 1.0, 50.0),
        &state,
        &quote("SAPd_EQ"),
    );
    assert!(
        decision.is_approved(),
        "SAPd_EQ itself is unmapped, so its purchase stays exempt: {decision:?}"
    );
}

#[test]
fn prop_order_frequency_boundary_is_inclusive() {
    let engine = RiskEngine::new(signed_policy());
    let limit = engine.policy().maximum_order_frequency_per_day.expect("5");
    for orders_today in 0u32..limit + 4 {
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &PortfolioState {
                    orders_today,
                    ..PortfolioState::default()
                },
                &quote("VWCEd_EQ"),
            );
            assert_eq!(
                decision.is_approved(),
                orders_today < limit,
                "orders_today={orders_today} against a limit of {limit} in {mode}"
            );
            if orders_today >= limit {
                assert!(decision
                    .codes()
                    .contains(&RejectionCode::OrderFrequencyLimit));
            }
        }
    }
}

#[test]
fn prop_minimum_liquidity_boundary_is_exact() {
    let engine = RiskEngine::new(signed_policy());
    let minimum = engine
        .policy()
        .minimum_liquidity_daily_volume
        .expect("10000");
    let mut volumes: Vec<f64> = vec![
        0.0,
        1.0,
        just_below(minimum),
        minimum,
        just_above(minimum),
        1.0e12,
        -1.0,
        f64::MIN,
    ];
    volumes.extend(NON_FINITE);
    for daily_volume in volumes {
        let ctx = MarketContext {
            daily_volume,
            ..quote("VWCEd_EQ")
        };
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &PortfolioState::default(),
                &ctx,
            );
            let within = daily_volume.is_finite() && daily_volume >= minimum;
            assert_eq!(
                decision.is_approved(),
                within,
                "daily volume {daily_volume} against a floor of {minimum} in {mode}"
            );
            if !within {
                assert!(decision
                    .codes()
                    .contains(&RejectionCode::LiquidityBelowMinimum));
            }
        }
    }
}

#[test]
fn prop_maximum_spread_boundary_is_exact_and_unknown_spread_is_risk() {
    let engine = RiskEngine::new(signed_policy());
    let maximum = engine.policy().maximum_spread_bps.expect("25");
    let mut spreads: Vec<Option<f64>> = vec![
        None,
        Some(0.0),
        Some(8.0),
        Some(just_below(maximum)),
        Some(maximum),
        Some(just_above(maximum)),
        Some(900.0),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(f64::NAN),
    ];
    spreads.push(Some(-f64::NAN));
    for spread in spreads {
        let ctx = MarketContext {
            spread_bps: spread,
            ..quote("VWCEd_EQ")
        };
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &PortfolioState::default(),
                &ctx,
            );
            // A spread that is missing, unreadable or above the ceiling cannot
            // be certified as cheap enough, so it is risk rather than a pass.
            let within = matches!(spread, Some(spread) if spread.is_finite() && spread <= maximum);
            assert_eq!(
                decision.is_approved(),
                within,
                "spread {spread:?} against a {maximum} bps ceiling in {mode}"
            );
            if !within {
                assert!(decision
                    .codes()
                    .contains(&RejectionCode::SpreadAboveMaximum));
            }
        }
    }
}

#[test]
fn prop_sell_beyond_holdings_never_approves() {
    let engine = RiskEngine::new(signed_policy());
    for held in [0.0, 0.5, 1.0, 2.0, 3.0] {
        for quantity in [0.5, 1.0, 2.0, 2.5] {
            let state = PortfolioState {
                positions: vec![holding("VWCEd_EQ", held, held * 50.0)],
                ..PortfolioState::default()
            };
            for mode in MODES {
                let decision = engine.evaluate_order(
                    mode,
                    &sell("VWCEd_EQ", quantity, 50.0),
                    &state,
                    &quote("VWCEd_EQ"),
                );
                assert_eq!(
                    decision.is_approved(),
                    quantity <= held,
                    "selling {quantity} while holding {held} in {mode}"
                );
                if quantity > held {
                    assert!(decision.codes().contains(&RejectionCode::LongOnlyViolation));
                }
            }
        }
    }
    // No position at all means no sale is possible.
    for mode in MODES {
        let decision = engine.evaluate_order(
            mode,
            &sell("VWCEd_EQ", 0.5, 50.0),
            &PortfolioState::default(),
            &quote("VWCEd_EQ"),
        );
        assert!(
            decision.codes().contains(&RejectionCode::LongOnlyViolation),
            "{mode} may not open a short position"
        );
    }
}

// ---------------------------------------------------------------------------
// Clause 3 — NaN and infinity can never buy an approval.
// ---------------------------------------------------------------------------

#[test]
fn prop_non_finite_order_or_market_data_never_approves() {
    let engine = RiskEngine::new(signed_policy());
    let mut poisoned = 0usize;

    // A spread of 0 bps is a perfect quote, not a breach, so the spread field is
    // only poisoned with values that are not numbers at all. The exact ceiling
    // and its equality case are pinned by prop_maximum_spread_boundary_is_exact.
    for spread in NON_FINITE {
        for mode in MODES {
            let ctx = MarketContext {
                spread_bps: Some(spread),
                ..quote("VWCEd_EQ")
            };
            let decision = engine.evaluate_order(
                mode,
                &buy("VWCEd_EQ", 1.0, 50.0),
                &PortfolioState::default(),
                &ctx,
            );
            assert!(
                !decision.is_approved(),
                "spread_bps={spread} must never buy an approval in {mode}: {decision:?}"
            );
            poisoned += 1;
        }
    }

    let unusable: Vec<f64> = NON_FINITE.into_iter().chain(NON_POSITIVE).collect();
    for value in unusable {
        for mode in MODES {
            // Poisoned ticket fields.
            for order in [
                buy("VWCEd_EQ", value, 50.0),
                buy("VWCEd_EQ", 1.0, value),
                sell("VWCEd_EQ", value, 50.0),
                sell("VWCEd_EQ", 1.0, value),
            ] {
                let decision = engine.evaluate_order(
                    mode,
                    &order,
                    &PortfolioState::default(),
                    &quote("VWCEd_EQ"),
                );
                assert!(
                    !decision.is_approved(),
                    "order field {value} in a {} must never approve in {mode}: {decision:?}",
                    order.side
                );
                assert!(decision.codes().contains(&RejectionCode::InvalidOrder));
                poisoned += 1;
            }
            // Poisoned market data.
            let dkk_order = OrderRequest {
                currency: "DKK".to_string(),
                ..buy("VWCEd_EQ", 1.0, 50.0)
            };
            for (label, order, ctx) in [
                (
                    "daily_volume",
                    buy("VWCEd_EQ", 1.0, 50.0),
                    MarketContext {
                        daily_volume: value,
                        ..quote("VWCEd_EQ")
                    },
                ),
                (
                    "fx_rate_to_base",
                    dkk_order.clone(),
                    MarketContext {
                        currency: "DKK".to_string(),
                        fx_rate_to_base: Some(value),
                        ..quote("VWCEd_EQ")
                    },
                ),
            ] {
                let decision =
                    engine.evaluate_order(mode, &order, &PortfolioState::default(), &ctx);
                assert!(
                    !decision.is_approved(),
                    "{label}={value} must never buy an approval in {mode}: {decision:?}"
                );
                poisoned += 1;
            }
        }
    }
    assert!(
        poisoned > 100,
        "the poison sweep should be wide, saw {poisoned}"
    );
}

#[test]
fn prop_non_finite_book_data_never_approves() {
    // A corrupt book is the dangerous case: an arithmetic comparison against NaN
    // is false, so a naive ceiling test reports "inside the limit".
    let engine = RiskEngine::new(signed_policy());
    let mut checked = 0usize;
    for value in NON_FINITE {
        for mode in MODES {
            for (held_symbol, quantity, market_value) in [
                ("ASMLa_EQ", value, 100.0),
                ("ASMLa_EQ", 2.0, value),
                ("ASMLa_EQ", value, value),
                ("VWCEd_EQ", value, 100.0),
                ("VWCEd_EQ", 2.0, value),
            ] {
                let state = PortfolioState {
                    positions: vec![holding(held_symbol, quantity, market_value)],
                    ..PortfolioState::default()
                };
                for order in [
                    buy("VWCEd_EQ", 1.0, 50.0),
                    sell("VWCEd_EQ", 1.0, 50.0),
                    buy("SAPd_EQ", 1.0, 50.0),
                ] {
                    let decision = engine.evaluate_order(
                        mode,
                        &order,
                        &state,
                        &MarketContext {
                            symbol: order.symbol.clone(),
                            ..quote(&order.symbol)
                        },
                    );
                    assert!(
                        !decision.is_approved(),
                        "book data quantity {quantity} / market value {market_value} on \
                         {held_symbol} must never approve a {} of {} in {mode}: {decision:?}",
                        order.side,
                        order.symbol
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(
        checked > 100,
        "the book sweep should be wide, saw {checked}"
    );
}

#[test]
fn prop_untrusted_book_data_is_reported_as_an_exposure_or_long_only_refusal() {
    let engine = RiskEngine::new(signed_policy());
    for (held_symbol, quantity, market_value, order_symbol) in [
        ("ASMLa_EQ", 2.0, f64::NAN, "VWCEd_EQ"),
        ("ASMLa_EQ", f64::NAN, 100.0, "VWCEd_EQ"),
        ("ASMLa_EQ", 2.0, f64::INFINITY, "SAPd_EQ"),
    ] {
        for mode in MODES {
            let decision = engine.evaluate_order(
                mode,
                &buy(order_symbol, 1.0, 50.0),
                &PortfolioState {
                    positions: vec![holding(held_symbol, quantity, market_value)],
                    ..PortfolioState::default()
                },
                &quote(order_symbol),
            );
            assert!(
                decision
                    .codes()
                    .contains(&RejectionCode::PortfolioExposureLimit),
                "quantity {quantity} / market value {market_value} on {held_symbol} must be \
                 refused as unverifiable exposure in {mode}: {:?}",
                decision.codes()
            );
        }
    }
    // A sale against a book whose holdings are not a number cannot be proven
    // covered, so it is refused as a long-only violation rather than waved through.
    for mode in MODES {
        for held in [f64::NAN, f64::INFINITY] {
            let decision = engine.evaluate_order(
                mode,
                &sell("VWCEd_EQ", 1.0, 50.0),
                &PortfolioState {
                    positions: vec![holding("VWCEd_EQ", held, held * 50.0)],
                    ..PortfolioState::default()
                },
                &quote("VWCEd_EQ"),
            );
            assert!(
                decision.codes().contains(&RejectionCode::LongOnlyViolation),
                "held {held} cannot cover a sale in {mode}: {:?}",
                decision.codes()
            );
        }
    }
}

#[test]
fn prop_unconvertible_notional_never_approves() {
    let engine = RiskEngine::new(signed_policy());
    for fx_rate in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ] {
        let ctx = MarketContext {
            currency: "DKK".to_string(),
            fx_rate_to_base: fx_rate,
            ..quote("VWCEd_EQ")
        };
        let order = OrderRequest {
            currency: "DKK".to_string(),
            ..buy("VWCEd_EQ", 2.0, 50.0)
        };
        for mode in MODES {
            let decision = engine.evaluate_order(mode, &order, &PortfolioState::default(), &ctx);
            assert!(
                !decision.is_approved(),
                "no usable rate {fx_rate:?} means no sizeable order in {mode}"
            );
            assert_eq!(
                decision.codes(),
                vec![RejectionCode::FxRateUnavailable],
                "the FX gap is the only reason, and it must not be hidden: {fx_rate:?}"
            );
        }
    }
    // A rate that inflates the order past the ceiling is still caught.
    let ctx = MarketContext {
        currency: "DKK".to_string(),
        fx_rate_to_base: Some(1.2),
        ..quote("VWCEd_EQ")
    };
    let order = OrderRequest {
        currency: "DKK".to_string(),
        ..buy("VWCEd_EQ", 2.4, 50.0)
    };
    for mode in MODES {
        let decision = engine.evaluate_order(mode, &order, &PortfolioState::default(), &ctx);
        assert_eq!(
            decision.codes(),
            vec![RejectionCode::PositionSizeLimit],
            "120 DKK at 1.2 must not be mistaken for 120 EUR-sized risk in {mode}"
        );
    }
}

#[test]
fn prop_structurally_invalid_orders_never_approve() {
    let engine = RiskEngine::new(signed_policy());
    let cases: Vec<(&str, OrderRequest)> = vec![
        ("zero quantity", buy("VWCEd_EQ", 0.0, 50.0)),
        ("negative quantity", buy("VWCEd_EQ", -1.0, 50.0)),
        ("nan quantity", buy("VWCEd_EQ", f64::NAN, 50.0)),
        ("infinite quantity", buy("VWCEd_EQ", f64::INFINITY, 50.0)),
        ("zero price", buy("VWCEd_EQ", 1.0, 0.0)),
        ("negative price", buy("VWCEd_EQ", 1.0, -50.0)),
        ("nan price", buy("VWCEd_EQ", 1.0, f64::NAN)),
        ("infinite price", buy("VWCEd_EQ", 1.0, f64::INFINITY)),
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
        ("blank ticker", buy("   ", 1.0, 50.0)),
        ("blank client id", {
            let mut order = buy("VWCEd_EQ", 1.0, 50.0);
            order.client_order_id = "  ".to_string();
            order
        }),
        ("four letter currency", {
            let mut order = buy("VWCEd_EQ", 1.0, 50.0);
            order.currency = "EURO".to_string();
            order
        }),
    ];
    for (label, order) in cases {
        let ctx_symbol = if order.symbol.trim().is_empty() {
            "VWCEd_EQ"
        } else {
            &order.symbol
        };
        let ctx = MarketContext {
            symbol: ctx_symbol.to_string(),
            ..quote(ctx_symbol)
        };
        for mode in MODES {
            let decision = engine.evaluate_order(mode, &order, &PortfolioState::default(), &ctx);
            assert!(
                !decision.is_approved(),
                "{label} must not be approved in {mode}: {decision:?}"
            );
            assert!(
                decision.codes().contains(&RejectionCode::InvalidOrder),
                "{label} must be refused as invalid in {mode}, got {:?}",
                decision.codes()
            );
        }
    }
    // "mismatched context" above is really a context problem: prove it fires on
    // the symbol disagreement and not on ticket structure.
    let decision = engine.evaluate_order(
        ExecutionMode::Paper,
        &buy("SAPd_EQ", 1.0, 50.0),
        &PortfolioState::default(),
        &quote("VWCEd_EQ"),
    );
    assert_eq!(
        decision.codes(),
        vec![RejectionCode::InvalidOrder],
        "a quote for another instrument cannot price this order"
    );
}

// ---------------------------------------------------------------------------
// The bounds are immutable, and the verdict is a pure function of its inputs.
// ---------------------------------------------------------------------------

#[test]
fn prop_bounds_are_immutable_once_the_engine_is_built() {
    let owned = signed_policy();
    let engine = RiskEngine::new(owned.clone());
    let frozen = engine.policy().clone();

    // Loosening the owner's copy afterwards must not move what the engine holds.
    let mut loosened = owned.clone();
    loosened.maximum_position_size = Some(f64::MAX);
    loosened.maximum_portfolio_exposure = Some(f64::MAX);
    loosened.maximum_order_frequency_per_day = Some(u32::MAX);
    loosened.allow_leverage = true;
    loosened.authorized_instruments.push("TSLA_EQ".to_string());
    assert_ne!(loosened, owned, "the copy really was loosened");

    assert_eq!(engine.policy(), &owned, "RiskEngine::new takes the policy");
    assert_eq!(*engine.policy(), frozen);
    assert_eq!(
        engine.policy().maximum_position_size,
        Some(100.0),
        "the ceiling the engine enforces is the one it was handed"
    );

    let oversized = buy("VWCEd_EQ", 3.0, 50.0);
    let decision = engine.evaluate_order(
        ExecutionMode::Paper,
        &oversized,
        &PortfolioState::default(),
        &quote("VWCEd_EQ"),
    );
    assert_eq!(
        decision.codes(),
        vec![RejectionCode::PositionSizeLimit],
        "evaluating must not read the loosened copy, and must not relax itself"
    );
    assert_eq!(
        engine.policy(),
        &frozen,
        "evaluation left the bounds untouched"
    );
    assert_eq!(
        owned,
        signed_policy(),
        "the caller's policy was not mutated"
    );
}

#[test]
fn prop_decision_is_a_pure_function_of_its_inputs() {
    let policy = signed_policy();
    let engine = RiskEngine::new(policy.clone());
    let mut rng = Rng(0x1319_8A2E_0370_7344);
    let mut approved = 0usize;
    let mut refused = 0usize;
    for case in 0..3_000 {
        let combo = if case % 3 == 0 {
            rng.below(1 << DEFECT_NAMES.len() as u32) as u32
        } else {
            rng.below(64) as u32
        };
        let (order, state, ctx) = scenario(combo);
        let quantity = order.quantity * (1.0 + (case % 5) as f64 * 0.1);
        let order = OrderRequest { quantity, ..order };
        let mode = MODES[rng.below(3)];
        let first = engine.evaluate_order(mode, &order, &state, &ctx);
        let second = engine.evaluate_order(mode, &order, &state, &ctx);
        assert_eq!(
            first, second,
            "combo {combo:011b} in {mode} returned two different verdicts"
        );
        assert_eq!(
            format!("{first:?}"),
            format!("{second:?}"),
            "refusal text must be stable for the journal"
        );
        // A second engine over the same policy reaches the same verdict: the
        // engine carries no hidden counters, clocks or caches.
        let twin = RiskEngine::new(policy.clone());
        assert_eq!(
            twin.evaluate_order(mode, &order, &state, &ctx),
            first,
            "the engine must not accumulate state between orders"
        );
        if first.is_approved() {
            approved += 1;
        } else {
            refused += 1;
        }
    }
    assert!(
        approved > 0,
        "the sweep must reach approvals, not only refusals"
    );
    assert!(refused > 1_000, "the sweep must reach refusals");
    println!("prop_purity sweep: {approved} approved, {refused} refused");
}

#[test]
fn prop_all_firing_rules_are_reported_unless_the_size_check_is_unreachable() {
    // Rules that fire before the notional is known are always reported together.
    let engine = RiskEngine::new(signed_policy());
    let state = PortfolioState {
        mybook_durable_available: false,
        total_loss_breached: true,
        daily_loss_breached: true,
        shutdown_active: true,
        orders_today: 9,
        ..PortfolioState::default()
    };
    let ctx = MarketContext {
        daily_volume: 1.0,
        spread_bps: Some(900.0),
        ..quote("TSLA_EQ")
    };
    let decision = engine.evaluate_order(
        ExecutionMode::Paper,
        &buy("TSLA_EQ", 10.0, 100.0),
        &state,
        &ctx,
    );
    assert_eq!(
        decision.codes(),
        vec![
            RejectionCode::UnauthorizedInstrument,
            RejectionCode::StorageUnavailable,
            RejectionCode::TotalLossBreached,
            RejectionCode::DailyLossBreached,
            RejectionCode::ShutdownActive,
            RejectionCode::OrderFrequencyLimit,
            RejectionCode::LiquidityBelowMinimum,
            RejectionCode::SpreadAboveMaximum,
            RejectionCode::PositionSizeLimit,
            RejectionCode::PortfolioExposureLimit,
        ],
        "every bound that fired must appear, in a stable order"
    );
    assert_eq!(
        decision.rejections().len(),
        decision.codes().len(),
        "one reason per code, and each carries its detail"
    );
    assert!(decision
        .rejections()
        .iter()
        .all(|reason| !reason.detail.is_empty()));
    assert_eq!(
        RiskDecision::from_reasons(Vec::new()),
        RiskDecision::Approved,
        "an empty reason list is the only Approved"
    );
    assert!(
        !RiskDecision::from_reasons(vec![decision.rejections()[0].clone()]).is_approved(),
        "one reason is enough to refuse"
    );
}

#[test]
fn prop_an_unusable_order_size_short_circuits_only_the_size_rules() {
    // When the notional cannot be computed the engine returns early. That must
    // stay a refusal carrying a reason, never a silent approval.
    let engine = RiskEngine::new(signed_policy());
    let order = OrderRequest {
        currency: "DKK".to_string(),
        ..buy("VWCEd_EQ", 1.0, 50.0)
    };
    let ctx = MarketContext {
        currency: "DKK".to_string(),
        daily_volume: 1.0,
        spread_bps: Some(900.0),
        fx_rate_to_base: None,
        ..quote("VWCEd_EQ")
    };
    let state = PortfolioState {
        mybook_durable_available: false,
        daily_loss_breached: true,
        orders_today: 9,
        ..PortfolioState::default()
    };
    for mode in MODES {
        let decision = engine.evaluate_order(mode, &order, &state, &ctx);
        assert_eq!(
            decision.codes(),
            vec![
                RejectionCode::StorageUnavailable,
                RejectionCode::DailyLossBreached,
                RejectionCode::OrderFrequencyLimit,
                RejectionCode::LiquidityBelowMinimum,
                RejectionCode::SpreadAboveMaximum,
                RejectionCode::FxRateUnavailable,
            ],
            "the early return must keep every reason already collected in {mode}"
        );
    }
}

#[test]
fn prop_approval_implies_no_bound_is_breached() {
    // The converse direction, checked exhaustively over the scenario cube:
    // whatever is approved must sit inside every written bound.
    let engine = RiskEngine::new(signed_policy());
    let policy = engine.policy().clone();
    for combo in 0u32..(1 << DEFECT_NAMES.len() as u32) {
        let (order, state, ctx) = scenario(combo);
        for mode in MODES {
            let decision = engine.evaluate_order(mode, &order, &state, &ctx);
            if !decision.is_approved() {
                continue;
            }
            assert!(state.mybook_durable_available);
            assert!(!state.total_loss_breached);
            assert!(!state.daily_loss_breached);
            assert!(!state.shutdown_active);
            assert!(policy.is_authorized_instrument(&order.symbol));
            assert!(state.orders_today < policy.maximum_order_frequency_per_day.unwrap());
            assert!(
                ctx.daily_volume.is_finite()
                    && ctx.daily_volume >= policy.minimum_liquidity_daily_volume.unwrap()
            );
            let spread = ctx.spread_bps.expect("set");
            assert!(spread.is_finite() && spread <= policy.maximum_spread_bps.unwrap());
            let notional = order.gross_value().unwrap();
            assert!(notional.is_finite() && notional > 0.0);
            match order.side {
                Side::Buy => {
                    assert!(notional <= policy.maximum_position_size.unwrap());
                    assert!(
                        state.gross_exposure() + notional
                            <= policy.maximum_portfolio_exposure.unwrap()
                    );
                    if let Some(sector) = policy.sector_of(&order.symbol) {
                        let in_sector: f64 = state
                            .positions
                            .iter()
                            .filter(|position| position.is_open())
                            .filter(|position| policy.sector_of(&position.symbol) == Some(sector))
                            .map(|position| position.market_value.abs())
                            .sum();
                        assert!(in_sector + notional <= policy.maximum_sector_exposure.unwrap());
                    }
                }
                Side::Sell => {
                    let held = state
                        .position_for(&order.symbol)
                        .map(|position| position.quantity)
                        .unwrap_or(0.0);
                    assert!(order.quantity <= held, "an approved sale must be covered");
                }
            }
        }
    }
}
