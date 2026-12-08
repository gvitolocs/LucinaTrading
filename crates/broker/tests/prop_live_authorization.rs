//! LT-C005 clause 4 of **Capital Policy & Immutable Risk Bounds**:
//! `LiveAuthorization` can only be minted from a validated `LIVE` policy.
//!
//! This suite lives in `crates/broker` because `LiveAuthorization` is defined
//! there; `lucina-trading-core` is a dependency of the broker crate, so the type
//! cannot be named from `crates/core/tests`. It is the same singular property as
//! `crates/core/tests/prop_capital_risk.rs`, verified at the one place the token
//! exists, and CI selects both with the `prop_` filter.
//!
//! The seal itself is a compile-time guarantee: `LiveAuthorization` holds a
//! private `_sealed: ()` field, so a struct literal written by this external
//! crate could not name that field. The fact that this file compiles while
//! never writing `LiveAuthorization { .. }` is that proof — there is exactly one
//! construction site, `LiveAuthorization::from_engine`, gated on
//! `RiskEngine::validate_for_mode(Live)`. The tests below pin the runtime half:
//! the gate never opens for a policy the specification would refuse.

use std::collections::HashMap;

use chrono::{TimeZone, Utc};

use lucina_trading_broker::bitvavo::PAPER_ORDER_REFUSAL;
use lucina_trading_broker::{
    BitvavoClient, BitvavoCredentials, Broker, BrokerError, LiveAuthorization, Trading212Client,
    Trading212Credentials, BITVAVO_BASE_URL, LIVE_BASE_URL, PAPER_BASE_URL,
};
use lucina_trading_core::{CapitalPolicy, ExecutionMode, RiskEngine, ShutdownPolicy};

/// The eight f64 parameters LIVE demands.
const F64_PARAMS: [&str; 8] = [
    "experimental_capital",
    "maximum_position_size",
    "maximum_daily_loss",
    "maximum_total_loss",
    "maximum_portfolio_exposure",
    "maximum_sector_exposure",
    "minimum_liquidity_daily_volume",
    "maximum_spread_bps",
];

/// A complete owner policy, signed for LIVE.
fn signed() -> CapitalPolicy {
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
        live_authorized: true,
        authorized_instruments: vec!["VWCEd_EQ".to_string(), "SAPd_EQ".to_string()],
        sector_map: HashMap::from([("VWCEd_EQ".to_string(), "global-equities".to_string())]),
        shutdown_policy: ShutdownPolicy::HoldExisting,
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
        other => panic!("'{other}' is not an f64 risk limit"),
    }
}

/// Clauses 1 and 2, transcribed from the specification rather than from
/// `policy.rs`, so the token is checked against the contract and not a copy.
fn oracle_allows_live(policy: &CapitalPolicy) -> bool {
    !policy.allow_leverage
        && policy.base_currency().is_none_or(oracle_currency)
        && policy
            .numeric_limits()
            .iter()
            .all(|(_, value)| value.is_some_and(|value| value.is_finite() && value > 0.0))
        && policy
            .maximum_order_frequency_per_day
            .is_some_and(|frequency| frequency > 0)
        && policy.live_authorized
        && !policy.authorized_instruments.is_empty()
}

fn oracle_currency(value: &str) -> bool {
    value.len() == 3 && value.chars().all(|ch| ch.is_ascii_alphabetic())
}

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

#[test]
fn prop_live_authorization_mints_exactly_when_live_validation_passes() {
    let engine = RiskEngine::new(signed());
    let token = LiveAuthorization::from_engine(&engine).expect("a signed policy mints a token");
    assert_eq!(token.endpoint(), LIVE_BASE_URL);

    let mut minted = 0usize;
    let mut refused = 0usize;
    let mut rng = Rng(0x0BAD_F00D_DEAD_BEEF);
    let f64_pool: [Option<f64>; 6] = [
        None,
        Some(0.0),
        Some(-2.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ];
    let usable_pool: [Option<f64>; 3] = [Some(120.0), Some(1.0), Some(f64::MAX)];
    let frequency_pool: [Option<u32>; 4] = [None, Some(0), Some(4), Some(u32::MAX)];
    for round in 0..20_000 {
        let mut policy = signed();
        for name in F64_PARAMS {
            // Keep most parameters usable so the sweep really mints, instead of
            // only ever refusing for arithmetic reasons.
            let pool: &[Option<f64>] = if rng.below(10) < 8 {
                &usable_pool[..]
            } else {
                &f64_pool[..]
            };
            let index = rng.below(pool.len() as u64);
            set_limit(&mut policy, name, pool[index]);
        }
        policy.maximum_order_frequency_per_day = frequency_pool[rng.below(4)];
        policy.allow_leverage = rng.below(10) < 3;
        policy.live_authorized = rng.below(10) < 6;
        policy.base_currency = match rng.below(4) {
            0 => None,
            1 => Some("EUR".to_string()),
            2 => Some("EUROS".to_string()),
            _ => Some("DKK".to_string()),
        };
        if rng.below(6) == 0 {
            policy.authorized_instruments.clear();
        }
        let engine = RiskEngine::new(policy.clone());
        let verdict = LiveAuthorization::from_engine(&engine);
        assert_eq!(
            verdict.is_ok(),
            oracle_allows_live(&policy),
            "round {round}: the token gate disagreed with the specification for {policy:?}"
        );
        assert_eq!(
            verdict.is_ok(),
            engine.validate_for_mode(ExecutionMode::Live).is_ok(),
            "round {round}: the token must be exactly the LIVE verdict, never wider"
        );
        if let Err(errors) = verdict {
            assert!(!errors.is_empty(), "a refusal must explain itself");
            refused += 1;
        } else {
            assert!(
                policy.live_authorized,
                "a minted token implies the signature"
            );
            assert!(!policy.allow_leverage, "a minted token implies no leverage");
            assert!(
                !policy.authorized_instruments.is_empty(),
                "a minted token implies a universe"
            );
            assert!(policy
                .numeric_limits()
                .iter()
                .all(|(_, value)| value.is_some()));
            minted += 1;
        }
    }
    assert!(minted > 20, "the sweep must mint sometimes, saw {minted}");
    assert!(refused > 10_000, "the sweep must refuse, saw {refused}");
    println!("prop_live_authorization sweep: {minted} minted, {refused} refused");
}

#[test]
fn prop_live_authorization_refuses_a_paper_only_policy() {
    // The decisive case: a policy that runs PAPER and BACKTEST perfectly, and
    // therefore must never hand out a LIVE token by accident.
    for name in F64_PARAMS {
        let mut policy = signed();
        set_limit(&mut policy, name, None);
        let engine = RiskEngine::new(policy.clone());
        assert!(
            engine.validate_for_mode(ExecutionMode::Paper).is_ok(),
            "{name} may stay unset off-line"
        );
        assert!(engine.validate_for_mode(ExecutionMode::Backtest).is_ok());
        let errors = LiveAuthorization::from_engine(&engine)
            .expect_err(&format!("{name} unset cannot authorize LIVE"));
        assert!(
            errors.iter().any(|error| error.contains(name)),
            "the refusal must name {name}, got {errors:?}"
        );
        assert!(!oracle_allows_live(&policy));
    }
    let mut policy = signed();
    policy.maximum_order_frequency_per_day = None;
    let engine = RiskEngine::new(policy.clone());
    assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
    assert!(LiveAuthorization::from_engine(&engine).is_err());
    assert!(!oracle_allows_live(&policy));
}

#[test]
fn prop_live_authorization_refuses_every_unusable_parameter() {
    let poison: [f64; 9] = [
        0.0,
        -0.0,
        -1.0,
        f64::MIN,
        f64::NAN,
        -f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0e30,
    ];
    for name in F64_PARAMS {
        for value in poison {
            let mut policy = signed();
            set_limit(&mut policy, name, Some(value));
            assert!(
                LiveAuthorization::from_engine(&RiskEngine::new(policy.clone())).is_err(),
                "{name}={value} must never mint a token"
            );
            assert!(!oracle_allows_live(&policy));
        }
        // Every positive finite number is usable, so the gate is well-formedness
        // rather than a judgement about how large the owner's capital is.
        for value in [f64::MIN_POSITIVE, 1e-9, 1.0, f64::MAX] {
            let mut policy = signed();
            set_limit(&mut policy, name, Some(value));
            assert!(
                LiveAuthorization::from_engine(&RiskEngine::new(policy.clone())).is_ok(),
                "{name}={value} is positive and finite"
            );
            assert!(oracle_allows_live(&policy));
        }
    }
    for (frequency, expected) in [(None, false), (Some(0), false), (Some(1), true)] {
        let mut policy = signed();
        policy.maximum_order_frequency_per_day = frequency;
        assert_eq!(
            LiveAuthorization::from_engine(&RiskEngine::new(policy.clone())).is_ok(),
            expected,
            "frequency {frequency:?}"
        );
        assert_eq!(oracle_allows_live(&policy), expected);
    }
}

#[test]
fn prop_live_authorization_refuses_an_unsigned_or_leveraged_policy() {
    // The owner signature is the whole difference between PAPER and a token.
    let mut unsigned = signed();
    unsigned.live_authorized = false;
    let engine = RiskEngine::new(unsigned.clone());
    assert!(engine.validate_for_mode(ExecutionMode::Paper).is_ok());
    let errors = LiveAuthorization::from_engine(&engine).expect_err("unsigned");
    assert!(errors.iter().any(|error| error.contains("live_authorized")));
    assert!(!oracle_allows_live(&unsigned));

    // Leverage is refused even with the signature and every parameter present.
    let mut leveraged = signed();
    leveraged.allow_leverage = true;
    let errors =
        LiveAuthorization::from_engine(&RiskEngine::new(leveraged.clone())).expect_err("leveraged");
    assert!(errors.iter().any(|error| error.contains("allow_leverage")));
    assert!(!oracle_allows_live(&leveraged));

    // An empty universe leaves LIVE with nothing it is allowed to trade.
    let mut bare = signed();
    bare.authorized_instruments.clear();
    let errors = LiveAuthorization::from_engine(&RiskEngine::new(bare.clone())).expect_err("bare");
    assert!(errors
        .iter()
        .any(|error| error.contains("authorized_instruments")));
    assert!(!oracle_allows_live(&bare));

    // A completely unwritten policy is the inert default, and must not mint.
    let inert = CapitalPolicy {
        base_currency: Some("EUR".to_string()),
        ..CapitalPolicy::default()
    };
    assert!(
        LiveAuthorization::from_engine(&RiskEngine::new(inert.clone())).is_err(),
        "the template policy must never mint a token"
    );
    assert!(!oracle_allows_live(&inert));
    assert!(LiveAuthorization::from_engine(&RiskEngine::new(signed())).is_ok());
}

#[test]
fn prop_downgrading_the_policy_after_minting_never_retroactively_authorizes() {
    let policy = signed();
    let engine = RiskEngine::new(policy.clone());
    let token = LiveAuthorization::from_engine(&engine).expect("signed");
    let endpoint = token.endpoint();

    // The owner's copy changes; the minted engine is untouched, and a fresh
    // attempt against the weakened policy is refused.
    let mut weakened = signed();
    weakened.live_authorized = false;
    assert!(LiveAuthorization::from_engine(&RiskEngine::new(weakened.clone())).is_err());
    weakened.maximum_total_loss = None;
    assert!(LiveAuthorization::from_engine(&RiskEngine::new(weakened.clone())).is_err());
    weakened = signed();
    weakened.allow_leverage = true;
    assert!(LiveAuthorization::from_engine(&RiskEngine::new(weakened)).is_err());

    assert_eq!(
        token.endpoint(),
        endpoint,
        "a token is a value, not a live check"
    );
    assert_eq!(token.endpoint(), LIVE_BASE_URL);
    assert_eq!(engine.validate_for_mode(ExecutionMode::Live).ok(), Some(()));
}

#[test]
fn prop_live_authorization_token_leaks_no_policy_numbers() {
    let policy = CapitalPolicy {
        experimental_capital: Some(123_456.789),
        maximum_position_size: Some(246_810.135),
        ..signed()
    };
    let token = LiveAuthorization::from_engine(&RiskEngine::new(policy)).expect("signed");
    let debug = format!("{token:?}");
    for secret in ["123456", "246810", "EUR", "VWCEd"] {
        assert!(
            !debug.contains(secret),
            "the token must not carry policy data into a log line: {debug}"
        );
    }
    assert!(debug.starts_with("LiveAuthorization"), "{debug}");
}

#[test]
fn prop_live_client_endpoints_follow_the_token_and_never_a_weaker_mode() {
    let token = LiveAuthorization::from_engine(&RiskEngine::new(signed())).expect("signed");
    let credentials = Trading212Credentials::new("key", "secret");

    let live = Trading212Client::live(credentials.clone(), token);
    assert_eq!(live.mode(), ExecutionMode::Live);
    assert_eq!(live.base_url(), LIVE_BASE_URL);
    assert_eq!(
        Trading212Client::endpoint(ExecutionMode::Live),
        LIVE_BASE_URL
    );

    // Nothing about the token turns a demo client into a live one.
    let paper = Trading212Client::paper(credentials);
    assert_eq!(paper.mode(), ExecutionMode::Paper);
    assert_eq!(paper.base_url(), PAPER_BASE_URL);
    assert_eq!(
        Trading212Client::endpoint(ExecutionMode::Backtest),
        PAPER_BASE_URL,
        "backtest must not point at the real venue"
    );
    assert_ne!(LIVE_BASE_URL, PAPER_BASE_URL);

    let bitvavo_credentials = BitvavoCredentials::new("key", "secret");
    let live_bitvavo = BitvavoClient::live(bitvavo_credentials.clone(), token);
    assert_eq!(live_bitvavo.mode(), ExecutionMode::Live);
    assert_eq!(live_bitvavo.base_url(), BITVAVO_BASE_URL);
    assert_eq!(
        BitvavoClient::paper(bitvavo_credentials).mode(),
        ExecutionMode::Paper
    );
    assert_eq!(BitvavoClient::public().mode(), ExecutionMode::Backtest);
    assert_eq!(token.endpoint(), LIVE_BASE_URL);
}

#[tokio::test]
async fn prop_order_mutation_without_a_live_client_is_refused_before_any_request() {
    // The token's only job is to unlock order mutation. Prove the door stays shut
    // without it, and that it shuts before a request is ever built.
    use lucina_trading_core::{OrderRequest, Side, TimeValidity};

    let order = OrderRequest::limit(
        "prop-auth-1",
        "BTC-EUR",
        Side::Buy,
        0.001,
        50_000.0,
        TimeValidity::Day,
        "EUR",
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap(),
    );
    let credentials = BitvavoCredentials::new("key", "secret");
    for client in [
        BitvavoClient::paper(credentials.clone()),
        BitvavoClient::public(),
    ] {
        let place = client.place_limit_order(&order).await;
        let reason = match place {
            Err(BrokerError::Refused(reason)) => reason,
            other => panic!(
                "placing on a {} client must be refused, got {other:?}",
                client.mode()
            ),
        };
        assert!(
            reason.contains(PAPER_ORDER_REFUSAL),
            "recorded refusal expected, got {reason}"
        );

        let cancel = client.cancel_order("123456").await;
        let reason = match cancel {
            Err(BrokerError::Refused(reason)) => reason,
            other => panic!(
                "cancelling on a {} client must be refused, got {other:?}",
                client.mode()
            ),
        };
        assert!(
            reason.contains(PAPER_ORDER_REFUSAL),
            "recorded refusal expected, got {reason}"
        );
    }
}
