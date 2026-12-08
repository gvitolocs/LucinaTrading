//! LT-C005 — singular property: **BNF zero look-ahead and exact cost accounting**.
//!
//! The property has three conjuncts, each proved below.
//!
//! 1. *Strict causality.* For any cut `k` of `bars[0..N]`, every decision taken
//!    at a bar `t < k` is bit-for-bit identical whether `bars[k..N]` holds
//!    +50%, -50%, x1e6, /1e6, exploded ranges or vanished volume. Bit-for-bit
//!    means the IEEE-754 pattern of every number and the rationale verbatim, not
//!    a tolerance.
//! 2. *Next-bar execution.* A signal raised on bar `t` cannot fill on bar `t`:
//!    `fill.timestamp > signal.timestamp`, and a resting limit fills on the first
//!    later bar whose range actually crosses it.
//! 3. *Exact cost and FX accounting.* With the book flat at session end, capital
//!    moves only through fills, each fee component is charged exactly once, FX is
//!    charged only when the instrument currency differs from the account base
//!    currency, and
//!    `ending_capital - starting_capital == gross_realised_pnl - total_costs`.
//!
//! On the third clause: `gross_realised_pnl` is the *cost-free* figure — trade
//! profit measured at the clean reference price, before commission, spread,
//! slippage and FX. The `realised_pnl` the ledger reports is already net of every
//! cost, so subtracting `total_costs` from it again would be precisely the double
//! count this property forbids. `prop_reported_pnl_is_already_net_of_costs` pins
//! both readings so the distinction cannot drift.
//!
//! Every number here is rebuilt from the audit trail — bars, orders, fills — and
//! never read back out of the simulator's own book, so the ledger is being
//! checked against an independent account, not against itself.

use chrono::{DateTime, TimeZone, Utc};
use lucina_trading_broker::{SimBroker, SimConfig};
use lucina_trading_core::{
    Bar, CapitalPolicy, ExecutionMode, Fill, OrderRequest, OrderState, OrderStatus, RiskEngine,
    ShutdownPolicy, Side, TimeValidity,
};
use lucina_trading_strategy::backtest::{self, BacktestOutcome, BacktestSetup};
use lucina_trading_strategy::bnf::{Action, BnfParams, BnfStrategy, Holding, Signal};
use std::collections::HashMap;

const SYMBOL: &str = "VWCEd_EQ";
const FOREIGN: &str = "AAPL_US";
const CAPITAL: f64 = 10_000.0;
/// A third of the account, so no fill in any scenario is capped by affordability
/// and every scenario prices a complete round trip.
const BUDGET: f64 = 3_000.0;
/// The harness liquidates leftovers with orders named this way. That is the
/// session close, not a strategy signal, and it is treated as such throughout.
const LIQUIDATION: &str = "sim-liquidate-";
/// Relative tolerance for money. The ledgers are IEEE-754 sums in a fixed order,
/// so "exact" means exact up to accumulation error, never a fudge factor.
const TOL: f64 = 1e-9;

fn stamp(index: usize) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 1, 1, 8, 0, 0).unwrap() + chrono::Duration::days(index as i64)
}

/// Bit pattern as text: two values collide only if they are the same number, so
/// `-0.0`, `NaN` and a last-bit drift all show up.
fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn optional_bits(value: &Option<f64>) -> String {
    value.map_or_else(|| "nil".to_string(), bits)
}

fn equal(measured: f64, expected: f64) -> bool {
    (measured - expected).abs() <= TOL * measured.abs().max(expected.abs()).max(1.0)
}

fn is_liquidation(order: &OrderStatus) -> bool {
    order
        .client_order_id
        .as_deref()
        .unwrap_or_default()
        .starts_with(LIQUIDATION)
}

/// Daily bars with a 5% intraday range: wide enough that no scenario in this file
/// has its fee model capped by the bar, and with the open below the close so a
/// resting buy limit is crossed as soon as the market opens at or under it.
fn bars_of(closes: &[f64]) -> Vec<Bar> {
    bars_of_symbol(SYMBOL, closes)
}

fn bars_of_symbol(symbol: &str, closes: &[f64]) -> Vec<Bar> {
    closes
        .iter()
        .enumerate()
        .map(|(index, close)| {
            Bar::new(
                symbol,
                stamp(index),
                close * 0.99,
                close * 1.05,
                close * 0.95,
                *close,
                2_000_000.0,
                None::<String>,
            )
        })
        .collect()
}

/// A dip deep enough to trigger an entry, then a rebound that exits on
/// reversion, so the session ends flat without a forced liquidation.
fn dip_and_rebound() -> Vec<f64> {
    let mut closes = vec![100.0; 26];
    closes.extend([92.0, 91.0, 92.5, 96.0, 99.5, 100.5, 101.0]);
    closes
}

/// The same dip, but the series stops before the rebound: the position is still
/// open when the session ends.
fn dip_and_cut() -> Vec<f64> {
    let mut closes = vec![100.0; 26];
    closes.extend([91.0, 90.0]);
    closes
}

/// A slide the baseline keeps buying into, so several round trips, a partial exit
/// and a stream of rejections are all in play at once.
fn long_slide() -> Vec<f64> {
    let mut closes = vec![100.0; 26];
    for step in 0..14 {
        closes.push(92.0 - step as f64);
        closes.push(90.0 - step as f64 * 1.5);
    }
    closes
}

fn synthetic_closes(days: usize) -> Vec<f64> {
    backtest::synthetic_bars(SYMBOL, days, 7)
        .iter()
        .map(|bar| bar.close)
        .collect()
}

/// How a mutated "future" can be wrong. Every variant leaves structurally valid
/// bars, so a run cannot escape the comparison by refusing its input.
#[derive(Debug, Clone, Copy)]
enum Poison {
    Pump,
    Dump,
    Spike,
    Collapse,
    Wide,
    Illiquid,
}

impl Poison {
    const ALL: [Poison; 6] = [
        Poison::Pump,
        Poison::Dump,
        Poison::Spike,
        Poison::Collapse,
        Poison::Wide,
        Poison::Illiquid,
    ];

    fn label(&self) -> &'static str {
        match self {
            Poison::Pump => "+50%",
            Poison::Dump => "-50%",
            Poison::Spike => "x1e6",
            Poison::Collapse => "/1e6",
            Poison::Wide => "range x1e3",
            Poison::Illiquid => "volume 0",
        }
    }

    /// Rewrite every bar from `from` onwards, leaving `bars[..from]` alone.
    fn apply(&self, bars: &[Bar], from: usize) -> Vec<Bar> {
        let scale = match self {
            Poison::Pump => 1.5,
            Poison::Dump => 0.5,
            Poison::Spike => 1_000_000.0,
            Poison::Collapse => 1.0 / 1_000_000.0,
            Poison::Wide | Poison::Illiquid => 1.0,
        };
        bars.iter()
            .enumerate()
            .map(|(index, bar)| {
                if index < from {
                    return bar.clone();
                }
                let mut later = bar.clone();
                later.open *= scale;
                later.close *= scale;
                later.high *= scale;
                later.low *= scale;
                if matches!(self, Poison::Wide) {
                    later.high *= 1_000.0;
                    later.low /= 1_000.0;
                }
                if matches!(self, Poison::Illiquid) {
                    later.volume = 0.0;
                }
                later
            })
            .collect()
    }
}

fn held(opened_at_index: usize, average: f64, quantity: f64) -> Holding {
    Holding {
        quantity,
        average_price: average,
        opened_at_index,
    }
}

/// One decision as a single string: every number by bit pattern, the rationale
/// verbatim. Any difference anywhere shows up, and none of it is rounded away.
fn fingerprint(signal: Option<&Signal>) -> String {
    let Some(signal) = signal else {
        return "no-signal".to_string();
    };
    let action = match signal.action {
        Action::Nothing => "nothing".to_string(),
        Action::Enter { limit_price } => format!("enter {}", bits(limit_price)),
        Action::Exit {
            reason,
            limit_price,
        } => format!("exit {reason:?} {}", bits(limit_price)),
    };
    format!(
        "{action} close={} sma={} divergence={} rationale={}",
        bits(signal.close),
        optional_bits(&signal.sma),
        optional_bits(&signal.divergence),
        signal.rationale
    )
}

fn capital_policy(ceiling: f64) -> CapitalPolicy {
    CapitalPolicy {
        base_currency: Some("EUR".to_string()),
        experimental_capital: Some(CAPITAL),
        maximum_position_size: Some(ceiling),
        maximum_daily_loss: Some(CAPITAL * 10.0),
        maximum_total_loss: Some(CAPITAL * 10.0),
        maximum_portfolio_exposure: Some(CAPITAL * 10.0),
        maximum_sector_exposure: Some(CAPITAL * 10.0),
        maximum_order_frequency_per_day: Some(500),
        minimum_liquidity_daily_volume: Some(100_000.0),
        maximum_spread_bps: Some(2_000.0),
        allow_leverage: false,
        live_authorized: false,
        authorized_instruments: vec![SYMBOL.to_string(), FOREIGN.to_string()],
        sector_map: HashMap::from([
            (SYMBOL.to_string(), "fund".to_string()),
            (FOREIGN.to_string(), "tech".to_string()),
        ]),
        shutdown_policy: ShutdownPolicy::HoldExisting,
    }
}

fn fees(commission: f64, spread: f64, slippage: f64, fx: f64, base: Option<&str>) -> SimConfig {
    SimConfig {
        commission_per_order: commission,
        spread_bps: spread,
        slippage_bps: slippage,
        fx_fee_bps: fx,
        base_currency: base.map(str::to_string),
    }
}

struct Run {
    bars: Vec<Bar>,
    config: SimConfig,
    outcome: BacktestOutcome,
}

fn setup_for(currency: &str, config: SimConfig) -> BacktestSetup {
    let symbol = if currency == "EUR" { SYMBOL } else { FOREIGN };
    let mut setup = BacktestSetup::new(symbol, CAPITAL);
    setup.currency = currency.to_string();
    setup.position_budget = BUDGET;
    setup.sim = config;
    setup.fx_rate_to_base = if currency == "EUR" { None } else { Some(0.9) };
    setup.spread_bps = 12.0;
    setup
}

fn replay(setup: &BacktestSetup, bars: &[Bar]) -> BacktestOutcome {
    // The budget, not the policy, is the sizing constraint here: a ceiling that
    // the quoted conversion rate could push past would make Part 3 depend on a
    // risk decision rather than on the ledger.
    let policy = capital_policy(CAPITAL);
    let engine = RiskEngine::new(policy.clone());
    backtest::run(
        setup,
        &policy,
        &engine,
        &BnfStrategy::baseline(),
        bars,
        None,
    )
    .expect("a fixture always runs")
}

fn harness(closes: &[f64], config: SimConfig, currency: &str) -> Run {
    let setup = setup_for(currency, config.clone());
    let bars = bars_of_symbol(&setup.symbol, closes);
    let outcome = replay(&setup, &bars);
    Run {
        bars,
        config: setup.sim.clone(),
        outcome,
    }
}

/// Everything the audit trail says about one executed leg, rebuilt from the bars
/// and the orders: the clean reference price the model started from, the price it
/// would have charged, and the price actually booked.
#[derive(Debug, Clone, Copy)]
struct Leg {
    side: Side,
    quantity: f64,
    /// Clean price implied by the limit and the filling bar, before impact.
    reference: f64,
    /// Cash impact per unit the configuration asked for: the reference price
    /// times half the spread plus the slippage, in basis points.
    unit_impact: f64,
    executed: f64,
    commission: f64,
    fx_fee: f64,
    /// True when the bar range capped the modelled impact, so the leg paid less
    /// than the configuration asked for.
    capped: bool,
}

impl Leg {
    /// Impact the ledger itemises for this leg.
    fn booked(&self) -> f64 {
        self.quantity * self.unit_impact
    }

    /// Impact this leg really paid, measured from the executed price.
    fn paid(&self) -> f64 {
        self.quantity * (self.executed - self.reference).abs()
    }

    /// Cash this leg moved, and nothing else.
    fn cash(&self) -> f64 {
        let gross = self.quantity * self.executed;
        match self.side {
            Side::Buy => -(gross + self.commission + self.fx_fee),
            Side::Sell => gross - self.commission - self.fx_fee,
        }
    }
}

fn unit_impact(config: &SimConfig) -> f64 {
    config.spread_bps / 10_000.0 / 2.0 + config.slippage_bps / 10_000.0
}

/// Rebuild one leg per fill, exactly the way the venue is specified to do it.
fn legs(run: &Run) -> Vec<Leg> {
    let impact = unit_impact(&run.config);
    let by_time: HashMap<DateTime<Utc>, &Bar> =
        run.bars.iter().map(|bar| (bar.timestamp, bar)).collect();
    let orders: HashMap<&str, &OrderStatus> = run
        .outcome
        .orders
        .iter()
        .map(|order| (order.order_id.as_str(), order))
        .collect();
    run.outcome
        .fills
        .iter()
        .map(|fill| {
            let order = orders[fill.order_id.as_str()];
            let liquidated = is_liquidation(order);
            let bar = by_time[&fill.timestamp];
            let limit = order.limit_price.expect("the venue is limit only");
            // A liquidation trades against a synthetic flat bar, whose open is
            // the close that the session is marked at.
            let open = if liquidated { bar.close } else { bar.open };
            let reference = match fill.side {
                Side::Buy => limit.min(open),
                Side::Sell => limit.max(open),
            };
            let half = reference * run.config.spread_bps / 10_000.0 / 2.0;
            let slip = reference * run.config.slippage_bps / 10_000.0;
            let modelled = match fill.side {
                Side::Buy => reference + half + slip,
                Side::Sell => (reference - half - slip).max(f64::EPSILON),
            };
            assert!(
                fill.price >= bar.low && fill.price <= bar.high,
                "{fill:?} executed outside the bar {:?}",
                (bar.low, bar.high)
            );
            Leg {
                side: fill.side,
                quantity: fill.quantity,
                reference,
                unit_impact: impact * reference,
                executed: fill.price,
                commission: fill.commission,
                fx_fee: fill.fx_fee,
                capped: fill.price != modelled,
            }
        })
        .collect()
}

/// Long-only average-cost ledger over the clean reference prices: what the trades
/// earned before a single fee was taken.
fn gross_pnl(steps: &[Leg]) -> f64 {
    let (mut held_qty, mut basis, mut gross) = (0.0f64, 0.0f64, 0.0f64);
    for step in steps {
        match step.side {
            Side::Buy => {
                basis += step.quantity * step.reference;
                held_qty += step.quantity;
            }
            Side::Sell => {
                let average = basis / held_qty;
                gross += step.quantity * (step.reference - average);
                basis -= step.quantity * average;
                held_qty -= step.quantity;
            }
        }
    }
    assert!(
        held_qty.abs() < 1e-9,
        "the book must close flat, {held_qty} left"
    );
    gross
}

/// Costs the fills really paid for.
fn paid_costs(steps: &[Leg]) -> f64 {
    steps
        .iter()
        .map(|step| step.paid() + step.commission + step.fx_fee)
        .sum()
}

/// Costs the configuration asked to be paid for.
fn booked_costs(steps: &[Leg]) -> f64 {
    steps
        .iter()
        .map(|step| step.booked() + step.commission + step.fx_fee)
        .sum()
}

/// What a clamped leg was booked and never charged: a wedge wider than the bar
/// range is cut back to the range, so the price paid is nearer the reference
/// than the fee schedule claims. Non-negative, and zero unless some leg was cut.
fn clamp_gap(steps: &[Leg]) -> f64 {
    booked_costs(steps) - paid_costs(steps)
}

/// Every decision the harness took strictly before bar `cut`, as text.
/// Liquidation artefacts are excluded: a series cut short ends its session
/// earlier, and those rows belong to the ending, not to the past.
#[derive(Debug, PartialEq)]
struct Past {
    observations: Vec<String>,
    candidates: Vec<String>,
    orders: Vec<String>,
    fills: Vec<String>,
}

fn past(run: &Run, horizon: DateTime<Utc>) -> Past {
    let liquid: HashMap<&str, bool> = run
        .outcome
        .orders
        .iter()
        .map(|order| (order.order_id.as_str(), is_liquidation(order)))
        .collect();
    let resting = |order_id: &str| !liquid.get(order_id).copied().unwrap_or(false);
    Past {
        observations: run
            .outcome
            .observations
            .iter()
            .filter(|entry| entry.observed_at < horizon)
            .map(|entry| {
                format!(
                    "{} {} {} {} {}",
                    entry.observed_at,
                    bits(entry.last_price),
                    bits(entry.daily_volume),
                    optional_bits(&entry.sma),
                    optional_bits(&entry.divergence)
                )
            })
            .collect(),
        candidates: run
            .outcome
            .candidates
            .iter()
            .filter(|entry| entry.created_at < horizon)
            .map(|entry| {
                format!(
                    "{:?} {} {} {} {} {}",
                    entry.side,
                    entry.symbol,
                    bits(entry.quantity),
                    bits(entry.limit_price),
                    bits(entry.expected_notional),
                    entry.rationale
                )
            })
            .collect(),
        // Only the immutable submission fields: a later bar legitimately updates
        // state and fill counts, which is not the past being rewritten.
        orders: run
            .outcome
            .orders
            .iter()
            .filter(|order| order.created_at < horizon && resting(&order.order_id))
            .map(|order| {
                format!(
                    "{} {:?} {} {}",
                    order.client_order_id.as_deref().unwrap_or_default(),
                    order.side,
                    bits(order.requested_quantity),
                    optional_bits(&order.limit_price)
                )
            })
            .collect(),
        fills: run
            .outcome
            .fills
            .iter()
            .filter(|fill| fill.timestamp < horizon && resting(&fill.order_id))
            .map(|fill| {
                format!(
                    "{} {} {:?} {} {} {} {}",
                    fill.fill_id,
                    fill.order_id,
                    fill.side,
                    bits(fill.quantity),
                    bits(fill.price),
                    bits(fill.commission),
                    bits(fill.fx_fee)
                )
            })
            .collect(),
    }
}

/// The scenarios the accounting clauses are proved over.
fn matrix() -> Vec<(String, Vec<f64>, SimConfig, &'static str)> {
    let mut out = Vec::new();
    for (series_name, closes) in [
        ("dip and rebound", dip_and_rebound()),
        ("dip and cut", dip_and_cut()),
        ("long slide", long_slide()),
        ("synthetic", synthetic_closes(150)),
    ] {
        for (fee_name, config, currency) in [
            ("frictionless", fees(0.0, 0.0, 0.0, 0.0, Some("EUR")), "EUR"),
            ("commission", fees(1.0, 0.0, 0.0, 0.0, Some("EUR")), "EUR"),
            (
                "spread+slip",
                fees(0.0, 20.0, 10.0, 0.0, Some("EUR")),
                "EUR",
            ),
            ("all in", fees(1.0, 20.0, 10.0, 15.0, Some("EUR")), "EUR"),
            ("foreign", fees(1.0, 20.0, 10.0, 100.0, Some("EUR")), "USD"),
            (
                "foreign wide",
                fees(0.5, 200.0, 100.0, 250.0, Some("EUR")),
                "USD",
            ),
        ] {
            out.push((
                format!("{series_name} / {fee_name}"),
                closes.clone(),
                config,
                currency,
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. strict causality
// ---------------------------------------------------------------------------

/// For every cut point, every position and every way the tail can be wrong, no
/// signal before the cut moves by a single bit.
#[test]
fn prop_no_future_shape_changes_a_past_signal() {
    let strategies = [
        ("baseline", BnfStrategy::baseline()),
        (
            "short window",
            BnfStrategy::new(BnfParams {
                sma_window: 4,
                entry_divergence: -0.02,
                exit_divergence: -0.005,
                ..BnfParams::default()
            }),
        ),
        (
            "volume gated",
            BnfStrategy::new(BnfParams {
                min_volume: 500_000.0,
                ..BnfParams::default()
            }),
        ),
    ];
    let series = [
        ("dip and rebound", dip_and_rebound()),
        ("dip and cut", dip_and_cut()),
        ("long slide", long_slide()),
        ("flat", vec![100.0; 40]),
        (
            "climbing",
            (0..40).map(|index| 100.0 + index as f64).collect(),
        ),
        ("synthetic", synthetic_closes(120)),
    ];
    let positions = [
        ("flat book", None),
        ("aged position", Some(held(0, 99.0, 4.0))),
        ("fresh position", Some(held(25, 92.0, 100.0))),
    ];

    let mut compared = 0usize;
    let mut actionable = 0usize;
    for (name, strategy) in &strategies {
        for (series_name, closes) in &series {
            let reference = bars_of(closes);
            for index in 0..reference.len() {
                for (position_name, position) in &positions {
                    let before_signal = strategy.signal(&reference, index, position.as_ref());
                    let before = fingerprint(before_signal.as_ref());
                    actionable += usize::from(
                        before_signal.is_some_and(|signal| signal.action.is_actionable()),
                    );
                    for poison in Poison::ALL {
                        let mutated = poison.apply(&reference, index + 1);
                        let after = fingerprint(
                            strategy.signal(&mutated, index, position.as_ref()).as_ref(),
                        );
                        assert_eq!(
                            before, after,
                            "{name} on {series_name} with a {}: bar {index} read its future under {}",
                            position_name,
                            poison.label()
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 15_000, "only {compared} comparisons ran");
    assert!(
        actionable > 20,
        "barely any decision to protect: {actionable}"
    );
}

/// The causal claim is stronger than "the tail does not matter": a signal is a
/// function of the last `sma_window` closes and the current bar alone.
/// Everything older is invisible, and rewriting it is provably a no-op.
#[test]
fn prop_a_signal_reads_only_the_recent_window() {
    let strategy = BnfStrategy::baseline();
    let window = strategy.params().sma_window;
    let closes = dip_and_rebound();
    let reference = bars_of(&closes);
    let mut proved = 0usize;
    for index in window..closes.len() {
        let before = fingerprint(strategy.signal(&reference, index, None).as_ref());
        let visible_from = index + 1 - window;
        for poison in Poison::ALL {
            let mut stale = reference.clone();
            for bar in stale.iter_mut().take(visible_from) {
                *bar = poison.apply(std::slice::from_ref(bar), 0).remove(0);
            }
            assert_eq!(
                before,
                fingerprint(strategy.signal(&stale, index, None).as_ref()),
                "bar {index} reached back past index {visible_from}"
            );
            proved += 1;
        }
        // Inside the window the same mutations do land, so the check above is not
        // passing because nothing is ever read.
        if index > visible_from {
            let mut live = reference.clone();
            live[visible_from] = Poison::Spike
                .apply(&live, visible_from)
                .remove(visible_from);
            assert_ne!(
                strategy.signal(&reference, index, None).and_then(|s| s.sma),
                strategy.signal(&live, index, None).and_then(|s| s.sma),
                "the window is not actually read at bar {index}"
            );
        }
    }
    assert!(proved == 6 * (closes.len() - window), "got {proved}");
}

/// Truncating the history at the bar being judged cannot change the decision:
/// nothing after `t` is needed to compute it, and cannot be quietly used.
#[test]
fn prop_truncating_the_history_rewrites_no_decision() {
    let strategy = BnfStrategy::baseline();
    let reference = bars_of(&dip_and_rebound());
    let position = held(26, 92.0, 100.0);
    let mut actionable = 0usize;
    for index in 0..reference.len() {
        let prefix = reference[..=index].to_vec();
        let whole = strategy.signal(&reference, index, Some(&position));
        let short = strategy.signal(&prefix, index, Some(&position));
        assert_eq!(
            fingerprint(whole.as_ref()),
            fingerprint(short.as_ref()),
            "bar {index} needed a later bar"
        );
        actionable += usize::from(whole.is_some_and(|signal| signal.action.is_actionable()));
        for poison in Poison::ALL {
            let mutated = poison.apply(&reference, index + 1);
            assert_eq!(
                fingerprint(strategy.signal(&mutated, index, Some(&position)).as_ref()),
                fingerprint(short.as_ref()),
                "bar {index} disagrees after {}",
                poison.label()
            );
        }
    }
    assert!(
        actionable >= 3,
        "the fixture is too quiet to prove: {actionable}"
    );
}

/// The whole harness, not just the rule: cut the series at any bar, corrupt the
/// tail six ways, and every observation, candidate, order and fill before the cut
/// is identical — fill identifiers, prices and fees included.
#[test]
fn prop_a_poisoned_tail_leaves_the_earlier_run_bit_identical() {
    let baseline = harness(
        &dip_and_rebound(),
        fees(1.0, 20.0, 10.0, 0.0, Some("EUR")),
        "EUR",
    );
    assert!(
        !baseline.outcome.fills.is_empty(),
        "the fixture has to trade for this to mean anything"
    );
    assert!(baseline
        .outcome
        .report
        .trades
        .iter()
        .any(|trade| !trade.forced));

    let setup = setup_for("EUR", fees(1.0, 20.0, 10.0, 0.0, Some("EUR")));
    let mut compared = 0usize;
    for cut in [12, 26, 28, 30, 32, baseline.bars.len() - 1] {
        let horizon = baseline.bars[cut].timestamp;
        let before = past(&baseline, horizon);
        for poison in Poison::ALL {
            let mutated = poison.apply(&baseline.bars, cut);
            let poisoned = Run {
                bars: mutated.clone(),
                config: setup.sim.clone(),
                outcome: replay(&setup, &mutated),
            };
            assert_eq!(
                before,
                past(&poisoned, horizon),
                "poisoning bar {cut} onwards with {} rewrote the past",
                poison.label()
            );
            compared += 1;
        }

        // Running the prefix as its own session must agree with the full run over
        // the bars it has in common: the future is not merely ignored, it is not
        // needed.
        let prefix = baseline.bars[..cut].to_vec();
        let shorter = Run {
            bars: prefix.clone(),
            config: setup.sim.clone(),
            outcome: replay(&setup, &prefix),
        };
        assert_eq!(
            before,
            past(&shorter, horizon),
            "the same bars must yield the same decisions"
        );
    }
    assert_eq!(compared, 6 * 6);
}

/// Data that is not a price at all must be refused rather than traded on: a
/// corrupted tail is a reason to stop, not an opportunity.
#[test]
fn prop_a_tail_that_is_not_a_price_is_refused() {
    let setup = setup_for("EUR", SimConfig::frictionless(Some("EUR".to_string())));
    let reference = bars_of(&dip_and_rebound());
    let strategy = BnfStrategy::baseline();
    let policy = capital_policy(CAPITAL);
    let engine = RiskEngine::new(policy.clone());
    for index in 0..reference.len() {
        for broken_close in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            let mut broken = reference.clone();
            broken[index].close = broken_close;
            assert!(
                backtest::run(&setup, &policy, &engine, &strategy, &broken, None).is_err(),
                "bar {index} at {broken_close} was accepted"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. next-bar execution
// ---------------------------------------------------------------------------

/// Every fill in every scenario happens strictly after the bar that signalled it,
/// prices inside that later bar's range, and a signal raised on the final bar can
/// never fill at all.
#[test]
fn prop_no_fill_happens_on_the_bar_that_signalled_it() {
    let scenarios = [
        (
            "dip and rebound",
            dip_and_rebound(),
            fees(1.0, 20.0, 10.0, 0.0, Some("EUR")),
        ),
        (
            "dip and cut",
            dip_and_cut(),
            fees(0.5, 0.0, 25.0, 0.0, Some("EUR")),
        ),
        (
            "long slide",
            long_slide(),
            fees(1.0, 40.0, 20.0, 15.0, Some("EUR")),
        ),
        (
            "synthetic",
            synthetic_closes(150),
            fees(1.0, 20.0, 10.0, 0.0, Some("EUR")),
        ),
    ];
    let mut signal_fills = 0usize;
    let mut stranded = 0usize;
    for (name, closes, config) in scenarios {
        let run = harness(&closes, config, "EUR");
        let orders: HashMap<&str, &OrderStatus> = run
            .outcome
            .orders
            .iter()
            .map(|order| (order.order_id.as_str(), order))
            .collect();
        let index_of: HashMap<DateTime<Utc>, usize> = run
            .bars
            .iter()
            .enumerate()
            .map(|(index, bar)| (bar.timestamp, index))
            .collect();
        assert!(!run.outcome.fills.is_empty(), "{name} never traded");
        let last = run.bars.len() - 1;
        for fill in &run.outcome.fills {
            let order = orders[fill.order_id.as_str()];
            let fill_bar = index_of[&fill.timestamp];
            if is_liquidation(order) {
                // The session close is a mark, not a signal: it pins to the last
                // bar and must never precede it.
                assert_eq!(fill.timestamp, run.bars[last].timestamp, "{name}: {fill:?}");
                continue;
            }
            let signal_bar = index_of
                .get(&order.created_at)
                .copied()
                .expect("an order is raised on a bar");
            assert!(
                fill.timestamp > order.created_at,
                "{name}: {fill:?} landed on its own signal bar {signal_bar}"
            );
            assert!(
                fill_bar > signal_bar,
                "{name}: bar {fill_bar} filled an order signalled on bar {signal_bar}"
            );
            let bar = &run.bars[fill_bar];
            assert!(
                bar.low <= fill.price && fill.price <= bar.high,
                "{name}: {fill:?} priced outside the bar that filled it"
            );
            signal_fills += 1;
        }
        // A signal on the last bar has no bar left to execute in, so it may only
        // ever rest and then be cancelled.
        for order in
            run.outcome.orders.iter().filter(|order| {
                !is_liquidation(order) && order.created_at == run.bars[last].timestamp
            })
        {
            assert!(
                run.outcome
                    .fills
                    .iter()
                    .all(|fill| fill.order_id != order.order_id),
                "{name}: {order:?} filled without a later bar"
            );
            stranded += 1;
        }
    }
    assert!(
        signal_fills >= 8,
        "only {signal_fills} signal fills inspected"
    );
    assert!(
        stranded <= 4,
        "{stranded} last-bar orders: expected at most one per run"
    );
}

/// The venue on its own terms: an order submitted while bar `t` is being handled
/// can only be filled by a later bar, and only once that bar crosses the limit.
#[test]
fn prop_a_resting_limit_fills_only_when_a_later_bar_crosses_it() {
    let broker = SimBroker::new(SimConfig::frictionless(Some("EUR".to_string())), 1_000.0).unwrap();
    let limit = 10.0;

    // A bar that would have filled the order, consumed before the order existed.
    broker.push_bar(&deep_bar(1, limit));
    assert!(
        broker.fills().is_empty(),
        "a past bar cannot fill a future order"
    );
    assert_eq!(broker.cash(), 1_000.0);
    assert_eq!(broker.bars_applied(), 1);

    let status = broker
        .submit(&OrderRequest::limit(
            "signal-1",
            SYMBOL,
            Side::Buy,
            3.0,
            limit,
            TimeValidity::Day,
            "EUR",
            stamp(1),
        ))
        .unwrap();
    assert_eq!(broker.cash(), 1_000.0, "submitting must not spend anything");
    assert_eq!(broker.equity(), 1_000.0);
    assert_eq!(status.state, OrderState::Pending);
    assert!(broker.holdings().is_empty());

    // The next bar stays above the limit: no crossing, no fill, no cash movement.
    assert!(
        broker
            .push_bar(&bar_on_day(2, 11.0, 11.4, 10.6, 11.2))
            .is_empty(),
        "an uncrossed limit filled"
    );
    assert_eq!(broker.cash(), 1_000.0);
    assert_eq!(broker.orders()[0].state, OrderState::Pending);

    // Two bars later it crosses: exactly one fill, stamped with that bar.
    let fills = broker.push_bar(&deep_bar(4, limit));
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].order_id, status.order_id);
    assert_eq!(fills[0].timestamp, stamp(4));
    assert!(fills[0].timestamp > stamp(1));
    assert!(broker.cash() < 1_000.0);
    let spent = 1_000.0 - broker.cash();

    // A sell limit waits above the market and pays out the moment a bar reaches it.
    broker
        .submit(&OrderRequest::limit(
            "signal-4",
            SYMBOL,
            Side::Sell,
            3.0,
            13.0,
            TimeValidity::Day,
            "EUR",
            stamp(4),
        ))
        .unwrap();
    assert!(broker
        .push_bar(&bar_on_day(5, 11.0, 12.9, 10.5, 12.0))
        .is_empty());
    assert_eq!(broker.orders()[1].state, OrderState::Pending);
    assert!(
        equal(broker.cash(), 1_000.0 - spent),
        "the sale was booked before it crossed: {}",
        broker.cash()
    );
    let fills = broker.push_bar(&bar_on_day(6, 13.0, 13.5, 12.8, 13.2));
    assert_eq!(fills.len(), 1, "the crossing bar pays, not the one after");
    assert_eq!(fills[0].timestamp, stamp(6));
    assert_eq!(fills[0].side, Side::Sell);
    assert!(fills[0].timestamp > stamp(4));
    assert!(
        broker.cash() > 1_000.0 - spent,
        "the sale did not return cash"
    );
    assert!(broker.holdings().is_empty());
    assert_eq!(broker.bars_applied(), 5);
}

/// Crossing is a property of the range, not of the close: touching the limit is
/// enough, a close through it is not, and a bar that opens through it is filled
/// at the open rather than at the limit.
#[test]
fn prop_only_a_crossing_range_can_fill() {
    // side, open, high, low, close, does it cross a 10.0 limit, fill price
    for (side, open, high, low, close, crossed, price) in [
        (Side::Buy, 10.4, 10.6, 10.01, 10.2, false, 0.0),
        (Side::Buy, 10.4, 10.6, 10.0, 10.2, true, 10.0),
        (Side::Buy, 10.4, 10.6, 9.4, 10.2, true, 10.0),
        (Side::Buy, 9.9, 10.6, 9.9, 10.2, true, 9.9),
        (Side::Sell, 9.6, 9.9, 9.4, 9.8, false, 0.0),
        (Side::Sell, 9.6, 10.0, 9.4, 9.8, true, 10.0),
        (Side::Sell, 9.6, 11.0, 9.4, 10.8, true, 10.0),
        (Side::Sell, 10.8, 11.0, 9.4, 10.9, true, 10.8),
    ] {
        let broker =
            SimBroker::new(SimConfig::frictionless(Some("EUR".to_string())), 1_000.0).unwrap();
        if side == Side::Sell {
            // Phase 1 is long only, so a sale needs a holding first.
            broker
                .submit(&OrderRequest::limit(
                    "seed",
                    SYMBOL,
                    Side::Buy,
                    2.0,
                    20.0,
                    TimeValidity::Day,
                    "EUR",
                    stamp(0),
                ))
                .unwrap();
            broker.push_bar(&bar_on_day(1, 11.0, 11.5, 10.5, 11.2));
            assert_eq!(broker.holdings().len(), 1);
        }
        broker.push_bar(&bar_on_day(2, 10.2, 10.4, 9.8, 10.0));
        broker
            .submit(&OrderRequest::limit(
                "signal-2",
                SYMBOL,
                side,
                2.0,
                10.0,
                TimeValidity::Day,
                "EUR",
                stamp(2),
            ))
            .unwrap();
        let before = broker.cash();
        let fills = broker.push_bar(&bar_on_day(3, open, high, low, close));
        assert_eq!(
            fills.len(),
            usize::from(crossed),
            "{side:?} limit 10.0 against [{low}, {high}]: {fills:?}"
        );
        if crossed {
            assert_ne!(broker.cash(), before, "a fill that moved no cash");
            assert_eq!(fills[0].timestamp, stamp(3));
            assert!(fills[0].timestamp > stamp(2), "it filled on the signal bar");
            assert!(
                equal(fills[0].price, price),
                "{side:?} against [{low}, {high}] filled at {}, expected {price}",
                fills[0].price
            );
            assert!(equal(broker.orders().last().unwrap().filled_quantity, 2.0));
        } else {
            assert_eq!(broker.cash(), before, "an uncrossed limit moved cash");
            assert_eq!(broker.orders().last().unwrap().state, OrderState::Pending);
            // Only the seed buy, if this was a sale: the limit added nothing.
            assert_eq!(broker.fills().len(), usize::from(side == Side::Sell));
        }
    }
}

fn deep_bar(day: u32, limit: f64) -> Bar {
    bar_on_day(day, limit * 1.02, limit * 1.05, limit * 0.98, limit * 1.01)
}

fn bar_on_day(day: u32, open: f64, high: f64, low: f64, close: f64) -> Bar {
    Bar::new(
        SYMBOL,
        stamp(day as usize),
        open,
        high.max(open).max(close),
        low.min(open).min(close),
        close,
        2_000_000.0,
        None::<String>,
    )
}

// ---------------------------------------------------------------------------
// 3. exact cost and FX accounting
// ---------------------------------------------------------------------------

/// Capital only ever moves through fills: signed notional plus the commission and
/// FX fee written on that same fill. No hidden debit, no second charge.
#[test]
fn prop_ending_capital_is_explained_by_fills_alone() {
    for (name, closes, config, currency) in matrix() {
        let run = harness(&closes, config, currency);
        let report = &run.outcome.report;
        assert!(
            report.final_positions.is_empty(),
            "{name}: the book has to be flat to reconcile"
        );
        let steps = legs(&run);
        assert!(!steps.is_empty(), "{name}: nothing to reconcile");
        let mut reconstructed = report.starting_capital;
        for step in &steps {
            reconstructed += step.cash();
        }
        assert!(
            equal(reconstructed, report.ending_capital),
            "{name}: the fills explain {reconstructed:.6}, the ledger says {:.6}",
            report.ending_capital
        );
        assert!(
            equal(booked_costs(&steps), report.total_costs),
            "{name}: the itemisation {:?} is not what the fills say: {}",
            report.costs,
            booked_costs(&steps)
        );
        let cashed: f64 = steps.iter().map(|step| step.commission + step.fx_fee).sum();
        let in_cash: f64 = run
            .outcome
            .fills
            .iter()
            .map(|fill| fill.commission + fill.fx_fee)
            .sum();
        assert!(equal(cashed, in_cash), "{name}: fee rows differ");
    }
}

/// The headline conservation law, with profit measured at clean prices:
/// `ending_capital - starting_capital == gross_realised_pnl - total_costs`.
#[test]
fn prop_capital_conserves_against_clean_pnl_and_costs() {
    let mut exact = 0usize;
    for (name, closes, config, currency) in matrix() {
        let run = harness(&closes, config.clone(), currency);
        let report = &run.outcome.report;
        let steps = legs(&run);
        let gross = gross_pnl(&steps);
        let delta = report.ending_capital - report.starting_capital;
        let claimed = report.total_costs;

        // The unconditional form: capital is trade profit at clean prices minus
        // the costs the fills actually paid.
        assert!(
            equal(delta, gross - paid_costs(&steps)),
            "{name}: {delta:.6} != {gross:.6} - {:.6}",
            paid_costs(&steps)
        );

        let capped: Vec<&Leg> = steps.iter().filter(|step| step.capped).collect();
        if capped.is_empty() {
            assert!(
                equal(delta, gross - claimed),
                "{name}: ending - starting is {delta:.6}, gross - costs is {:.6}",
                gross - claimed
            );
            assert!(
                equal(paid_costs(&steps), booked_costs(&steps)),
                "{name}: paid {:.6} != booked {:.6}",
                paid_costs(&steps),
                booked_costs(&steps)
            );
            exact += 1;
        } else {
            // Where a bar caps the impact the itemisation is charged but never
            // paid, so it can only overstate the drag. The bound is one-sided and
            // the gap is fully attributable to those legs.
            let gap = booked_costs(&steps) - paid_costs(&steps);
            assert!(
                gap >= -TOL * gap.abs().max(1.0),
                "{name}: the ledger understates what was paid by {}",
                -gap
            );
            assert!(
                equal(
                    gap,
                    capped
                        .iter()
                        .map(|step| step.booked() - step.paid())
                        .sum::<f64>()
                ),
                "{name}: gap {gap} is not the {} capped legs",
                capped.len()
            );
            assert!(
                equal(delta, gross - claimed + gap),
                "{name}: {delta:.6} != {:.6} + {gap:.6}",
                gross - claimed
            );
        }
    }
    // Every scenario that ends flat on its own rules has no capped leg, so the
    // exact law is proved on real ground and not only on the one-sided bound.
    assert!(exact >= 6, "only {exact} scenarios reconciled exactly");
}

/// `realised_pnl` as the ledger reports it is already net of every cost, so
/// taking `total_costs` off it again would double-charge them. Both readings are
/// pinned, and the wrong one is shown to be wrong.
#[test]
fn prop_reported_pnl_is_already_net_of_costs() {
    let mut frictions = 0usize;
    for (name, closes, config, currency) in matrix() {
        let run = harness(&closes, config, currency);
        let report = &run.outcome.report;
        let net: f64 = report.trades.iter().map(|trade| trade.realised_pnl).sum();
        let delta = report.ending_capital - report.starting_capital;
        let gross = gross_pnl(&legs(&run));

        assert!(
            equal(delta, net),
            "{name}: net pnl {net:.6} but capital moved {delta:.6}"
        );
        let steps = legs(&run);
        assert!(
            equal(gross - net, paid_costs(&steps)),
            "{name}: gross {gross:.6} net {net:.6} paid {:.6}",
            paid_costs(&steps)
        );
        if report.total_costs > 1.0 {
            frictions += 1;
            assert!(
                !equal(delta, net - report.total_costs),
                "{name}: a net pnl with costs subtracted again would fit {:.6}",
                net - report.total_costs
            );
        }
    }
    assert!(frictions >= 6, "only {frictions} runs paid anything at all");
}

/// A fee charged twice would show as a super-linear response to its own rate:
/// doubling a component must move capital by exactly that much more, never twice
/// as much, and never by a different amount.
#[test]
fn prop_costs_scale_linearly_and_are_never_charged_twice() {
    let closes = dip_and_rebound();
    let zero = harness(&closes, fees(0.0, 0.0, 0.0, 0.0, Some("EUR")), "EUR");
    let steps = legs(&zero);
    let fills = zero.outcome.fills.len();
    assert!(fills >= 2, "the fixture needs a round trip, got {fills}");
    let reference_value: f64 = steps
        .iter()
        .map(|step| step.quantity * step.reference)
        .sum();

    // The capital-delta comparisons below read booked cost as paid cost. Those
    // coincide only while no leg was clamped into its bar range, so pin the
    // precondition rather than assume it.
    assert!(
        steps.iter().all(|step| !step.capped),
        "a clamped leg books more than it pays"
    );

    // Commission is a flat charge per fill event and appears nowhere else.
    let one = harness(&closes, fees(2.0, 0.0, 0.0, 0.0, Some("EUR")), "EUR");
    assert_eq!(one.outcome.report.costs.commission, 2.0 * fills as f64);
    assert_eq!(
        one.outcome
            .fills
            .iter()
            .map(|fill| fill.commission)
            .collect::<Vec<_>>(),
        vec![2.0; fills],
        "commission is not once per fill"
    );
    assert!(equal(
        zero.outcome.report.ending_capital - one.outcome.report.ending_capital,
        2.0 * fills as f64
    ));
    let two = harness(&closes, fees(4.0, 0.0, 0.0, 0.0, Some("EUR")), "EUR");
    assert!(equal(
        zero.outcome.report.ending_capital - two.outcome.report.ending_capital,
        4.0 * fills as f64
    ));
    assert_eq!(
        one.outcome.fills.len(),
        two.outcome.fills.len(),
        "a commission must not change which bars fill"
    );

    // Spread and slippage live in the price only: never also as a cash fee.
    let spread = harness(&closes, fees(0.0, 100.0, 0.0, 0.0, Some("EUR")), "EUR");
    let expected_spread = reference_value * (100.0 / 10_000.0 / 2.0);
    assert!(
        equal(spread.outcome.report.costs.spread_cost, expected_spread),
        "spread {:.6} != half of 100bps of {reference_value:.6}",
        spread.outcome.report.costs.spread_cost
    );
    assert_eq!(spread.outcome.report.costs.slippage_cost, 0.0);
    assert_eq!(spread.outcome.report.costs.commission, 0.0);
    // A leg pays the wedge in its own direction: a buyer above the reference, a
    // seller below it, never both sides charged as if they were buying.
    let spread_steps = legs(&spread);
    for (fill, step) in spread.outcome.fills.iter().zip(spread_steps.iter()) {
        match step.side {
            Side::Buy => assert!(fill.price > step.reference, "{fill:?} {step:?}"),
            Side::Sell => assert!(fill.price <= step.reference, "{fill:?} {step:?}"),
        }
    }
    assert!(equal(
        paid_costs(&spread_steps),
        expected_spread - clamp_gap(&spread_steps)
    ));
    assert!(equal(
        zero.outcome.report.ending_capital - spread.outcome.report.ending_capital,
        paid_costs(&spread_steps)
    ));

    // Linearity in the rate itself: twice the bps is twice the booking, never
    // the square of it, and never the same charge booked a second time.
    let wide = harness(&closes, fees(0.0, 200.0, 0.0, 0.0, Some("EUR")), "EUR");
    assert!(
        equal(wide.outcome.report.costs.spread_cost, 2.0 * expected_spread),
        "{:?} is not twice {:?}",
        wide.outcome.report.costs.spread_cost,
        expected_spread
    );
    assert_eq!(wide.outcome.fills.len(), fills);

    let slip = harness(&closes, fees(0.0, 0.0, 100.0, 0.0, Some("EUR")), "EUR");
    assert_eq!(slip.outcome.report.costs.spread_cost, 0.0);
    let expected_slip = reference_value * (100.0 / 10_000.0);
    assert!(equal(
        slip.outcome.report.costs.slippage_cost,
        expected_slip
    ));
    let slip_steps = legs(&slip);
    assert!(equal(
        zero.outcome.report.ending_capital - slip.outcome.report.ending_capital,
        paid_costs(&slip_steps)
    ));

    // Together they add. A product would be the signature of one being applied to
    // a price that already carries the other.
    let both = harness(&closes, fees(0.0, 100.0, 100.0, 0.0, Some("EUR")), "EUR");
    let additive = expected_spread + expected_slip;
    assert!(
        equal(both.outcome.report.total_costs, additive),
        "compound, not additive: {:?}",
        both.outcome.report.costs
    );
    let both_steps = legs(&both);
    assert!(equal(
        zero.outcome.report.ending_capital - both.outcome.report.ending_capital,
        paid_costs(&both_steps)
    ));
    assert!(paid_costs(&both_steps) <= additive + TOL * additive);

    // The itemisation is the sum of its parts, and no part is negative.
    let costs = both.outcome.report.costs;
    assert!(
        equal(
            costs.total(),
            costs.commission + costs.spread_cost + costs.slippage_cost + costs.fx_fee
        ),
        "{costs:?}"
    );
    for value in [
        costs.commission,
        costs.spread_cost,
        costs.slippage_cost,
        costs.fx_fee,
    ] {
        assert!(value >= 0.0, "{costs:?}");
    }
}

/// FX is a strictly conditional charge. Only an instrument whose currency differs
/// from the account base currency is converted, once, on notional.
#[test]
fn prop_fx_fees_apply_only_to_a_foreign_instrument() {
    let closes = dip_and_rebound();
    let rate = 100.0;

    // Same currency: never any conversion, whatever the configured fee.
    let home = harness(&closes, fees(1.0, 20.0, 10.0, rate, Some("EUR")), "EUR");
    assert_eq!(home.outcome.report.costs.fx_fee, 0.0, "EUR on EUR converts");
    assert!(
        home.outcome.fills.iter().all(|fill| fill.fx_fee == 0.0),
        "{:?}",
        home.outcome.fills
    );
    assert!(
        !home.outcome.report.trades.is_empty(),
        "the domestic fixture has to trade for this to mean anything"
    );

    // Case does not make a currency foreign.
    let lowercase = SimBroker::new(fees(0.0, 0.0, 0.0, 500.0, Some("eur")), 10_000.0).unwrap();
    lowercase
        .submit(&OrderRequest::limit(
            "lowercase",
            SYMBOL,
            Side::Buy,
            10.0,
            10.0,
            TimeValidity::Day,
            "EUR",
            stamp(0),
        ))
        .unwrap();
    let fills = lowercase.push_bar(&deep_bar(2, 10.0));
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].fx_fee, 0.0, "'eur' and 'EUR' are one currency");
    assert_eq!(lowercase.costs().fx_fee, 0.0);

    // No declared base currency: nothing is ever converted.
    let blind = SimBroker::new(fees(0.0, 0.0, 0.0, 500.0, None), 10_000.0).unwrap();
    blind
        .submit(&OrderRequest::limit(
            "no-base",
            SYMBOL,
            Side::Buy,
            10.0,
            10.0,
            TimeValidity::Day,
            "USD",
            stamp(0),
        ))
        .unwrap();
    let fills = blind.push_bar(&deep_bar(2, 10.0));
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].fx_fee, 0.0, "a single currency account converts");
    assert_eq!(blind.costs().fx_fee, 0.0);

    // A real conversion: notional times the rate, once, and never in the price.
    let away = harness(&closes, fees(1.0, 20.0, 10.0, rate, Some("EUR")), "USD");
    let steps = legs(&away);
    assert!(!steps.is_empty());
    let notional: f64 = steps.iter().map(|step| step.quantity * step.executed).sum();
    let expected = notional * (rate / 10_000.0);
    assert!(
        equal(away.outcome.report.costs.fx_fee, expected),
        "fx {:.6} != 100bps of {notional:.6}",
        away.outcome.report.costs.fx_fee
    );
    assert!(
        equal(
            away.outcome.report.costs.fx_fee,
            steps.iter().map(|step| step.fx_fee).sum::<f64>()
        ),
        "the itemisation and the fills disagree"
    );
    assert!(away.outcome.report.costs.fx_fee > 0.0);
    assert_eq!(away.outcome.report.currency, "USD");
    assert_eq!(away.outcome.report.base_currency, "EUR");
    assert!(away
        .outcome
        .fills
        .iter()
        .all(|fill| fill.fx_fee > 0.0 && fill.currency == "USD"));

    // Doubling the rate doubles the bill and moves nothing else.
    let doubled = harness(
        &closes,
        fees(1.0, 20.0, 10.0, 2.0 * rate, Some("EUR")),
        "USD",
    );
    assert!(equal(
        doubled.outcome.report.costs.fx_fee,
        2.0 * away.outcome.report.costs.fx_fee
    ));
    assert_eq!(doubled.outcome.fills.len(), away.outcome.fills.len());
    for (thin, fat) in away.outcome.fills.iter().zip(doubled.outcome.fills.iter()) {
        assert_eq!(thin.price, fat.price, "the fx fee leaked into the price");
        assert_eq!(thin.quantity, fat.quantity);
        assert!(fat.fx_fee > thin.fx_fee, "{thin:?} {fat:?}");
    }
    assert!(equal(
        away.outcome.report.ending_capital - doubled.outcome.report.ending_capital,
        away.outcome.report.costs.fx_fee
    ));

    // The quoted conversion rate translates exposure only. It is not a second
    // currency application, so no value of it can move a single euro of cash.
    for quoted in [0.5, 0.9, 1.7] {
        let mut setup = setup_for("USD", fees(1.0, 20.0, 10.0, rate, Some("EUR")));
        setup.fx_rate_to_base = Some(quoted);
        let priced = Run {
            bars: bars_of_symbol(&setup.symbol, &closes),
            config: setup.sim.clone(),
            outcome: replay(&setup, &bars_of_symbol(&setup.symbol, &closes)),
        };
        assert!(
            equal(
                priced.outcome.report.ending_capital,
                away.outcome.report.ending_capital
            ),
            "the quoted rate {quoted} moved capital"
        );
        assert_eq!(
            priced
                .outcome
                .fills
                .iter()
                .map(|fill| bits(fill.price))
                .collect::<Vec<_>>(),
            away.outcome
                .fills
                .iter()
                .map(|fill| bits(fill.price))
                .collect::<Vec<_>>()
        );
    }
}

/// The session close is a mark, not a trade: it pins the exit to the last close,
/// it is not counted as market history and it leaves nothing resting.
#[test]
fn prop_a_pinned_session_close_still_closes_the_book() {
    let run = harness(
        &dip_and_cut(),
        fees(1.0, 20.0, 10.0, 0.0, Some("EUR")),
        "EUR",
    );
    let report = &run.outcome.report;
    assert!(report.session_forced_closed);
    assert!(report.final_positions.is_empty());
    assert!(run
        .outcome
        .orders
        .iter()
        .all(|order| order.state.is_terminal()));
    let last = run.bars.last().expect("bars");
    let order_of: HashMap<&str, &OrderStatus> = run
        .outcome
        .orders
        .iter()
        .map(|order| (order.order_id.as_str(), order))
        .collect();
    let pinned: Vec<&Fill> = run
        .outcome
        .fills
        .iter()
        .filter(|fill| is_liquidation(order_of[fill.order_id.as_str()]))
        .collect();
    assert_eq!(pinned.len(), 1, "{:?}", run.outcome.fills);
    assert_eq!(
        pinned[0].price, last.close,
        "the close must pin to the mark"
    );
    assert_eq!(pinned[0].side, Side::Sell);
    assert_eq!(report.bars_observed, run.bars.len());
    assert_eq!(report.entries_filled, 1);
    assert!(report.trades.last().expect("a trade").forced);
    assert!(report
        .trades
        .iter()
        .filter(|trade| !trade.forced)
        .all(|trade| trade.closed_at < last.timestamp));

    // The pinned leg is the only place the itemisation can exceed what was paid,
    // and the conservation test attributes that gap explicitly.
    let steps = legs(&run);
    assert_eq!(steps.iter().filter(|step| step.capped).count(), 1);
    assert!(booked_costs(&steps) >= paid_costs(&steps));
    assert_eq!(
        run.outcome
            .fills
            .iter()
            .map(|fill| bits(fill.price))
            .collect::<Vec<_>>()
            .last(),
        Some(&bits(last.close))
    );
}

// ---------------------------------------------------------------------------
// guards against proving nothing
// ---------------------------------------------------------------------------

/// None of the clauses above can pass on an empty or unstable run: the same bars
/// in the same order must give the same report bit for bit, and every fixture
/// must actually trade, pay fees and close its book.
#[test]
fn prop_the_property_is_not_being_proved_about_nothing() {
    let mut traded = 0usize;
    let mut paying = 0usize;
    for (name, closes, config, currency) in matrix() {
        let first = harness(&closes, config.clone(), currency);
        let again = harness(&closes, config, currency);
        assert_eq!(
            fingerprint_of(&first.outcome),
            fingerprint_of(&again.outcome),
            "{name} is not repeatable"
        );
        let report = &first.outcome.report;
        assert_eq!(report.mode, ExecutionMode::Backtest, "{name}");
        assert!(
            !first.outcome.fills.is_empty(),
            "{name} never filled anything"
        );
        assert!(report.entries_filled >= 1, "{name} never opened a position");
        assert!(
            first
                .outcome
                .orders
                .iter()
                .any(|order| !is_liquidation(order)),
            "{name} never signalled anything"
        );
        assert!(report.final_positions.is_empty(), "{name} ended open");
        traded += 1;
        paying += usize::from(report.total_costs > 0.0);
    }
    assert_eq!(traded, matrix().len());
    assert!(paying >= matrix().len() - 4, "only {paying} runs paid fees");
}

fn fingerprint_of(outcome: &BacktestOutcome) -> String {
    let report = &outcome.report;
    let scalars = [
        report.starting_capital,
        report.ending_capital,
        report.total_return,
        report.max_drawdown,
        report.sharpe_ratio,
        report.benchmark_return,
        report.total_costs,
        report.costs.commission,
        report.costs.spread_cost,
        report.costs.slippage_cost,
        report.costs.fx_fee,
    ];
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        report.bars_observed,
        report.trade_count,
        report.entries_filled,
        report.orders_submitted,
        report.rejected_candidates,
        report.observations_recorded,
        report.winning_trades,
        scalars.map(bits).join(","),
        outcome
            .fills
            .iter()
            .map(|fill| format!(
                "{}{}{}{}{}",
                fill.fill_id,
                bits(fill.price),
                bits(fill.quantity),
                bits(fill.commission),
                bits(fill.fx_fee)
            ))
            .collect::<Vec<_>>()
            .join(";"),
        outcome
            .orders
            .iter()
            .map(|order| format!(
                "{}{:?}{}",
                order.order_id,
                order.state,
                bits(order.filled_quantity)
            ))
            .collect::<Vec<_>>()
            .join(";"),
        outcome
            .daily_log
            .iter()
            .map(|entry| format!("{}{}{}", entry.day, bits(entry.ending_capital), entry.notes))
            .collect::<Vec<_>>()
            .join(";"),
    )
}
