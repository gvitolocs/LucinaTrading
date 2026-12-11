//! The edge check as a backtest actually meets it: wired into `run`, never bolted
//! on beside it. Every assertion here is about the report a caller receives.

use std::collections::HashMap;

use chrono::{TimeZone, Utc};
use lucina_trading_core::{Bar, CapitalPolicy, RiskEngine, ShutdownPolicy};
use lucina_trading_strategy::backtest::edge::{EdgeConfig, Verdict};
use lucina_trading_strategy::{
    run, synthetic_bars, BacktestOutcome, BacktestReport, BacktestSetup, BnfStrategy,
};

fn bars(closes: &[f64]) -> Vec<Bar> {
    let base = Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap();
    closes
        .iter()
        .enumerate()
        .map(|(index, close)| {
            Bar::new(
                "VWCEd_EQ",
                base + chrono::Duration::days(index as i64),
                close * 0.995,
                close * 1.02,
                close * 0.9,
                *close,
                2_000_000.0,
                None::<String>,
            )
        })
        .collect()
}

fn policy(capital: f64) -> CapitalPolicy {
    CapitalPolicy {
        base_currency: Some("EUR".to_string()),
        experimental_capital: Some(capital),
        maximum_position_size: Some(capital),
        maximum_daily_loss: Some(capital),
        maximum_total_loss: Some(capital),
        maximum_portfolio_exposure: Some(capital),
        maximum_sector_exposure: Some(capital),
        maximum_order_frequency_per_day: Some(50),
        minimum_liquidity_daily_volume: Some(100_000.0),
        maximum_spread_bps: Some(200.0),
        authorized_instruments: vec!["VWCEd_EQ".to_string()],
        fractional_instruments: Vec::new(),
        fractional_quantity_step: None,
        sector_map: HashMap::from([("VWCEd_EQ".to_string(), "fund".to_string())]),
        allow_leverage: false,
        live_authorized: false,
        shutdown_policy: ShutdownPolicy::HoldExisting,
    }
}

fn backtest(series: &[Bar], setup: &BacktestSetup) -> BacktestOutcome {
    let capital = setup.starting_capital;
    let policy = policy(capital);
    let engine = RiskEngine::new(policy.clone());
    run(
        setup,
        &policy,
        &engine,
        &BnfStrategy::baseline(),
        series,
        None,
    )
    .expect("the run itself must not fail because of the edge check")
}

fn judgeable_setup() -> BacktestSetup {
    BacktestSetup::new("VWCEd_EQ", 10_000.0)
}

#[test]
fn a_normal_run_carries_an_edge_and_no_apology() {
    let series = synthetic_bars("VWCEd_EQ", 400, 7);
    let report = &backtest(&series, &judgeable_setup()).report;
    assert_eq!(
        report.edge.is_some(),
        report.edge_unavailable.is_none(),
        "exactly one of the two, never both: {:?}",
        report.edge_unavailable
    );
    let edge = report.edge.as_ref().expect("400 daily bars are judgeable");
    assert_eq!(edge.n_obs, report.bars_observed, "one return per bar");
    assert!(edge.n_obs >= 60);
    assert!(
        (edge.sharpe - report.sharpe_ratio).abs() <= 1e-9 * report.sharpe_ratio.abs().max(1.0),
        "the check and the headline must measure the same curve: {} vs {}",
        edge.sharpe,
        report.sharpe_ratio
    );
    assert!(!edge.reasons.is_empty());
    assert!(matches!(
        edge.verdict,
        Verdict::NoEvidence | Verdict::Promising | Verdict::LooksReal
    ));
    assert!(edge.es_historical >= edge.var_historical);
    assert!(edge.es_parametric >= edge.var_parametric);
}

#[test]
fn a_curve_that_never_moves_is_explained_rather_than_judged() {
    let flat = [100.0f64; 200];
    let report = &backtest(&bars(&flat), &judgeable_setup()).report;
    assert!(report.edge.is_none(), "{:?}", report.edge);
    let note = report.edge_unavailable.as_ref().unwrap();
    assert!(note.contains("never moves"), "{note}");
    assert_eq!(
        report.sharpe_ratio, 0.0,
        "the old numbers stay as they were"
    );
}

#[test]
fn a_run_too_short_for_a_verdict_says_so() {
    let series = synthetic_bars("VWCEd_EQ", 8, 7);
    let report = &backtest(&series, &judgeable_setup()).report;
    assert!(report.edge.is_none(), "{:?}", report.edge);
    let note = report.edge_unavailable.as_ref().unwrap();
    assert!(note.contains("too few observations"), "{note}");
}

#[test]
fn a_bad_edge_config_is_reported_on_the_page() {
    let series = synthetic_bars("VWCEd_EQ", 400, 7);
    let setup = judgeable_setup().with_edge(EdgeConfig {
        n_trials: 0,
        ..EdgeConfig::default()
    });
    let report = &backtest(&series, &setup).report;
    assert!(report.edge.is_none(), "{:?}", report.edge);
    let note = report.edge_unavailable.as_ref().unwrap();
    assert!(note.contains("n_trials"), "{note}");
}

#[test]
fn the_trials_setting_changes_the_verdict_not_the_pnl() {
    let series = synthetic_bars("VWCEd_EQ", 400, 7);
    let plain = backtest(&series, &judgeable_setup()).report;
    let hunted = backtest(
        &series,
        &judgeable_setup().with_edge(EdgeConfig {
            n_trials: 500,
            ..EdgeConfig::default()
        }),
    )
    .report;
    assert_eq!(plain.ending_capital, hunted.ending_capital);
    assert_eq!(plain.sharpe_ratio, hunted.sharpe_ratio);
    let deflated = hunted.edge.as_ref().unwrap();
    assert!(deflated.dsr.is_some(), "500 trials must deflate");
    assert_eq!(plain.edge.as_ref().unwrap().dsr, None);
    assert!(deflated.dsr.unwrap() < deflated.psr);
}

#[test]
fn the_edge_block_travels_with_the_report_json() {
    let report = backtest(&synthetic_bars("VWCEd_EQ", 400, 7), &judgeable_setup()).report;
    let mut json = serde_json::to_value(&report).unwrap();
    let edge = json["edge"].clone();
    for field in [
        "n_obs",
        "n_trials",
        "sharpe",
        "psr",
        "dsr",
        "min_track_record",
        "max_drawdown",
        "longest_drawdown_periods",
        "var_historical",
        "es_historical",
        "var_parametric",
        "es_parametric",
        "skew",
        "kurtosis",
        "kelly_full",
        "kelly_half",
        "verdict",
        "reasons",
    ] {
        assert!(edge.get(field).is_some(), "json lost edge.{field}: {edge}");
    }
    assert_eq!(edge["n_trials"], 1);
    assert_eq!(edge["verdict"], "no_evidence", "{edge}");
    assert_eq!(
        report.edge.as_ref().unwrap().verdict.as_str(),
        "no evidence of edge"
    );

    let read: BacktestReport = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(read.symbol, report.symbol);
    assert_eq!(read.trade_count, report.trade_count);
    assert_eq!(
        read.edge.as_ref().unwrap().reasons,
        report.edge.as_ref().unwrap().reasons
    );

    // Reports archived before the check existed still read, and an absent edge
    // leaves no keys behind.
    json.as_object_mut().unwrap().remove("edge");
    let legacy: BacktestReport = serde_json::from_value(json).unwrap();
    assert!(legacy.edge.is_none());
    assert!(legacy.edge_unavailable.is_none());
    let motionless = [100.0f64; 200];
    let flat =
        serde_json::to_value(&backtest(&bars(&motionless), &judgeable_setup()).report).unwrap();
    assert!(
        flat.get("edge").is_none(),
        "skip_serializing_if lapsed: {flat}"
    );
    assert!(flat["edge_unavailable"].is_string());
}

#[test]
fn the_headline_keeps_its_words_and_appends_the_verdict() {
    let report = backtest(&synthetic_bars("VWCEd_EQ", 400, 7), &judgeable_setup()).report;
    let before = format!(
        "{} {} over {} bars: {:.2}% vs benchmark {:.2}% (excess {:.2}%), {} trades, {:.2}% won, max drawdown {:.2}%, Sharpe {:.2}, costs {:.4}",
        report.mode.as_str(),
        report.symbol,
        report.bars_observed,
        report.total_return * 100.0,
        report.benchmark_return * 100.0,
        report.excess_over_benchmark * 100.0,
        report.trade_count,
        report.win_rate * 100.0,
        report.max_drawdown * 100.0,
        report.sharpe_ratio,
        report.total_costs
    );
    let line = report.headline();
    assert!(
        line.starts_with(&before),
        "headline changed shape:\n{line}\n{before}"
    );
    assert_eq!(
        line,
        format!("{}, {}", before, report.edge.as_ref().unwrap().summary())
    );
    assert!(line.contains("edge: "), "{line}");
}
