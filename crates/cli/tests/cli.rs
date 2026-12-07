//! End-to-end tests for the `lucina-trading` binary.
//!
//! These run the compiled executable the way an operator would, so argument
//! parsing, exit codes, stdout shape and the absence of any live trading surface
//! are all covered outside the unit tests.

use std::path::Path;
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_lucina-trading");

fn invoke(dir: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("HOME", dir)
        .env("TMPDIR", dir)
        .env("XDG_RUNTIME_DIR", dir.join("xdg-nonexistent"))
        .output()
        .expect("the binary runs")
}

fn stdout(dir: &Path, args: &[&str]) -> (String, String, bool) {
    let output = invoke(dir, args);
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

/// A policy with real numbers, written into the test's own directory.
fn funded_policy(dir: &Path) -> String {
    let path = dir.join("policy.toml");
    std::fs::write(
        &path,
        r#"
base_currency = "EUR"
experimental_capital = 2000.0
maximum_position_size = 500.0
maximum_daily_loss = 50.0
maximum_total_loss = 200.0
maximum_portfolio_exposure = 1500.0
maximum_order_frequency_per_day = 25
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 60.0
allow_leverage = false
live_authorized = false
authorized_instruments = ["VWCEd_EQ", "SAPd_EQ", "ASMLa_EQ"]
shutdown_policy = "hold-existing"
"#,
    )
    .unwrap();
    path.to_string_lossy().into_owned()
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn help_lists_the_phase_one_surface_and_no_live_command() {
    let dir = tempfile::TempDir::new().unwrap();
    let (out, err, ok) = stdout(dir.path(), &["--help"]);
    assert!(ok, "{err}");
    let text = format!("{out}{err}");
    for command in [
        "status",
        "ingest-csv",
        "ingest-eu",
        "report",
        "backtest",
        "paper-check",
        "paper-cycle",
    ] {
        assert!(text.contains(command), "missing {command} in\n{text}");
    }
    let lowered = text.to_ascii_lowercase();
    for forbidden in [
        "live-order",
        "place-live",
        "withdraw",
        "deposit",
        "transfer",
    ] {
        assert!(
            !lowered.contains(forbidden),
            "the CLI must not expose {forbidden}"
        );
    }
}

#[test]
fn every_subcommand_documents_its_flags() {
    let dir = tempfile::TempDir::new().unwrap();
    let cases: [(&str, &[&str]); 7] = [
        ("status", &["--policy", "--mybook", "--journal"]),
        ("ingest-csv", &["--symbol", "--input", "--mybook"]),
        ("report", &["--policy", "--mybook", "--journal"]),
        (
            "ingest-eu",
            &["--symbols", "--range", "--map", "--base-url", "--mybook"],
        ),
        (
            "backtest",
            &[
                "--symbol",
                "--policy",
                "--benchmark",
                "--synthetic-demo",
                "--journal",
            ],
        ),
        ("paper-check", &["--policy", "--secrets-dir"]),
        (
            "paper-cycle",
            &["--symbol", "--ticker", "--policy", "--dry-run"],
        ),
    ];
    for (command, flags) in cases {
        let (out, err, ok) = stdout(dir.path(), &[command, "--help"]);
        assert!(ok, "{command}: {err}");
        let text = format!("{out}{err}");
        for flag in flags {
            assert!(text.contains(flag), "{command} --help lacks {flag}");
        }
    }
}

#[test]
fn status_reads_the_repository_template_and_refuses_live() {
    let dir = tempfile::TempDir::new().unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/policy.example.toml");
    let template = std::fs::read_to_string(&repo)
        .unwrap_or_else(|error| panic!("{} must be readable: {error}", repo.display()));
    let policy = write(dir.path(), "template.toml", &template);

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "status",
            "--policy",
            &policy,
            "--mybook",
            &dir.path().join("mybook").to_string_lossy(),
            "--journal",
            &dir.path().join("journal.db").to_string_lossy(),
        ],
    );
    assert!(ok, "{err}");
    let text = format!("{out}{err}");
    assert!(text.contains("gpu window"), "{text}");
    assert!(text.contains("Europe/Copenhagen"), "{text}");
    assert!(text.contains("mybook"), "{text}");
    assert!(text.contains("UNAVAILABLE"), "{text}");
    assert!(text.contains("journal"), "{text}");
    assert!(text.contains("backtest accepted"), "{text}");
    assert!(text.contains("live     refused"), "{text}");
    assert!(
        text.contains("experimental_capital must be set explicitly for LIVE"),
        "the template must explain why LIVE is gated: {text}"
    );
    assert!(text.contains("live_authorized = false"), "{text}");
    assert!(
        !text.contains("secret"),
        "secrets must never appear: {text}"
    );
}

#[test]
fn status_reports_an_open_window_and_a_writable_archive() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "status",
            "--mybook",
            &mybook.to_string_lossy(),
            "--journal",
            &dir.path().join("journal.db").to_string_lossy(),
        ],
    );
    assert!(ok, "{err}");
    let text = format!("{out}{err}");
    assert!(
        text.contains("gpu window     OPEN") || text.contains("gpu window     closed"),
        "{text}"
    );
    assert!(text.contains("nothing archived yet"), "{text}");
    assert!(!text.contains("UNAVAILABLE"), "{text}");
}

#[test]
fn csv_ingest_feeds_a_backtest_through_the_journal() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    let journal = dir.path().join("journal.db");
    let policy = funded_policy(dir.path());

    let mut rows = String::from("date,open,high,low,close,volume\n");
    let base = chrono::NaiveDate::from_ymd_opt(2025, 1, 2).unwrap();
    for index in 0..90 {
        let dip = (index as f64 / 6.0).sin() * 12.0;
        let close = 120.0 + dip;
        rows.push_str(&format!(
            "{},{o:.2},{h:.2},{l:.2},{close:.2},900000\n",
            (base + chrono::Duration::days(index)).format("%Y-%m-%d"),
            o = close + 0.4,
            h = close + 1.2,
            l = close - 1.2,
        ));
    }
    let csv = write(dir.path(), "vwce.csv", &rows);

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-csv",
            "--symbol",
            "VWCEd_EQ",
            "--input",
            &csv,
            "--currency",
            "EUR",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("90 rows"), "{out}");
    assert!(out.contains("90 now stored"), "{out}");
    assert!(Path::new(&mybook).join("market-data").exists());

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal.to_string_lossy(),
            "--commission-per-order",
            "1.0",
            "--spread-bps",
            "12",
            "--json",
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {out}"));
    assert_eq!(report["command"], "backtest");
    assert_eq!(report["data_source"], "mybook-parquet");
    assert_eq!(report["report"]["mode"], "backtest");
    assert_eq!(report["report"]["starting_capital"], 2000.0);
    assert_eq!(report["report"]["bars_observed"], 90);
    assert!(report["report"]["cash_return"].as_f64() == Some(0.0));
    assert!(journal.exists());

    // A second run must reproduce the same numbers, and the journal keeps growing.
    let (again, err, ok) = stdout(
        dir.path(),
        &[
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal.to_string_lossy(),
            "--commission-per-order",
            "1.0",
            "--spread-bps",
            "12",
            "--json",
        ],
    );
    assert!(ok, "{err}");
    let replay: serde_json::Value = serde_json::from_str(&again).unwrap();
    assert_eq!(
        replay["report"], report["report"],
        "backtests are deterministic"
    );
}

#[test]
fn the_template_policy_refuses_to_invent_capital() {
    let dir = tempfile::TempDir::new().unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/policy.example.toml");
    let template = std::fs::read_to_string(&repo).unwrap();
    let policy = write(dir.path(), "template.toml", &template);
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook.to_string_lossy(),
            "--journal",
            &dir.path().join("journal.db").to_string_lossy(),
            "--synthetic-demo",
        ],
    );
    assert!(!ok, "a policy without capital must not run: {out}");
    assert!(err.contains("experimental_capital"), "{err}");
    assert!(!dir.path().join("journal.db").exists(), "{out}");
}

#[test]
fn a_malformed_csv_is_rejected_with_the_offending_line() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let csv = write(
        dir.path(),
        "broken.csv",
        "date,open,high,low,close,volume\n2025-01-02,100,101,99,100.5,50000\n2025-01-03,100.5,notanumber,99,100,50000\n",
    );

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-csv",
            "--symbol",
            "SAPd_EQ",
            "--input",
            &csv,
            "--mybook",
            &mybook.to_string_lossy(),
        ],
    );
    assert!(!ok, "{out}");
    assert!(err.contains("line 3"), "{err}");
    assert!(err.contains("not a number"), "{err}");
}

#[test]
fn missing_credentials_fail_cleanly_and_never_leak_them() {
    let dir = tempfile::TempDir::new().unwrap();
    let secrets = dir.path().join("secrets");
    std::fs::create_dir_all(&secrets).unwrap();
    std::fs::write(secrets.join("trading212-api-key"), "SUPERSECRETKEYVALUE").unwrap();
    std::fs::write(secrets.join("trading212-api-secret"), "SUPERSECRETSECRET").unwrap();

    let (out, err, ok) = stdout(
        dir.path(),
        &["paper-check", "--secrets-dir", &secrets.to_string_lossy()],
    );
    // No network is available to these tests, so either the credentials are
    // refused or the request fails; what must never happen is a leak.
    let text = format!("{out}{err}");
    assert!(!ok || !text.contains("SUPERSECRET"));
    assert!(!text.contains("SUPERSECRET"), "credentials leaked: {text}");
    assert!(
        !out.contains("[REDACTED]") || err.contains("[REDACTED]"),
        "either the client says nothing or it says REDACTED"
    );

    let policy = funded_policy(dir.path());
    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "paper-cycle",
            "--symbol",
            "VWCEd_EQ",
            "--ticker",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--dry-run",
        ],
    );
    assert!(!ok);
    assert!(
        err.contains("credentials") || err.contains("MyBook") || err.contains("bars"),
        "{err}"
    );
    assert!(!err.contains("SUPERSECRET"), "credentials leaked: {err}");
}

#[test]
fn unknown_arguments_are_rejected_and_there_is_no_live_subcommand() {
    let dir = tempfile::TempDir::new().unwrap();
    let cases: [&[&str]; 4] = [
        &["trade", "--symbol", "VWCEd_EQ"],
        &["live", "buy", "VWCEd_EQ"],
        &["withdraw"],
        &["backtest", "--symbol", "VWCEd_EQ"],
    ];
    for args in cases {
        let (_, _, ok) = stdout(dir.path(), args);
        assert!(!ok, "`{args:?}` must not be accepted");
    }
}

#[test]
fn the_journal_path_honours_the_environment() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
    let journal = dir.path().join("from-env.db");

    let output = Command::new(BIN)
        .args([
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook.to_string_lossy(),
            "--synthetic-demo",
            "--bars",
            "120",
        ])
        .current_dir(dir.path())
        .env_clear()
        .env("HOME", dir.path())
        .env("TMPDIR", dir.path())
        .env("LUCINA_JOURNAL_PATH", &journal)
        .output()
        .expect("the binary runs");
    let out = String::from_utf8_lossy(&output.stdout).into_owned();
    let err = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{err}");
    assert!(out.contains("journal        "), "{out}");
    assert!(out.contains("from-env.db"), "{out}");
    assert!(journal.exists(), "the environment path must be used");
    assert!(
        !dir.path().join("lucina-journal.db").exists(),
        "the default must not be written when the environment names a path"
    );
}

/// Six months of daily candles would be 126 rows; three is enough to prove the
/// shape, and one null candle proves the fetcher does not archive garbage.
fn chart_document() -> serde_json::Value {
    serde_json::json!({
        "chart": {
            "result": [{
                "timestamp": [1750032000, 1750118400, 1750204800],
                "indicators": { "quote": [{
                    "open":  [112.0, 113.0, null],
                    "high":  [113.5, 114.5, 115.5],
                    "low":   [111.0, 112.0, 113.0],
                    "close": [112.4, 113.4, 114.4],
                    "volume": [1200000.0, 1400000.0, 900000.0]
                }] },
                "meta": { "currency": "USD", "symbol": "VWCE.DE" }
            }],
            "error": null
        }
    })
}

#[tokio::test]
async fn ingest_eu_archives_chart_bars_incrementally() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v8/finance/chart/VWCE.DE"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(chart_document()))
        // Fetched twice on purpose: the second, machine-readable run must add
        // nothing to an archive that already holds the same window.
        .expect(2)
        .mount(&server)
        .await;

    let base = server.uri();
    let mybook_arg = mybook.to_string_lossy().into_owned();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-eu",
            "--symbols",
            "VWCEd_EQ",
            "--range",
            "6mo",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    // The null-open candle never reaches the archive; two of three do.
    assert!(out.contains("2 bars"), "{out}");
    assert!(out.contains("2 new"), "{out}");
    assert!(out.contains("1 skipped"), "{out}");
    assert!(out.contains("2025-06-16"), "{out}");
    let parquet = mybook
        .join("market-data")
        .join("equities")
        .join("VWCEd_EQ.parquet");
    assert!(parquet.exists(), "{out}");

    let (json_out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "ingest-eu",
            "--symbols",
            "VWCEd_EQ",
            "--range",
            "6mo",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&json_out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {json_out}"));
    assert_eq!(report["command"], "ingest-eu");
    assert_eq!(report["symbols"][0]["ticker"], "VWCEd_EQ");
    assert_eq!(report["symbols"][0]["yahoo_symbol"], "VWCE.DE");
    // Re-running the same window adds nothing: the upsert is incremental.
    assert_eq!(report["symbols"][0]["bars_added"], 0);
    assert_eq!(report["symbols"][0]["bars_stored"], 2);
    assert_eq!(report["bars_added"], 0);
    // The currency comes from the instrument table (XETRA, EUR), not from the
    // chart host's `meta.currency`, which said USD here.
    assert_eq!(report["symbols"][0]["currency"], "EUR");
    assert_eq!(report["symbols"][0]["bars_skipped"], 1);
}

#[test]
fn ingest_eu_refuses_an_unmapped_ticker_and_an_unsupported_range() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    let (out, err, ok) = stdout(
        dir.path(),
        &["ingest-eu", "--symbols", "TSLA_US", "--mybook", &mybook_arg],
    );
    assert!(!ok, "{out}");
    assert!(
        format!("{out}{err}").contains("EU mapping table"),
        "{out}{err}"
    );

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-eu",
            "--range",
            "5min",
            "--base-url",
            "http://127.0.0.1:9",
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(!ok, "{out}");
    assert!(format!("{out}{err}").contains("range"), "{out}{err}");
}

#[tokio::test]
async fn ingest_eu_overrides_the_mapping_and_reports_a_partial_run() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v8/finance/chart/SAPX.DE"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(chart_document()))
        .mount(&server)
        .await;
    // The second requested instrument is refused outright, so the run must be
    // partial rather than a hard failure: one bad listing cannot cost the rest.
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v8/finance/chart/ASML.AS"))
        .respond_with(wiremock::ResponseTemplate::new(403).set_body_string("Forbidden"))
        .expect(1)
        .mount(&server)
        .await;

    let base = server.uri();
    let mybook_arg = mybook.to_string_lossy().into_owned();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-eu",
            "--symbols",
            "SAPd_EQ,ASMLa_EQ",
            "--map",
            "SAPd_EQ:SAPX.DE:EUR:XETRA",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    let sap = out
        .lines()
        .find(|line| line.starts_with("SAPd_EQ"))
        .unwrap_or_else(|| panic!("no row for SAPd_EQ in {out}"));
    assert!(sap.contains("2 bars") && sap.contains("1 skipped"), "{sap}");
    let asml = out
        .lines()
        .find(|line| line.starts_with("ASMLa_EQ"))
        .unwrap_or_else(|| panic!("no row for ASMLa_EQ in {out}"));
    assert!(asml.contains("FAILED") && asml.contains("403"), "{asml}");
    let partial = out
        .lines()
        .find(|line| line.starts_with("partial"))
        .unwrap_or_else(|| panic!("a partial run must say so: {out}"));
    assert!(partial.contains("1/2"), "{partial}");
    // The override is what repointed the ticker, and it is the reason the
    // SAPX.DE route was called instead of SAP.DE.
    let called: Vec<String> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|request| request.url.path().to_string())
        .collect();
    assert!(
        called
            .iter()
            .any(|url| url.starts_with("/v8/finance/chart/SAPX.DE")),
        "{called:?}"
    );
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------

use chrono::{TimeZone, Utc};
use lucina_trading_core::{
    DailyLogEntry, ExecutionMode, Fill, MarketObservation, OrderState, OrderStatus, OrderType,
    Position, RejectionCode, RejectionReason, Side, TimeValidity, TradeCandidate,
};
use lucina_trading_storage::Journal;

fn observed(hour: u32) -> chrono::DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 7, hour, 0, 0).unwrap()
}

/// A paper journal that already traded: a held position with its rationale, an
/// closed round trip, one refused candidate and one untouched instrument.
fn seed_paper_journal(dir: &Path) -> String {
    let path = dir.join("lucina.db");
    let journal = Journal::open(&path).expect("journal opens");
    journal
        .record_order_with_rationale(
            ExecutionMode::Paper,
            &OrderStatus {
                order_id: "o-1".to_string(),
                client_order_id: Some("cid-1".to_string()),
                symbol: "VWCEd_EQ".to_string(),
                side: Side::Buy,
                order_type: OrderType::Limit,
                time_validity: TimeValidity::Day,
                currency: "EUR".to_string(),
                requested_quantity: 2.0,
                filled_quantity: 2.0,
                limit_price: Some(112.4),
                average_fill_price: Some(112.4),
                state: OrderState::Filled,
                status_message: None,
                created_at: observed(9),
                updated_at: observed(9),
            },
            Some("25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR"),
        )
        .expect("order journaled");
    journal
        .record_fill(
            ExecutionMode::Paper,
            &Fill {
                fill_id: "f-1".to_string(),
                order_id: "o-1".to_string(),
                symbol: "VWCEd_EQ".to_string(),
                side: Side::Buy,
                quantity: 2.0,
                price: 112.4,
                commission: 1.0,
                fx_fee: 0.0,
                currency: "EUR".to_string(),
                timestamp: observed(9),
            },
        )
        .expect("fill journaled");
    journal
        .record_order_with_rationale(
            ExecutionMode::Paper,
            &OrderStatus {
                order_id: "o-2".to_string(),
                client_order_id: Some("cid-2".to_string()),
                symbol: "SAPd_EQ".to_string(),
                side: Side::Sell,
                order_type: OrderType::Limit,
                time_validity: TimeValidity::Day,
                currency: "EUR".to_string(),
                requested_quantity: 1.0,
                filled_quantity: 1.0,
                limit_price: Some(96.0),
                average_fill_price: Some(96.0),
                state: OrderState::Filled,
                status_message: None,
                created_at: observed(9),
                updated_at: observed(9),
            },
            Some("stop 7% breached at 96.0000 against a 103.0000 average cost; exit"),
        )
        .expect("exit journaled");
    for (id, symbol, side, quantity, price, commission, day) in [
        ("f-2", "SAPd_EQ", Side::Buy, 1.0, 100.0, 0.5, 4),
        ("f-3", "SAPd_EQ", Side::Sell, 1.0, 96.0, 0.5, 7),
    ] {
        journal
            .record_fill(
                ExecutionMode::Paper,
                &Fill {
                    fill_id: id.to_string(),
                    order_id: format!("o-{id}"),
                    symbol: symbol.to_string(),
                    side,
                    quantity,
                    price,
                    commission,
                    fx_fee: 0.0,
                    currency: "EUR".to_string(),
                    timestamp: Utc.with_ymd_and_hms(2026, 12, day, 9, 0, 0).unwrap(),
                },
            )
            .expect("exit fills journaled");
    }
    journal
        .record_rejected_candidate(
            &TradeCandidate {
                candidate_id: "c-1".to_string(),
                symbol: "SAPd_EQ".to_string(),
                side: Side::Buy,
                quantity: 1.0,
                limit_price: 180.0,
                expected_notional: 180.0,
                currency: "EUR".to_string(),
                sma: 190.0,
                divergence: -0.0526,
                rationale: "dip detected".to_string(),
                created_at: observed(9),
                mode: ExecutionMode::Paper,
            },
            &[RejectionReason::new(
                RejectionCode::SpreadAboveMaximum,
                "spread 31.2 bps > 25.0 bps max",
            )],
        )
        .expect("rejection journaled");
    journal
        .record_observation(&MarketObservation {
            symbol: "ASMLa_EQ".to_string(),
            observed_at: observed(9),
            last_price: 700.0,
            bid: None,
            ask: None,
            spread_bps: Some(12.0),
            daily_volume: 120_000.0,
            sma: Some(720.0),
            divergence: Some(-0.0278),
            mode: ExecutionMode::Paper,
        })
        .expect("observation journaled");
    journal
        .upsert_position(
            &Position {
                symbol: "VWCEd_EQ".to_string(),
                quantity: 2.0,
                average_price: 112.4,
                current_price: Some(113.0),
                market_value: 226.0,
                unrealised_pnl: 1.2,
                currency: "EUR".to_string(),
            },
            observed(9),
        )
        .expect("position mirrored");
    journal
        .record_daily_log(
            &DailyLogEntry {
                day: chrono::NaiveDate::from_ymd_opt(2026, 11, 2).unwrap(),
                mode: ExecutionMode::Paper,
                starting_capital: 2000.0,
                ending_capital: 2000.0,
                realised_pnl: 0.0,
                unrealised_pnl: 0.0,
                commission_total: 1.0,
                fx_fee_total: 0.0,
                orders_submitted: 1,
                orders_filled: 1,
                candidates_rejected: 1,
                gpu_window_open_at_log: true,
                notes: "seed".to_string(),
            },
            observed(9),
        )
        .expect("day logged");
    journal.checkpoint().expect("checkpointed");
    drop(journal);
    path.to_string_lossy().into_owned()
}

/// Benchmark bars in the archive, through the supported ingest path.
fn seed_benchmark(dir: &Path) -> String {
    let root = dir.join("mybook");
    std::fs::create_dir_all(&root).expect("archive root");
    let csv = write(
        dir,
        "vwce.csv",
        "date,open,high,low,close,volume\n2026-06-02,100.0,100.5,99.5,100.0,120000\n2026-06-03,100.0,103.5,100.0,103.1,140000\n",
    );
    let (out, err, ok) = stdout(
        dir,
        &[
            "ingest-csv",
            "--symbol",
            "VWCEd_EQ",
            "--input",
            &csv,
            "--currency",
            "EUR",
            "--mybook",
            &root.to_string_lossy(),
        ],
    );
    assert!(ok, "{err}\n{out}");
    root.to_string_lossy().into_owned()
}

#[test]
fn report_answers_when_nothing_is_ready() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "report",
            "--mybook",
            &mybook.to_string_lossy(),
            "--journal",
            &dir.path().join("lucina.db").to_string_lossy(),
        ],
    );
    assert!(ok, "{err}");
    // An empty book is a valid answer, not a crash: no numbers are invented.
    assert!(out.contains("LucinaTrading PAPER idle"), "{out}");
    assert!(out.contains("account      unreadable"), "{out}");
    assert!(out.contains("since start  unknown"), "{out}");
    assert!(out.contains("positions    flat"), "{out}");
    assert!(out.contains("decisions    last 0"), "{out}");
    // The demo credentials are not in this sandboxed environment.
    assert!(out.contains("errors"), "{out}");
    assert!(out.contains("credentials"), "{out}");
    assert!(
        out.lines().count() <= 40,
        "{} lines:\n{out}",
        out.lines().count()
    );
}

#[test]
fn report_json_describes_the_paper_book() {
    let dir = tempfile::TempDir::new().unwrap();
    let journal = seed_paper_journal(dir.path());
    let mybook = seed_benchmark(dir.path());
    let policy = funded_policy(dir.path());
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "report",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal,
        ],
    );
    assert!(ok, "{err}");
    let value: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(value["command"], "report");
    assert_eq!(value["mode"], "paper");
    assert_eq!(value["running"], false);
    assert!(value["as_of"].is_string());
    assert_eq!(value["mybook_healthy"], true);
    assert_eq!(value["journal_healthy"], true);
    assert_eq!(value["positions_source"], "journal");
    // No credentials in this environment: the account stays null, not zero.
    assert!(!value["recent_errors"].as_array().unwrap().is_empty());
    // Capital comes from the policy, the benchmark from the archive.
    assert_eq!(value["account"]["starting_capital"], 2000.0);
    assert_eq!(
        value["account"]["capital_basis"],
        "policy.experimental_capital"
    );
    assert_eq!(value["account"]["benchmark_symbol"], "VWCEd_EQ");
    let benchmark = value["account"]["benchmark_return_pct"].as_f64().unwrap();
    assert!((benchmark - 3.1).abs() < 1e-9, "{benchmark}");
    assert!(value["account"]["pnl_abs"].is_null());
    assert!(value["account"]["excess_return_pct"].is_null());
    // Realised P&L is rebuilt from the journaled fills, fees included: the SAP
    // round trip cost 100.50 and returned 95.50.
    let realised = value["account"]["realised_pnl"].as_f64().unwrap();
    assert!((realised + 5.0).abs() < 1e-9, "{realised}");
    let today = value["account"]["realised_pnl_today"].as_f64().unwrap();
    assert!((today + 5.0).abs() < 1e-9, "{today}");

    let decisions = value["recent_decisions"].as_array().unwrap();
    assert_eq!(decisions.len(), 4, "{decisions:?}");
    let actions: Vec<&str> = decisions
        .iter()
        .map(|entry| entry["action"].as_str().unwrap())
        .collect();
    for expected in ["BUY", "SELL", "REJECTED", "HOLD"] {
        assert!(actions.contains(&expected), "{actions:?}");
    }
    let buy = decisions
        .iter()
        .find(|entry| entry["action"] == "BUY")
        .unwrap();
    assert_eq!(buy["symbol"], "VWCEd_EQ");
    assert_eq!(buy["price"], 112.4);
    assert_eq!(buy["quantity"], 2.0);
    assert!(
        buy["reason"]
            .as_str()
            .unwrap()
            .contains("limit buy at 112.40 EUR"),
        "{buy:?}"
    );
    let rejected = decisions
        .iter()
        .find(|entry| entry["action"] == "REJECTED")
        .unwrap();
    assert!(
        rejected["reason"]
            .as_str()
            .unwrap()
            .contains("spread_above_maximum"),
        "{rejected:?}"
    );

    let positions = value["positions"].as_array().unwrap();
    assert_eq!(positions.len(), 1);
    assert_eq!(positions[0]["symbol"], "VWCEd_EQ");
    assert_eq!(positions[0]["current_price"], 113.0);
    assert_eq!(
        positions[0]["entry_rationale"],
        "25-day SMA divergence -8.42% <= -8.00% threshold; limit buy at 112.40 EUR"
    );
}

#[test]
fn report_text_justifies_every_choice_in_forty_lines() {
    let dir = tempfile::TempDir::new().unwrap();
    let journal = seed_paper_journal(dir.path());
    let mybook = seed_benchmark(dir.path());
    let policy = funded_policy(dir.path());
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "report",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal,
        ],
    );
    assert!(ok, "{err}");
    assert!(
        out.lines().count() <= 40,
        "{} lines:\n{out}",
        out.lines().count()
    );
    // Exact figures Lucina has to be able to repeat.
    assert!(
        out.contains(
            "account      started 2000.00 EUR (policy.experimental_capital) -> no account read"
        ),
        "{out}"
    );
    assert!(
        out.contains("realised     -5.00 EUR closed so far, -5.00 EUR today"),
        "{out}"
    );
    assert!(out.contains("benchmark    VWCEd_EQ +3.10%"), "{out}");
    assert!(out.contains("positions    1"), "{out}");
    assert!(
        out.contains("VWCEd_EQ 2.0000 @ 112.4000 EUR -> 113.0000"),
        "{out}"
    );
    assert!(
        out.contains("entry      25-day SMA divergence -8.42% <= -8.00% threshold"),
        "{out}"
    );
    assert!(out.contains("BUY"), "{out}");
    assert!(out.contains("stop 7% breached at 96.0000"), "{out}");
    assert!(
        out.contains("rejected: spread_above_maximum: spread 31.2 bps > 25.0 bps max"),
        "{out}"
    );
    assert!(out.contains("HOLD"), "{out}");
    assert!(out.contains("25-day SMA 720.0000"), "{out}");
    assert!(out.contains("no demo credentials"), "{out}");
    // Nothing secret-shaped leaks into a report meant for a chat window.
    assert!(!out.to_ascii_lowercase().contains("api_key"), "{out}");
}

#[test]
fn report_without_a_policy_falls_back_to_the_first_logged_day() {
    let dir = tempfile::TempDir::new().unwrap();
    let journal = seed_paper_journal(dir.path());
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "report",
            "--mybook",
            &mybook.to_string_lossy(),
            "--journal",
            &journal,
        ],
    );
    assert!(ok, "{err}");
    assert!(
        // No policy and no account read, so the currency is not known either.
        out.contains("account      started 2000.00 base (journal daily_logbook 2026-11-02) -> no account read"),
        "{out}"
    );
    assert!(out.contains("VWCEd_EQ unpriced"), "{out}");
}
