//! End-to-end tests for the `lucina-trading` binary.
//!
//! These run the compiled executable the way an operator would, so argument
//! parsing, exit codes, stdout shape and the absence of any live trading surface
//! are all covered outside the unit tests.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::Duration;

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

/// A free loopback port, released before the daemon is asked to bind it.
fn free_port() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    addr
}

/// The daemon binary, with the same scrubbed environment every other test uses.
fn serve_command(dir: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(BIN);
    command
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("HOME", dir)
        .env("TMPDIR", dir)
        .env("XDG_RUNTIME_DIR", dir.join("xdg-nonexistent"))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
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
        "serve",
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
    let cases: [(&str, &[&str]); 12] = [
        ("status", &["--policy", "--mybook", "--journal"]),
        ("ingest-csv", &["--symbol", "--input", "--mybook"]),
        ("report", &["--policy", "--mybook", "--journal"]),
        (
            "ingest-eu",
            &["--symbols", "--range", "--map", "--base-url", "--mybook"],
        ),
        (
            "ingest-bitvavo",
            &[
                "--market",
                "--symbol",
                "--interval",
                "--days",
                "--base-url",
                "--mybook",
            ],
        ),
        ("mybook-repair", &["--symbol", "--mybook", "--apply"]),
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
        (
            "serve",
            &[
                "--policy",
                "--bind",
                "--interval-secs",
                "--mybook",
                "--journal",
                "--dry-run",
                "--venue",
                "--allow-non-loopback",
            ],
        ),
        (
            "meter",
            &[
                "--symbol",
                "--strategies",
                "--fee-bps",
                "--slippage-bps",
                "--mybook",
            ],
        ),
        (
            "strategies",
            &["--symbol", "--fee-bps", "--slippage-bps", "--mybook"],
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

/// A percentage venue fee is what an exchange charges, as opposed to the flat
/// per-order commission a stock broker does. It must default to nothing, reach the
/// costs report on both sides of a round trip and be named on the costs line.
#[test]
fn backtest_charges_a_percentage_fee_per_fill_and_reports_it() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
    let mybook = mybook.to_string_lossy().into_owned();
    let shared = [
        "backtest",
        "--symbol",
        "VWCEd_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--synthetic-demo",
        "--bars",
        "200",
        "--seed",
        "11",
        "--commission-per-order",
        "1.0",
    ];
    let trade = |name: &str, json: bool, extra: &[&str]| -> (String, String, bool) {
        let journal = dir.path().join(name).to_string_lossy().into_owned();
        let mut args: Vec<&str> = Vec::new();
        if json {
            args.push("--json");
        }
        args.extend(shared.iter().copied());
        args.extend(["--journal", &journal]);
        args.extend(extra);
        let output = invoke(dir.path(), &args);
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.success(),
        )
    };

    let (out, err, ok) = trade("untaxed.db", true, &[]);
    assert!(ok, "{err}");
    let free: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(
        free["cost_model"]["fee_bps"], 0.0,
        "no flag means no venue fee"
    );
    assert_eq!(free["report"]["costs"]["fee"], 0.0);

    let (out, err, ok) = trade("taxed.db", true, &["--fee-bps", "250"]);
    assert!(ok, "{err}");
    let paid: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(paid["cost_model"]["fee_bps"], 250.0);
    let costs = &paid["report"]["costs"];
    let fee = costs["fee"].as_f64().unwrap();
    assert!(fee > 0.0, "2.5% of every fill is not nothing: {costs}");
    let itemised = costs["commission"].as_f64().unwrap()
        + fee
        + costs["spread_cost"].as_f64().unwrap()
        + costs["slippage_cost"].as_f64().unwrap()
        + costs["fx_fee"].as_f64().unwrap();
    let total = paid["report"]["total_costs"].as_f64().unwrap();
    assert!(
        (total - itemised).abs() < 1e-6,
        "the fee must be counted, not just printed: {total} vs {itemised}"
    );

    let (out, err, ok) = trade("taxed-text.db", false, &["--fee-bps", "250"]);
    assert!(ok, "{err}");
    let line = out
        .lines()
        .find(|line| line.starts_with("costs"))
        .expect("a costs line");
    let shown = line
        .split("fee ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse::<f64>().ok())
        .expect("the fee is itemised on the costs line");
    assert!((shown - fee).abs() < 1e-4, "{shown} is not {fee}: {line}");

    let (_, err, ok) = trade("negative.db", false, &["--fee-bps=-1"]);
    assert!(!ok, "a negative toll cannot be accepted: {err}");
    assert!(err.contains("--fee-bps"), "{err}");
}

/// The crypto profile has to be reachable from the command line, have to say which
/// rules it ran by, and has to stay out of the way until it is asked for.
#[test]
fn backtest_runs_the_opt_in_crypto_profile_and_names_its_rules() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
    let mybook = mybook.to_string_lossy().into_owned();
    let run = |name: &str, extra: &[&str]| -> (String, String, bool) {
        let journal = dir.path().join(name).to_string_lossy().into_owned();
        let args: Vec<&str> = vec![
            "--json",
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal,
            "--synthetic-demo",
            "--bars",
            "400",
            "--seed",
            "11",
            "--commission-per-order",
            "1.0",
        ]
        .into_iter()
        .chain(extra.iter().copied())
        .collect();
        let output = invoke(dir.path(), &args);
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.success(),
        )
    };

    let (out, err, ok) = run("baseline.db", &[]);
    assert!(ok, "{err}");
    let baseline: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(
        baseline["profile"], "baseline",
        "the flag defaults to baseline"
    );
    assert!(
        baseline["rules"]
            .as_str()
            .unwrap_or_default()
            .contains("sma 25 bars"),
        "{}",
        baseline["rules"]
    );
    assert!(
        baseline["rules"]
            .as_str()
            .unwrap_or_default()
            .contains("trend none"),
        "{}",
        baseline["rules"]
    );

    let (out, err, ok) = run("crypto.db", &["--profile", "crypto"]);
    assert!(ok, "{err}");
    let crypto: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(crypto["profile"], "crypto");
    let rules = crypto["rules"].as_str().unwrap_or_default();
    for expected in [
        "sma 20 bars",
        "2.0 deviations",
        "3.0 x ATR(14)",
        "trend 200 bars",
    ] {
        assert!(rules.contains(expected), "{rules} lacks {expected}");
    }
    assert_ne!(
        crypto["report"], baseline["report"],
        "the volatility-scaled rules must actually change the run"
    );

    let journal = dir
        .path()
        .join("crypto-text.db")
        .to_string_lossy()
        .into_owned();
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
            &journal,
            "--synthetic-demo",
            "--bars",
            "400",
            "--seed",
            "11",
            "--profile",
            "crypto",
        ],
    );
    assert!(ok, "{err}");
    let line = out
        .lines()
        .find(|line| line.starts_with("profile"))
        .unwrap_or_else(|| panic!("the report must name the rules: {out}"));
    assert!(line.contains("crypto"), "{line}");
    assert!(line.contains("trend 200 bars"), "{line}");
}

#[test]
fn an_unknown_profile_is_refused_by_name() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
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
            "--profile",
            "degen",
        ],
    );
    assert!(!ok, "an unknown profile cannot be accepted: {out}");
    assert!(err.contains("profile"), "{err}");
    assert!(err.contains("baseline") && err.contains("crypto"), "{err}");
}

/// The synthetic fixture prints a bar on every calendar day, so the run must
/// annualise by 365 and say so, on the page and in the json.
#[test]
fn the_backtest_reports_what_it_annualised_with() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
    let mybook = mybook.to_string_lossy().into_owned();
    let run = |name: &str, extra: &[&str]| -> (String, String, bool) {
        let journal = dir.path().join(name).to_string_lossy().into_owned();
        let args: Vec<&str> = vec![
            "backtest",
            "--symbol",
            "VWCEd_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
            "--journal",
            &journal,
            "--synthetic-demo",
            "--bars",
            "200",
            "--seed",
            "11",
        ]
        .into_iter()
        .chain(extra.iter().copied())
        .collect();
        stdout(dir.path(), &args)
    };

    let (out, err, ok) = run("auto.db", &["--json"]);
    assert!(ok, "{err}");
    let auto: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(
        auto["report"]["periods_per_year"], 365.0,
        "every calendar day is a bar: {auto}"
    );

    let (out, err, ok) = run("auto-text.db", &[]);
    assert!(ok, "{err}");
    assert!(
        out.contains("annualised     365 periods/yr (bars trade every day)"),
        "{out}"
    );

    let (out, err, ok) = run("forced.db", &["--periods-per-year", "252", "--json"]);
    assert!(ok, "{err}");
    let forced: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(forced["report"]["periods_per_year"], 252.0, "{forced}");
    assert!(
        (forced["report"]["sharpe_ratio"].as_f64().unwrap()
            - auto["report"]["sharpe_ratio"].as_f64().unwrap() * (252.0f64 / 365.0).sqrt())
        .abs()
            < 1e-9,
        "the flag only rescales: {} vs {}",
        forced["report"]["sharpe_ratio"],
        auto["report"]["sharpe_ratio"]
    );

    let (out, err, ok) = run("forced-text.db", &["--periods-per-year", "252"]);
    assert!(ok, "{err}");
    assert!(
        out.contains("annualised     252 periods/yr (--periods-per-year)"),
        "{out}"
    );
}

#[test]
fn a_periods_per_year_of_zero_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let policy = funded_policy(dir.path());
    for bad in ["0", "-252"] {
        let journal = dir.path().join(format!("bad-{bad}.db"));
        let flag = format!("--periods-per-year={bad}");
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
                &journal.to_string_lossy(),
                "--synthetic-demo",
                &flag,
            ],
        );
        assert!(!ok, "{bad} cannot be a number of periods a year: {out}");
        assert!(err.contains("periods_per_year"), "{err}");
        assert!(!journal.exists(), "a refused run journals nothing: {out}");
    }
}

#[test]
fn backtest_documents_the_periods_per_year_flag() {
    let dir = tempfile::TempDir::new().unwrap();
    let (out, err, ok) = stdout(dir.path(), &["backtest", "--help"]);
    assert!(ok, "{err}");
    let text = format!("{out}{err}").to_ascii_lowercase();
    for expected in ["--periods-per-year", "annualisation", "weekends", "252"] {
        assert!(
            text.contains(expected),
            "backtest --help lacks {expected}:\n{text}"
        );
    }
}

// ---------------------------------------------------------------------------
// hold-check
// ---------------------------------------------------------------------------

/// Thirty daily bars 2026-01-01..2026-01-30: ten at 100.0, one at 90.0, then a
/// one-point-a-day slide to 71.0. Each bar is 2.4 wide (open +0.4, high +1.2, low
/// -1.2) except the 10-point gap, whose true range is 11.2.
fn slide_fixture(dir: &Path) -> (String, String) {
    let mybook = dir.join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mut rows = String::from("date,open,high,low,close,volume\n");
    let base = chrono::NaiveDate::from_ymd_opt(2026, 1, 1).unwrap();
    for index in 0..30 {
        let close = if index < 10 {
            100.0
        } else {
            100.0 - index as f64
        };
        rows.push_str(&format!(
            "{},{o:.2},{h:.2},{l:.2},{close:.2},900000\n",
            (base + chrono::Duration::days(index)).format("%Y-%m-%d"),
            o = close + 0.4,
            h = close + 1.2,
            l = close - 1.2,
        ));
    }
    let csv = write(dir, "slide.csv", &rows);
    let mybook = mybook.to_string_lossy().into_owned();
    let (out, err, ok) = stdout(
        dir,
        &[
            "ingest-csv",
            "--symbol",
            "SLD_EQ",
            "--input",
            &csv,
            "--currency",
            "EUR",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("30 now stored"), "{out}");
    (mybook, funded_policy(dir))
}

/// `hold-check` answers the one question an open position poses, from the archive
/// alone: no journal, no broker, no network.
#[test]
fn hold_check_reports_the_verdict_for_a_held_position() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mybook, policy) = slide_fixture(dir.path());
    let ask = |json: bool, extra: &[&str]| -> (String, String, bool) {
        let mut args: Vec<&str> = Vec::new();
        if json {
            args.push("--json");
        }
        args.extend([
            "hold-check",
            "--symbol",
            "SLD_EQ",
            "--policy",
            &policy,
            "--mybook",
            &mybook,
        ]);
        args.extend(extra);
        let output = invoke(dir.path(), &args);
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
            output.status.success(),
        )
    };

    // Bought on day 10 at 100.0: the 7% stop is 93.0 and the last close is 71.0.
    let (out, err, ok) = ask(
        true,
        &[
            "--entry-price",
            "100.0",
            "--quantity",
            "2.0",
            "--entry-date",
            "2026-01-10",
        ],
    );
    assert!(ok, "{err}");
    let value: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(value["command"], "hold-check");
    assert_eq!(value["verdict"], "exit (stop-loss) at 71.0000");
    assert_eq!(value["exit_reason"], "stop-loss");
    assert_eq!(value["close"], 71.0);
    assert_eq!(value["currency"], "EUR");
    assert_eq!(value["stop_level"], 93.0, "100.0 less the 7% stop");
    assert_eq!(value["stop_breached"], true);
    assert_eq!(value["days_held"], 20, "2026-01-10 to 2026-01-30");
    assert_eq!(value["entry"]["bar_index"], 9);
    assert_eq!(value["unrealised_pnl"], -58.0, "(71 - 100) * 2");
    assert_eq!(value["trend_filter"], "not used by this profile");
    // The fixture policy authorizes the equity universe only, and a read-only
    // verdict says so instead of refusing to answer.
    assert_eq!(value["authorized"], false);
    assert!(
        value["rationale"].as_str().unwrap().contains("stop"),
        "{value}"
    );
    // Nothing about a read-only question may touch the audit trail.
    assert!(
        !dir.path().join("lucina-journal.db").exists(),
        "hold-check must not open a journal"
    );

    let (text, err, ok) = ask(
        false,
        &[
            "--entry-price",
            "100.0",
            "--quantity",
            "2.0",
            "--entry-date",
            "2026-01-10",
        ],
    );
    assert!(ok, "{err}");
    assert!(text.contains("exit (stop-loss)"), "{text}");
    for label in [
        "close",
        "average",
        "stop",
        "holding",
        "unrealised",
        "trend",
        "rationale",
    ] {
        assert!(
            text.lines().any(|line| line.starts_with(label)),
            "no {label} line in\n{text}"
        );
    }
    assert!(text.contains("read-only"), "{text}");
    let warning = text
        .lines()
        .find(|line| line.starts_with("warning"))
        .unwrap_or_else(|| panic!("an unauthorized symbol must be flagged:\n{text}"));
    assert!(warning.contains("SLD_EQ"), "{warning}");
    assert!(
        !text.contains("order submitted") && !text.contains("candidate"),
        "a verdict is not an order: {text}"
    );

    // Bought on day 29 at 75.0: the stop 69.75 is still intact, one bar into a
    // ten-bar horizon, so the rules still want the position.
    let (out, err, ok) = ask(
        true,
        &[
            "--entry-price",
            "75.0",
            "--quantity",
            "2.0",
            "--entry-date",
            "2026-01-29",
        ],
    );
    assert!(ok, "{err}");
    let held: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(held["verdict"], "hold");
    assert_eq!(held["action"], "nothing");
    assert_eq!(held["exit_reason"], serde_json::Value::Null);
    assert_eq!(held["stop_level"], 69.75, "75.0 less the 7% stop");
    assert_eq!(held["stop_breached"], false);
    assert_eq!(held["days_held"], 1);
    assert_eq!(held["unrealised_pnl"], -8.0, "(71 - 75) * 2");
}

/// The crypto profile judges the same holding on volatility-scaled rules, so the
/// trend gate has to be answered rather than assumed.
#[test]
fn hold_check_answers_for_the_crypto_profile_and_refuses_nonsense() {
    let dir = tempfile::TempDir::new().unwrap();
    let (mybook, policy) = slide_fixture(dir.path());
    let base = [
        "hold-check",
        "--symbol",
        "SLD_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--entry-price",
        "76.5",
        "--quantity",
        "0.00213420",
        "--entry-date",
        "2026-01-29",
    ];

    let mut crypto: Vec<&str> = vec!["--json"];
    crypto.extend(base.iter().copied());
    crypto.extend(["--profile", "crypto"]);
    let (out, err, ok) = stdout(dir.path(), &crypto);
    assert!(ok, "{err}");
    let value: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(value["profile"], "crypto");
    assert!(
        value["trend_filter"]
            .as_str()
            .unwrap_or_default()
            .contains("the 200-bar average needs 200 bars"),
        "{value}"
    );
    assert!(
        value["rules"]
            .as_str()
            .unwrap_or_default()
            .contains("3.0 x ATR(14)"),
        "{value}"
    );
    // Every bar from day 15 to day 29 is 2.4 wide, so ATR(14) = 2.4 and the stop is
    // 76.5 - 7.2 = 69.3: wider than the fixed 7% (71.145) and still above the close.
    assert!(
        (value["stop_level"].as_f64().unwrap() - 69.3).abs() < 1e-9,
        "{value}"
    );
    assert_eq!(value["stop_breached"], false);
    assert_eq!(
        value["verdict"], "hold",
        "three average true ranges is a wider stop than seven percent"
    );
    assert_eq!(value["entry"]["quantity"], 0.0021342);
    assert!(
        !dir.path().join("lucina-journal.db").exists(),
        "hold-check must not open a journal"
    );

    // The same holding on the baseline: 76.5 * 0.93 = 71.145 is through the close.
    let mut flat: Vec<&str> = vec!["--json"];
    flat.extend(base.iter().copied());
    let (out, err, ok) = stdout(dir.path(), &flat);
    assert!(ok, "{err}");
    let baseline: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(baseline["profile"], "baseline");
    assert!(
        (baseline["stop_level"].as_f64().unwrap() - 71.145).abs() < 1e-9,
        "{baseline}"
    );
    assert_eq!(baseline["verdict"], "exit (stop-loss) at 71.0000");
    assert_ne!(
        baseline["verdict"], value["verdict"],
        "the profiles must diverge on the same holding"
    );

    let mut unknown: Vec<&str> = base.iter().copied().collect();
    unknown.extend(["--profile", "degen"]);
    let (out, err, ok) = stdout(dir.path(), &unknown);
    assert!(!ok, "{out}");
    assert!(err.contains("profile"), "{err}");

    let bad_date = [
        "hold-check",
        "--symbol",
        "SLD_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--entry-price",
        "100.0",
        "--quantity",
        "2.0",
        "--entry-date",
        "10-01-2026",
    ];
    let (out, err, ok) = stdout(dir.path(), &bad_date);
    assert!(!ok, "{out}");
    assert!(err.contains("--entry-date"), "{err}");

    let zero = [
        "hold-check",
        "--symbol",
        "SLD_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--entry-price",
        "100.0",
        "--quantity",
        "0",
        "--entry-date",
        "2026-01-10",
    ];
    let (out, err, ok) = stdout(dir.path(), &zero);
    assert!(!ok, "{out}");
    assert!(err.contains("--quantity"), "{err}");

    // An entry after the last archived bar has no verdict to read.
    let future = [
        "hold-check",
        "--symbol",
        "SLD_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--entry-price",
        "100.0",
        "--quantity",
        "2.0",
        "--entry-date",
        "2026-03-01",
    ];
    let (out, err, ok) = stdout(dir.path(), &future);
    assert!(!ok, "{out}");
    assert!(err.contains("2026-03-01"), "{err}");

    let missing = [
        "hold-check",
        "--symbol",
        "NOPE_EQ",
        "--policy",
        &policy,
        "--mybook",
        &mybook,
        "--entry-price",
        "100.0",
        "--quantity",
        "2.0",
        "--entry-date",
        "2026-01-10",
    ];
    let (out, err, ok) = stdout(dir.path(), &missing);
    assert!(!ok, "{out}");
    assert!(err.contains("no archived bars"), "{err}");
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

/// `bitvavo-balance` has one input — the credentials — and must say where it looked
/// when it finds none, without ever echoing what it would have used.
#[test]
fn bitvavo_balance_without_credentials_names_the_places_it_tried() {
    let dir = tempfile::TempDir::new().unwrap();
    let secrets = dir.path().join("secrets");
    std::fs::create_dir_all(&secrets).unwrap();

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "bitvavo-balance",
            "--secrets-dir",
            &secrets.to_string_lossy(),
        ],
    );
    assert!(
        !ok,
        "an account that cannot be read is not a success: {out}"
    );
    assert!(err.contains("tried"), "{err}");
    assert!(err.contains("BITVAVO_API_KEY"), "{err}");
    assert!(
        err.contains(&secrets.to_string_lossy().to_string()),
        "{err}"
    );
    assert!(!out.contains("Bitvavo-Access"), "{out}");

    // An unreadable file says so without quoting what was in it. The account itself
    // is exercised against a mock host in `commands::tests`, never from here.
    std::fs::write(secrets.join("bitvavo-api-key"), "").unwrap();
    std::fs::write(secrets.join("bitvavo-api-secret"), "").unwrap();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "bitvavo-balance",
            "--secrets-dir",
            &secrets.to_string_lossy(),
        ],
    );
    let text = format!("{out}{err}");
    assert!(!ok, "empty secret files are not credentials: {text}");
    assert!(!text.contains("Bitvavo-Access"), "{text}");
    let lowered = text.to_ascii_lowercase();
    for forbidden in ["order placed", "submitted", "withdraw", "deposit"] {
        assert!(
            !lowered.contains(forbidden),
            "unexpected {forbidden}: {text}"
        );
    }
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
// ingest-bitvavo
// ---------------------------------------------------------------------------

/// What the exchange actually sends: `[openTime, open, high, low, close, volume]`
/// tuples as strings, newest candle first. The newest one is stamped with the
/// current UTC day, so it is still forming and must never reach the archive.
fn bitvavo_candles(candles: i64) -> serde_json::Value {
    let today = Utc::now().date_naive();
    let rows: Vec<serde_json::Value> = (0..candles)
        .map(|back| {
            let opened = (today - chrono::Duration::days(back))
                .and_hms_opt(0, 0, 0)
                .unwrap()
                .and_utc()
                .timestamp_millis();
            serde_json::json!([
                opened.to_string(),
                "90000",
                "92000",
                "89000",
                "91000",
                "12.5"
            ])
        })
        .collect();
    serde_json::json!(rows)
}

/// Where the archive must have written one symbol's bars.
fn bitvavo_bar_file(dir: &Path, symbol: &str) -> std::path::PathBuf {
    dir.join("mybook")
        .join("market-data")
        .join("equities")
        .join(format!("{symbol}.parquet"))
}

#[tokio::test]
async fn ingest_bitvavo_archives_completed_days_oldest_first() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/BTC-EUR/candles"))
        .and(wiremock::matchers::query_param("interval", "1d"))
        .and(wiremock::matchers::query_param("limit", "4"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(bitvavo_candles(4)))
        // Asked twice on purpose: the second, machine-readable call lands on an
        // archive that already holds the same window.
        .expect(2)
        .mount(&server)
        .await;

    let base = server.uri();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-bitvavo",
            "--market",
            "BTC-EUR",
            "--symbol",
            "BTCEUR",
            "--days",
            "4",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    // Four candles answered, the open day is dropped, three are archived.
    assert!(out.contains("4 candles, 1 dropped"), "{out}");
    assert!(
        out.contains("BTCEUR: 3 added, 0 updated, 3 now stored"),
        "{out}"
    );

    let (json_out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "ingest-bitvavo",
            "--market",
            "BTC-EUR",
            "--symbol",
            "BTCEUR",
            "--days",
            "4",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&json_out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {json_out}"));
    assert_eq!(report["command"], "ingest-bitvavo");
    assert_eq!(report["market"], "BTC-EUR");
    assert_eq!(report["symbol"], "BTCEUR");
    assert_eq!(report["interval"], "1d");
    assert_eq!(report["days"], 4);
    assert_eq!(report["currency"], "EUR", "the quote asset labels the bars");
    assert_eq!(report["bars_received"], 4);
    assert_eq!(report["bars_dropped_open"], 1);
    assert_eq!(report["bars_archived"], 3);
    // The archive already held this window from the run above, so the second
    // call restates three rows and adds none.
    assert_eq!(report["bars_added"], 0);
    assert_eq!(report["bars_updated"], 3);
    assert_eq!(report["bars_stored"], 3);

    // Newest-first answer, oldest-first archive: no bar is stamped today, and
    // the stored series runs ascending with the completed day as its newest row.
    let bars = lucina_trading_storage::MyBook::new(&mybook)
        .load_bars("BTCEUR")
        .unwrap();
    assert_eq!(bars.len(), 3);
    assert!(
        bars.windows(2)
            .all(|pair| pair[0].timestamp < pair[1].timestamp),
        "archived oldest-first"
    );
    let today = Utc::now().date_naive();
    assert!(
        bars.iter().all(|bar| bar.timestamp.date_naive() < today),
        "the open day must not be archived"
    );
    let stamp = |bar: &lucina_trading_core::Bar| {
        bar.timestamp
            .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
    };
    assert_eq!(report["first_bar"], stamp(&bars[0]));
    assert_eq!(report["last_bar"], stamp(&bars[2]));
    assert_eq!(
        report["first_date"],
        bars[0].timestamp.format("%Y-%m-%d").to_string()
    );
    assert_eq!(
        report["last_date"],
        bars[2].timestamp.format("%Y-%m-%d").to_string()
    );
    assert!(bitvavo_bar_file(dir.path(), "BTCEUR").exists(), "{out}");
}

#[tokio::test]
async fn ingest_bitvavo_repeats_without_duplicating_a_day() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/BTC-EUR/candles"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(bitvavo_candles(3)))
        .expect(2)
        .mount(&server)
        .await;

    let base = server.uri();
    let mut added = Vec::new();
    for run in 0..2 {
        let (json_out, err, ok) = stdout(
            dir.path(),
            &[
                "--json",
                "ingest-bitvavo",
                "--market",
                "BTC-EUR",
                "--days",
                "3",
                "--base-url",
                &base,
                "--mybook",
                &mybook_arg,
            ],
        );
        assert!(ok, "run {run}: {err}");
        let report: serde_json::Value = serde_json::from_str(&json_out)
            .unwrap_or_else(|error| panic!("run {run}: --json must parse ({error}): {json_out}"));
        assert_eq!(report["bars_archived"], 2, "run {run}");
        assert_eq!(report["bars_stored"], 2, "run {run}");
        added.push((
            report["bars_added"].as_u64().unwrap(),
            report["bars_updated"].as_u64().unwrap(),
        ));
    }
    // The first call fills the archive, the second only restates the same days.
    assert_eq!(added, vec![(2, 0), (0, 2)]);
    let bars = lucina_trading_storage::MyBook::new(&mybook)
        .load_bars("BTCEUR")
        .unwrap();
    assert_eq!(bars.len(), 2, "a repeat must not duplicate a day");
    let mut stamps: Vec<i64> = bars
        .iter()
        .map(|bar| bar.timestamp.timestamp_millis())
        .collect();
    stamps.sort_unstable();
    stamps.dedup();
    assert_eq!(stamps.len(), 2);
}

#[tokio::test]
async fn ingest_bitvavo_defaults_the_symbol_to_the_market_without_a_dash() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        // A lowercase market is normalised before it becomes a URL path.
        .and(wiremock::matchers::path("/BTC-EUR/candles"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(bitvavo_candles(2)))
        .mount(&server)
        .await;

    let base = server.uri();
    let (json_out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "ingest-bitvavo",
            "--market",
            "btc-eur",
            "--days",
            "2",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&json_out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {json_out}"));
    assert_eq!(report["market"], "BTC-EUR");
    assert_eq!(report["symbol"], "BTCEUR");
    assert!(
        bitvavo_bar_file(dir.path(), "BTCEUR").exists(),
        "{json_out}"
    );
    assert!(!bitvavo_bar_file(dir.path(), "btc-eur").exists());
}

#[test]
fn ingest_bitvavo_refuses_a_day_count_the_exchange_cannot_answer() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    for days in ["0", "1001"] {
        // Nothing listens on the discard port, so a request that escaped the
        // local check would fail in a different, louder way.
        let (out, err, ok) = stdout(
            dir.path(),
            &[
                "ingest-bitvavo",
                "--market",
                "BTC-EUR",
                "--days",
                days,
                "--base-url",
                "http://127.0.0.1:9",
                "--mybook",
                &mybook_arg,
            ],
        );
        assert!(!ok, "--days {days} must be refused: {out}");
        let text = format!("{out}{err}");
        assert!(text.contains("--days"), "{text}");
        assert!(text.contains("1000"), "{text}");
    }
    assert!(
        !mybook.join("market-data").exists(),
        "a refused count must not touch the archive"
    );
}

#[tokio::test]
async fn ingest_bitvavo_writes_nothing_when_the_exchange_errors() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    let server = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/BTC-EUR/candles"))
        .respond_with(wiremock::ResponseTemplate::new(500).set_body_string("upstream boom"))
        .expect(1)
        .mount(&server)
        .await;

    let base = server.uri();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "ingest-bitvavo",
            "--market",
            "BTC-EUR",
            "--days",
            "3",
            "--base-url",
            &base,
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(!ok, "{out}");
    // One line naming the failure, so a cron log holds the whole reason.
    assert_eq!(err.trim().lines().count(), 1, "{err}");
    assert!(err.contains("500"), "{err}");
    assert!(!bitvavo_bar_file(dir.path(), "BTCEUR").exists(), "{err}");
    assert!(out.is_empty(), "{out}");
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------

use chrono::{TimeZone, Utc};
use lucina_trading_core::{
    copenhagen, DailyLogEntry, ExecutionMode, Fill, MarketObservation, OrderState, OrderStatus,
    OrderType, Position, RejectionCode, RejectionReason, Side, TimeValidity, TradeCandidate,
};
use lucina_trading_storage::Journal;

/// One instant `days_ago` Copenhagen days before the day being read.
fn observed_on(days_ago: i64, hour: u32) -> chrono::DateTime<Utc> {
    let day = Utc::now().with_timezone(&copenhagen()).naive_local().date()
        - chrono::Duration::days(days_ago);
    copenhagen()
        .from_local_datetime(&day.and_hms_opt(hour, 0, 0).unwrap())
        .unwrap()
        .with_timezone(&Utc)
}

/// Seeded decisions are dated today on purpose: `report` splits realised P&L into
/// "so far" and "today", so a fixed calendar date starts reporting nothing for
/// today the moment that date is behind us.
fn observed(hour: u32) -> chrono::DateTime<Utc> {
    observed_on(0, hour)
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
                stop_price: None,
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
                stop_price: None,
                average_fill_price: Some(96.0),
                state: OrderState::Filled,
                status_message: None,
                created_at: observed(9),
                updated_at: observed(9),
            },
            Some("stop 7% breached at 96.0000 against a 103.0000 average cost; exit"),
        )
        .expect("exit journaled");
    for (id, symbol, side, quantity, price, commission, days_ago) in [
        ("f-2", "SAPd_EQ", Side::Buy, 1.0, 100.0, 0.5, 3),
        ("f-3", "SAPd_EQ", Side::Sell, 1.0, 96.0, 0.5, 0),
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
                    timestamp: observed_on(days_ago, 9),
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

// ---------------------------------------------------------------------------
// serve
// ---------------------------------------------------------------------------

/// Exchange one request with the daemon, retrying until its socket is open.
fn serve_raw(addr: SocketAddr, request: &str) -> String {
    let mut last = "never reached the daemon".to_string();
    for _ in 0..400 {
        match TcpStream::connect(addr).and_then(|mut socket| {
            socket.write_all(request.as_bytes())?;
            socket.flush()?;
            let mut raw = Vec::new();
            socket.read_to_end(&mut raw)?;
            Ok(String::from_utf8_lossy(&raw).into_owned())
        }) {
            Ok(response) if !response.is_empty() => return response,
            Ok(_) => last = "the connection closed without a response".to_string(),
            Err(error) => last = error.to_string(),
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("serve never answered on {addr}: {last}")
}

/// `(status, headers, body)` from a raw response.
fn serve_response(addr: SocketAddr, request: &str) -> (u16, String, String) {
    let raw = serve_raw(addr, request);
    let Some((head, body)) = raw.split_once("\r\n\r\n") else {
        panic!("no framed response: {raw}");
    };
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status line: {raw}"));
    (status, head.to_string(), body.to_string())
}

/// `/state` from a daemon that has finished a cycle. The first cycle starts as
/// soon as the port opens, and a read that lands before it answers from the book
/// as it stood at startup, where no venue has priced the account yet.
fn served_state(addr: SocketAddr) -> (u16, String, serde_json::Value) {
    let mut last = String::new();
    for _ in 0..200 {
        let (status, head, body) = serve_response(addr, "GET /state HTTP/1.1\r\n\r\n");
        let state: serde_json::Value =
            serde_json::from_str(&body).unwrap_or_else(|_| panic!("/state is not JSON: {body}"));
        if state["account"]["total"] != serde_json::Value::Null {
            return (status, head, state);
        }
        last = body;
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the daemon published no cycle: {last}")
}

#[test]
fn serve_answers_state_observe_and_explain_over_loopback() {
    let dir = tempfile::TempDir::new().unwrap();
    let journal = seed_paper_journal(dir.path());
    let policy = funded_policy(dir.path());
    let addr = free_port();
    let mut child = serve_command(
        dir.path(),
        &[
            "serve",
            "--policy",
            &policy,
            "--bind",
            &addr.to_string(),
            "--interval-secs",
            "900",
            "--journal",
            &journal,
            // An archive that is not mounted: the daemon must serve the book it can
            // read instead of failing, and must not reach the network for bars.
            "--mybook",
            &dir.path().join("unmounted").to_string_lossy(),
        ],
    )
    .spawn()
    .expect("serve starts");

    let mut problems: Vec<String> = Vec::new();
    let mut check = |condition: bool, message: String| {
        if !condition {
            problems.push(message);
        }
    };

    let (status, _, body) = serve_response(addr, "GET /health HTTP/1.1\r\nhost: x\r\n\r\n");
    check(status == 200, format!("/health status {status}"));
    let health: serde_json::Value = serde_json::from_str(&body).expect("/health is valid JSON");
    check(
        health["status"] == serde_json::json!("ok")
            && health["mode"] == serde_json::json!("paper")
            && health["venue"] == serde_json::json!("paper-sim"),
        format!("/health body: {body}"),
    );

    let (status, head, state) = served_state(addr);
    check(status == 200, format!("/state status {status}"));
    check(
        head.contains("content-type: application/json"),
        format!("/state headers: {head}"),
    );
    check(
        head.contains("connection: close"),
        format!("/state must not keep sessions: {head}"),
    );
    check(
        state["running"] == serde_json::json!(true),
        format!("{state}"),
    );
    check(state["mode"] == "paper", format!("{state}"));
    check(
        state["mybook_healthy"] == serde_json::json!(false),
        "the unmounted archive must be admitted".to_string(),
    );
    check(
        state["journal_healthy"] == serde_json::json!(true),
        "the journal is readable".to_string(),
    );
    check(
        state["positions_source"] == "broker",
        format!(
            "the venue answers for the book, positions came from {}",
            state["positions_source"]
        ),
    );
    check(
        state["positions"][0]["symbol"] == "VWCEd_EQ",
        format!("{state}"),
    );
    check(
        state["account"]["starting_capital"] == serde_json::json!(2000.0),
        format!("capital basis {}", state["account"]["capital_basis"]),
    );
    check(
        state["account"]["total"]
            .as_f64()
            .is_some_and(|total| (total - 1_995.0).abs() < 0.01),
        format!("account total {}", state["account"]["total"]),
    );
    check(
        state["account"]["realised_pnl_today"]
            .as_f64()
            .is_some_and(|pnl| (pnl + 5.0).abs() < 0.01),
        format!("closed today {}", state["account"]["realised_pnl_today"]),
    );
    check(
        state["recent_decisions"].as_array().map(Vec::len) == Some(4),
        format!(
            "{} decisions",
            state["recent_decisions"].as_array().map_or(0, Vec::len)
        ),
    );

    let (status, head, observe) = serve_response(addr, "GET /observe HTTP/1.1\r\n\r\n");
    check(status == 200, format!("/observe status {status}"));
    check(
        head.contains("content-type: text/plain; charset=utf-8"),
        format!("/observe headers: {head}"),
    );
    check(
        observe.contains("VWCEd_EQ 2.0000 @ 112.9000"),
        format!(
            "/observe must price the holding on its cost basis, commission included: {observe}"
        ),
    );
    check(
        observe.contains("divergence -8.42%"),
        format!("/observe must justify the holding: {observe}"),
    );
    check(
        observe.contains("no demo credentials"),
        format!("/observe must admit there are no demo credentials: {observe}"),
    );
    check(
        observe.lines().count() <= 40,
        format!("{} /observe lines", observe.lines().count()),
    );

    let (_, _, explained) = serve_response(addr, "GET /explain HTTP/1.1\r\n\r\n");
    let explained: serde_json::Value =
        serde_json::from_str(&explained).expect("/explain is valid JSON");
    check(
        explained["count"] == serde_json::json!(4),
        format!("{explained}"),
    );
    check(
        explained["symbol"] == serde_json::Value::Null,
        format!("{explained}"),
    );

    let (_, _, filtered) = serve_response(addr, "GET /explain?symbol=SAPd_EQ HTTP/1.1\r\n\r\n");
    let filtered: serde_json::Value =
        serde_json::from_str(&filtered).expect("/explain is valid JSON");
    check(
        filtered["count"] == serde_json::json!(2),
        format!("filtered: {filtered}"),
    );
    check(
        filtered["decisions"]
            .as_array()
            .map(|rows| rows.iter().all(|row| row["symbol"] == "SAPd_EQ"))
            == Some(true),
        format!("the filter leaked other symbols: {filtered}"),
    );
    check(
        filtered["decisions"]
            .as_array()
            .map(|rows| rows.iter().any(|row| row["action"] == "REJECTED"))
            == Some(true),
        format!("the refusal must be there: {filtered}"),
    );

    let (_, _, quiet) = serve_response(addr, "GET /explain?symbol=NOVOb_EQ HTTP/1.1\r\n\r\n");
    let quiet: serde_json::Value = serde_json::from_str(&quiet).unwrap();
    check(quiet["count"] == serde_json::json!(0), format!("{quiet}"));
    check(
        quiet["note"]
            .as_str()
            .unwrap_or_default()
            .contains("most recent"),
        format!("{quiet}"),
    );

    let (status, _, body) = serve_response(addr, "POST /state HTTP/1.1\r\n\r\n");
    check(status == 405, format!("POST must be refused, got {status}"));
    check(
        body.contains("only GET is served"),
        format!("405 body: {body}"),
    );
    let (status, _, body) = serve_response(addr, "GET /place HTTP/1.1\r\n\r\n");
    check(
        status == 404,
        format!("no trading endpoint exists, got {status}"),
    );
    check(
        !body.contains("order") || body.contains("endpoints"),
        format!("404 body: {body}"),
    );

    child.kill().expect("the daemon is killed");
    child.wait().expect("the daemon is reaped");
    assert!(
        problems.is_empty(),
        "serve surface:\n{}",
        problems.join("\n")
    );
}

#[test]
fn serve_refuses_a_public_bind_a_live_policy_and_an_unusable_interval() {
    let dir = tempfile::TempDir::new().unwrap();
    let policy = funded_policy(dir.path());

    let (out, err, ok) = stdout(
        dir.path(),
        &["serve", "--policy", &policy, "--bind", "0.0.0.0:18768"],
    );
    assert!(!ok, "a public bind must be refused: {out}");
    assert!(err.contains("loopback-only"), "{err}");
    assert!(err.contains("--allow-non-loopback"), "{err}");

    let live = std::fs::read_to_string(&policy)
        .unwrap()
        .replace("live_authorized = false", "live_authorized = true");
    let live = write(dir.path(), "live.toml", &live);
    let (out, err, ok) = stdout(dir.path(), &["serve", "--policy", &live]);
    assert!(!ok, "a LIVE policy must be refused: {out}");
    assert!(err.contains("live_authorized"), "{err}");
    assert!(err.contains("PAPER-only"), "{err}");

    // Widening the bind never unlocks live trading.
    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "serve",
            "--policy",
            &live,
            "--bind",
            "0.0.0.0:18769",
            "--allow-non-loopback",
        ],
    );
    assert!(!ok, "--allow-non-loopback must not enable a LIVE policy");
    assert!(err.contains("live_authorized"), "{err}");

    let (_, err, ok) = stdout(
        dir.path(),
        &["serve", "--policy", &policy, "--interval-secs", "0"],
    );
    assert!(!ok, "a zero interval would spin");
    assert!(err.contains("interval-secs"), "{err}");

    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "serve",
            "--policy",
            &policy,
            "--bind",
            "127.0.0.1:not-a-port",
        ],
    );
    assert!(!ok, "an unresolvable bind must be refused");
    assert!(err.contains("bind address"), "{err}");

    let (_, err, ok) = stdout(dir.path(), &["serve"]);
    assert!(!ok, "serve needs a policy");
    assert!(err.contains("--policy"), "{err}");
}

// ---------------------------------------------------------------------------
// MyBook daily dedupe and repair
// ---------------------------------------------------------------------------

/// A valid daily bar for `symbol` on `date` at `hour`:00 UTC.
fn daily_bar(
    symbol: &str,
    date: chrono::NaiveDate,
    hour: u32,
    close: f64,
) -> lucina_trading_core::Bar {
    let timestamp = date.and_hms_opt(hour, 0, 0).unwrap().and_utc();
    lucina_trading_core::Bar::new(
        symbol,
        timestamp,
        close - 0.1,
        close + 0.5,
        close - 0.5,
        close,
        10_000.0,
        Some("EUR"),
    )
}

#[test]
fn ingest_csv_reports_the_duplicates_it_collapsed() {
    // Seed the archive the way two feeds collide: one calendar day carrying both
    // an 08:00 bar and a 00:00 bar, which `upsert_bars` happily keeps apart.
    let day = chrono::NaiveDate::from_ymd_opt(2025, 3, 5).unwrap();
    let seeded = vec![
        daily_bar("VWCEd_EQ", day, 8, 200.0),
        daily_bar("VWCEd_EQ", day, 0, 200.0),
    ];

    // Human run on a freshly seeded duplicate.
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();
    lucina_trading_storage::MyBook::new(&mybook)
        .upsert_bars("VWCEd_EQ", &seeded)
        .unwrap();
    let csv = write(
        dir.path(),
        "vwce.csv",
        "date,open,high,low,close,volume\n2025-03-05,199.9,200.5,199.5,200.0,10000\n",
    );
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
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("0 new bars, 1 updated, 1 collapsed, 1 now stored"),
        "{out}"
    );

    // JSON run on its own freshly seeded duplicate, so the collapse is counted
    // again rather than reporting the archive the human run already repaired.
    let dir2 = tempfile::TempDir::new().unwrap();
    let mybook2 = dir2.path().join("mybook");
    std::fs::create_dir_all(&mybook2).unwrap();
    let mybook2_arg = mybook2.to_string_lossy().into_owned();
    lucina_trading_storage::MyBook::new(&mybook2)
        .upsert_bars("VWCEd_EQ", &seeded)
        .unwrap();
    let (json_out, err, ok) = stdout(
        dir2.path(),
        &[
            "--json",
            "ingest-csv",
            "--symbol",
            "VWCEd_EQ",
            "--input",
            &csv,
            "--currency",
            "EUR",
            "--mybook",
            &mybook2_arg,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&json_out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {json_out}"));
    assert_eq!(report["command"], "ingest-csv");
    assert_eq!(report["bars_added"], 0);
    assert_eq!(report["bars_updated"], 1);
    assert_eq!(report["bars_collapsed"], 1);
    assert_eq!(report["bars_now_stored"], 1);

    // One bar per day remains: the incoming 08:00 bar replaced the stored day.
    let bars = lucina_trading_storage::MyBook::new(&mybook2)
        .load_bars("VWCEd_EQ")
        .unwrap();
    assert_eq!(bars.len(), 1);
    assert_eq!(bars[0].timestamp.format("%H:%M:%S").to_string(), "08:00:00");
}

#[test]
fn mybook_repair_reports_then_fixes_same_date_duplicates() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_arg = mybook.to_string_lossy().into_owned();

    // Twenty calendar days, each carrying an 08:00 bar and a 00:00 bar: forty
    // stored bars over twenty dates, exactly the defect the repair must undo.
    let base = chrono::NaiveDate::from_ymd_opt(2025, 3, 1).unwrap();
    let mut seeded = Vec::new();
    for index in 0..20 {
        let day = base + chrono::Duration::days(index);
        seeded.push(daily_bar("VWCEd_EQ", day, 8, 200.0));
        seeded.push(daily_bar("VWCEd_EQ", day, 0, 200.0));
    }
    let book = lucina_trading_storage::MyBook::new(&mybook);
    book.upsert_bars("VWCEd_EQ", &seeded).unwrap();
    assert_eq!(book.bar_count("VWCEd_EQ").unwrap(), 40);

    // A dry run counts what it would collapse and writes nothing.
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "mybook-repair",
            "--symbol",
            "VWCEd_EQ",
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("dry run, nothing written"), "{out}");
    assert!(out.contains("40 before, 20 after"), "{out}");
    assert!(out.contains("20 dates carried more than one bar"), "{out}");
    assert_eq!(
        lucina_trading_storage::MyBook::new(&mybook)
            .bar_count("VWCEd_EQ")
            .unwrap(),
        40,
        "a dry run must not rewrite the archive"
    );

    let (json_out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "mybook-repair",
            "--symbol",
            "VWCEd_EQ",
            "--mybook",
            &mybook_arg,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&json_out)
        .unwrap_or_else(|error| panic!("--json must parse ({error}): {json_out}"));
    assert_eq!(report["command"], "mybook-repair");
    assert_eq!(report["mode"], "dry run");
    assert_eq!(report["bars_before"], 40);
    assert_eq!(report["bars_after"], 20);
    assert_eq!(report["dates_collapsed"], 20);
    assert_eq!(
        report["sample"].as_array().map(Vec::len).unwrap_or(0),
        10,
        "the sample caps at ten examples"
    );
    assert_eq!(report["first_date"], "2025-03-01");
    assert_eq!(report["last_date"], "2025-03-20");

    // Applying collapses each day to its midnight bar and rewrites the archive.
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "mybook-repair",
            "--symbol",
            "VWCEd_EQ",
            "--mybook",
            &mybook_arg,
            "--apply",
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("apply, archive rewritten"), "{out}");

    let bars = lucina_trading_storage::MyBook::new(&mybook)
        .load_bars("VWCEd_EQ")
        .unwrap();
    assert_eq!(bars.len(), 20);
    assert!(
        bars.iter()
            .all(|bar| bar.timestamp.format("%H:%M:%S").to_string() == "00:00:00"),
        "each day keeps its midnight bar"
    );
}

// ---------------------------------------------------------------------------
// meter / strategies
// ---------------------------------------------------------------------------

/// Bars with a real daily range and a steady drift, long enough for the 200-window
/// averages and the regime question to have anything to say.
fn drift_csv(rows: usize, drift: f64) -> String {
    let mut text = String::from("date,open,high,low,close,volume\n");
    let base = chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
    for index in 0..rows {
        let wiggle = (index as f64 / 4.0).sin() * 2.0;
        let close = 80.0 + drift * index as f64 + wiggle;
        let open = close - drift;
        text.push_str(&format!(
            "{},{open:.2},{:.2},{:.2},{close:.2},1200000\n",
            (base + chrono::Duration::days(index as i64)).format("%Y-%m-%d"),
            open.max(close) + 1.0,
            open.min(close) - 1.0,
        ));
    }
    text
}

/// An archive holding one symbol's daily bars, ready for a read-only question.
fn archive(dir: &Path, mybook: &str, symbol: &str, rows: usize, drift: f64) {
    let csv = write(dir, &format!("{symbol}.csv"), &drift_csv(rows, drift));
    let (_, err, ok) = stdout(
        dir,
        &[
            "ingest-csv",
            "--symbol",
            symbol,
            "--input",
            &csv,
            "--currency",
            "EUR",
            "--mybook",
            mybook,
        ],
    );
    assert!(ok, "{err}");
}

fn meter_json(dir: &Path, mybook: &str, symbol: &str) -> serde_json::Value {
    let (out, err, ok) = stdout(
        dir,
        &["--json", "meter", "--symbol", symbol, "--mybook", mybook],
    );
    assert!(ok, "{err}");
    serde_json::from_str(&out).expect("valid json")
}

#[test]
fn the_meter_reads_a_gauge_from_archived_bars_and_writes_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &["meter", "--symbol", "UPX", "--mybook", &mybook],
    );
    assert!(ok, "{err}");
    for section in [
        "technical rating",
        "strategy consensus",
        "regime",
        "sma(200)",
    ] {
        assert!(out.contains(section), "missing {section} in\n{out}");
    }
    assert!(
        out.contains("A statistical reading of past prices, not advice."),
        "{out}"
    );
    assert!(out.contains("read-only"), "{out}");
    assert!(
        out.contains("--fee-bps"),
        "charging nothing should be said out loud:\n{out}"
    );
    assert!(
        out.contains("weight 0.40"),
        "the weights belong on the page:\n{out}"
    );
    assert!(
        !dir.path().join("lucina-journal.db").exists(),
        "the meter informs a decision, it does not record one"
    );

    let report = meter_json(dir.path(), &mybook, "UPX");
    assert_eq!(report["command"], "meter");
    assert_eq!(report["symbol"], "UPX");
    assert_eq!(report["bars_available"], 300);
    assert_eq!(
        report["strategies_consulted"].as_array().map(Vec::len),
        Some(24)
    );
    assert_eq!(
        report["disclaimer"],
        "A statistical reading of past prices, not advice. It cannot see news, fees or what happens next."
    );
    assert_eq!(report["components"].as_array().map(Vec::len), Some(3));
    let score = report["score"].as_f64().expect("a score");
    assert!((-1.0..=1.0).contains(&score), "score {score}");
    let confidence = report["confidence"].as_f64().expect("a confidence");
    assert!(
        confidence > 0.5,
        "300 bars should be mostly evidence: {confidence}"
    );
    assert!(
        ["strong buy", "buy", "neutral", "sell", "strong sell"]
            .contains(&report["label"].as_str().unwrap_or("")),
        "label {:?}",
        report["label"]
    );
    assert_eq!(
        report["components"][0]["votes"].as_array().map(Vec::len),
        Some(26)
    );
    let indicators: Vec<&str> = report["components"][0]["votes"]
        .as_array()
        .expect("votes")
        .iter()
        .filter_map(|vote| vote["indicator"].as_str())
        .collect();
    for wanted in [
        "sma(10)",
        "ema(200)",
        "ichimoku(9,26,52,26)",
        "vwma(20)",
        "hma(9)",
        "rsi(14)",
        "stoch(14,3,3)",
        "cci(20)",
        "adx(14)",
        "ao(5,34)",
        "momentum(10)",
        "macd(12,26,9)",
        "stochrsi(14,14,3,3)",
        "williamsR(14)",
        "bullBear(13)",
        "uo(7,14,28)",
    ] {
        assert!(indicators.contains(&wanted), "missing {wanted}");
    }
    assert_eq!(
        report["components"][2]["votes"].as_array().map(Vec::len),
        Some(2)
    );
    assert!(report["as_of"].as_str().is_some(), "{report}");
}

#[test]
fn a_rising_archive_and_a_falling_one_point_the_gauge_opposite_ways() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);
    archive(dir.path(), &mybook, "DOWNX", 300, -0.15);

    let up = meter_json(dir.path(), &mybook, "UPX");
    let down = meter_json(dir.path(), &mybook, "DOWNX");
    let up_score = up["score"].as_f64().expect("a score");
    let down_score = down["score"].as_f64().expect("a score");
    assert!(up_score > 0.0, "a rising market read {up_score}");
    assert!(down_score < 0.0, "a falling market read {down_score}");
    // The same market, asked twice, answers the same way to the last bit.
    let again = meter_json(dir.path(), &mybook, "UPX");
    assert_eq!(up, again, "the meter is a function of its bars");
}

#[test]
fn the_meter_admits_a_history_too_short_to_measure() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "NEWX", 8, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &["meter", "--symbol", "NEWX", "--mybook", &mybook],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("nothing could be measured"),
        "eight bars should be reported as no evidence:\n{out}"
    );
    let report = meter_json(dir.path(), &mybook, "NEWX");
    assert_eq!(report["score"], 0.0);
    assert_eq!(report["label"], "neutral");
    assert_eq!(report["confidence"], 0.0);
}

#[test]
fn the_meter_consults_the_rules_it_is_asked_to_and_refuses_the_rest() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "meter",
            "--symbol",
            "UPX",
            "--strategies",
            "macd-trend,sma-cross",
            "--fee-bps",
            "10",
            "--slippage-bps",
            "5",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(
        report["strategies_consulted"],
        serde_json::json!(["macd-trend", "sma-cross"])
    );
    assert_eq!(report["costs"]["fee_bps"], 10.0);
    assert_eq!(report["costs"]["slippage_bps"], 5.0);
    assert_eq!(
        report["components"][1]["votes"].as_array().map(Vec::len),
        Some(2)
    );
    assert!(
        !out.contains("charge no fee"),
        "costs were charged, so no warning is owed:\n{out}"
    );

    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "meter",
            "--symbol",
            "UPX",
            "--strategies",
            "gut-feeling",
            "--mybook",
            &mybook,
        ],
    );
    assert!(!ok, "an id the registry does not hold must be refused");
    assert!(err.contains("unknown strategy"), "{err}");
    assert!(
        err.contains("sma-cross"),
        "the error should say what exists: {err}"
    );

    for (flag, value) in [("--fee-bps", "-1"), ("--slippage-bps", "-0.5")] {
        // The `=` form, because a bare `-1` is a flag as far as the parser is concerned.
        let cost = format!("{flag}={value}");
        let (_, err, ok) = stdout(
            dir.path(),
            &["meter", "--symbol", "UPX", &cost, "--mybook", &mybook],
        );
        assert!(!ok, "{flag} {value} is not a cost");
        assert!(err.contains(flag), "{err}");
        assert!(err.contains("non-negative"), "{err}");
    }

    let (_, err, ok) = stdout(
        dir.path(),
        &["meter", "--symbol", "MISSING", "--mybook", &mybook],
    );
    assert!(!ok, "a symbol that was never ingested cannot be gauged");
    assert!(err.contains("no archived bars"), "{err}");
}

#[test]
fn strategies_lists_the_registry_without_promising_a_backtest() {
    let dir = tempfile::TempDir::new().unwrap();
    let (out, err, ok) = stdout(dir.path(), &["strategies"]);
    assert!(ok, "{err}");
    for id in [
        "bnf-baseline",
        "bnf-crypto",
        "sma-cross",
        "rsi2-reversion",
        "donchian",
        "macd-trend",
        "carver-vol-trend",
        "chan-ou-reversion",
        "tsay-garch-vol",
        "thorp-kelly-mom",
        "bouchaud-ofi",
        "grinold-ic-alpha",
        "lopez-cusum-tb",
        "ilmanen-regime",
        "elder-triple",
        "taleb-convex-tail",
        "intraday-convex-breakout",
        "intraday-vol-expansion",
    ] {
        assert!(out.contains(id), "missing {id} in\n{out}");
    }
    assert!(out.contains("selectable rules"), "{out}");
    assert!(out.contains("--symbol"), "{out}");
    assert!(out.contains("read-only"), "{out}");

    let (out, err, ok) = stdout(dir.path(), &["--json", "strategies"]);
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(report["command"], "strategies");
    assert_eq!(report["count"], 24);
    assert_eq!(report["ids"].as_array().map(Vec::len), Some(24));
    assert!(
        report["benchmark_return"].is_null(),
        "no symbol was given, so no benchmark is invented: {report}"
    );
    let rules = report["rules"].as_array().expect("rules");
    assert_eq!(rules.len(), 24);
    for rule in rules {
        assert!(rule["id"].is_string(), "{rule}");
        assert!(rule["name"].is_string(), "{rule}");
        assert!(rule["description"].is_string(), "{rule}");
        assert!(rule["params"].is_object(), "{rule}");
        assert!(
            rule.get("total_return").is_none(),
            "no symbol was given, so no backtest is invented: {rule}"
        );
    }
}

#[test]
fn strategies_backtests_every_rule_on_archived_bars() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "strategies",
            "--symbol",
            "UPX",
            "--fee-bps",
            "10",
            "--slippage-bps",
            "5",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("rules over 300 bars"), "{out}");
    assert!(out.contains("fee 10.0 bps"), "{out}");
    assert!(out.contains("buy-and-hold over the same bars"), "{out}");
    for column in ["return", "maxDD", "Sharpe", "trades", "edge"] {
        assert!(out.contains(column), "missing {column} in\n{out}");
    }
    assert!(out.contains("read-only"), "{out}");

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "strategies",
            "--symbol",
            "UPX",
            "--fee-bps",
            "10",
            "--slippage-bps",
            "5",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(report["symbol"], "UPX");
    assert_eq!(report["count"], 24);
    assert_eq!(report["bars_available"], 300);
    assert_eq!(report["costs"]["fee_bps"], 10.0);
    assert!(
        report["from"].is_null() && report["to"].is_null(),
        "{report}"
    );
    let benchmark = report["benchmark_return"]
        .as_f64()
        .unwrap_or_else(|| panic!("benchmark_return missing from {report}"));
    assert!(benchmark.is_finite(), "{benchmark} is not a number");
    let rules = report["rules"].as_array().expect("rules");
    assert_eq!(rules.len(), 24);
    for rule in rules {
        for key in ["total_return", "max_drawdown", "sharpe", "periods_per_year"] {
            let value = rule[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{key} missing from {rule}"));
            assert!(value.is_finite(), "{key} {value} is not a number");
        }
        assert!(rule["max_drawdown"].as_f64().unwrap() >= 0.0, "{rule}");
        let trades = rule["trades"].as_u64().expect("trades");
        assert!(trades <= 300, "{trades} trades in 300 bars?");
        assert!(
            ["enter", "hold", "stay out"].contains(&rule["last_signal"].as_str().unwrap_or("")),
            "stance {:?}",
            rule["last_signal"]
        );
        let judged = rule["edge"].is_string();
        let explained = rule["edge_unavailable"].is_string();
        assert!(
            judged != explained,
            "exactly one of the two must speak: {rule}"
        );
    }

    let (_, err, ok) = stdout(
        dir.path(),
        &["strategies", "--symbol", "MISSING", "--mybook", &mybook],
    );
    assert!(!ok, "a symbol with no archive has no backtest to show");
    assert!(err.contains("no archived bars"), "{err}");
}

#[test]
fn strategies_reads_only_the_day_window_the_operator_asked_for() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    // The archive starts on 2024-01-01, so 2024-03-01 through 2024-06-30 is 122 bars.
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "strategies",
            "--symbol",
            "UPX",
            "--from",
            "2024-03-01",
            "--to",
            "2024-06-30",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(report["from"], "2024-03-01");
    assert_eq!(report["to"], "2024-06-30");
    assert_eq!(report["bars_available"], 122);
    let rules = report["rules"].as_array().expect("rules");
    assert_eq!(rules.len(), 24);
    for rule in rules {
        assert_eq!(rule["bars"], 122, "{}", rule["id"]);
        for key in ["total_return", "max_drawdown", "sharpe", "periods_per_year"] {
            let value = rule[key].as_f64().unwrap_or_else(|| panic!("{key}"));
            assert!(value.is_finite(), "{key} {value} is not a number");
        }
    }

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "strategies",
            "--symbol",
            "UPX",
            "--from",
            "2024-03-01",
            "--to",
            "2024-06-30",
            "--mybook",
            &mybook,
        ],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("rules over 122 bars between 2024-03-01 and 2024-06-30"),
        "{out}"
    );
    assert!(out.contains("buy-and-hold over the same bars"), "{out}");

    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "strategies",
            "--symbol",
            "UPX",
            "--from",
            "2025-01-01",
            "--mybook",
            &mybook,
        ],
    );
    assert!(!ok, "a window the archive never saw has no bars to read");
    assert!(err.contains("no archived bars"), "{err}");

    let (_, err, ok) = stdout(
        dir.path(),
        &[
            "strategies",
            "--symbol",
            "UPX",
            "--from",
            "01-03-2024",
            "--mybook",
            &mybook,
        ],
    );
    assert!(!ok, "a day written another way round is refused");
    assert!(err.contains("--from wants a day as YYYY-MM-DD"), "{err}");
}

#[test]
fn the_new_subcommands_document_their_own_flags() {
    let dir = tempfile::TempDir::new().unwrap();
    for (command, flags) in [
        (
            "meter",
            [
                "--symbol",
                "--strategies",
                "--fee-bps",
                "--slippage-bps",
                "--mybook",
            ]
            .to_vec(),
        ),
        (
            "strategies",
            [
                "--symbol",
                "--from",
                "--to",
                "--fee-bps",
                "--slippage-bps",
                "--mybook",
            ]
            .to_vec(),
        ),
    ] {
        let (out, err, ok) = stdout(dir.path(), &[command, "--help"]);
        assert!(ok, "{err}");
        for flag in flags {
            assert!(out.contains(flag), "{command} --help omits {flag}:\n{out}");
        }
        assert!(
            out.contains("--json"),
            "{command} --help omits --json:\n{out}"
        );
    }
    let (out, err, ok) = stdout(dir.path(), &["--help"]);
    assert!(ok, "{err}");
    assert!(out.contains("meter"), "{out}");
    assert!(out.contains("strategies"), "{out}");
}

#[test]
fn omitting_the_cost_flags_charges_the_costs_a_venue_actually_asks_for() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &["meter", "--symbol", "UPX", "--mybook", &mybook],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("fee 25.0 bps and slippage 5.0 bps"),
        "the meter has to say what it charged:\n{out}"
    );
    assert!(
        !out.contains("charge no fee"),
        "the default is not free, so no warning is owed:\n{out}"
    );

    let (out, err, ok) = stdout(
        dir.path(),
        &["--json", "meter", "--symbol", "UPX", "--mybook", &mybook],
    );
    assert!(ok, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(report["costs"]["fee_bps"], 25.0);
    assert_eq!(report["costs"]["slippage_bps"], 5.0);

    let (out, err, ok) = stdout(
        dir.path(),
        &["strategies", "--symbol", "UPX", "--mybook", &mybook],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("fee 25.0 bps, slippage 5.0 bps"),
        "a listing with a symbol backtests, so it names its costs:\n{out}"
    );
}

#[test]
fn a_frictionless_market_is_still_available_to_anyone_who_asks_for_one() {
    let dir = tempfile::TempDir::new().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook = mybook.to_string_lossy().into_owned();
    archive(dir.path(), &mybook, "UPX", 300, 0.15);

    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "meter",
            "--symbol",
            "UPX",
            "--mybook",
            &mybook,
            "--fee-bps",
            "0",
            "--slippage-bps",
            "0",
        ],
    );
    assert!(ok, "{err}");
    assert!(
        out.contains("fee 0.0 bps and slippage 0.0 bps"),
        "an override has to be visible on the page:\n{out}"
    );
    assert!(
        out.contains("charge no fee"),
        "a free market is a favour the meter granted, and it should say so:\n{out}"
    );

    let read = |extra: &[&str]| -> serde_json::Value {
        let mut args = vec!["--json", "meter", "--symbol", "UPX", "--mybook", &mybook];
        args.extend_from_slice(extra);
        let (out, err, ok) = stdout(dir.path(), &args);
        assert!(ok, "{err}");
        serde_json::from_str(&out).expect("valid json")
    };
    let priced = read(&[]);
    let free = read(&["--fee-bps", "0", "--slippage-bps", "0"]);
    assert_eq!(free["costs"]["fee_bps"], 0.0);
    assert_eq!(free["costs"]["slippage_bps"], 0.0);
    assert_ne!(
        priced["components"][1]["votes"].to_string(),
        free["components"][1]["votes"].to_string(),
        "the returns a rule votes on must be the returns after the costs it was charged"
    );
}

#[tokio::test]
async fn ingest_bitvavo_intraday_preserves_hourly_bars_and_drops_open_hour() {
    use chrono::Duration;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let now = chrono::Utc::now();
    let open_hour = now
        .date_naive()
        .and_hms_opt(chrono::Timelike::hour(&now), 0, 0)
        .unwrap()
        .and_utc();
    let h1 = open_hour - Duration::hours(1);
    let h2 = open_hour - Duration::hours(2);
    let h3 = open_hour - Duration::hours(3);

    let payload = serde_json::json!([
        [
            open_hour.timestamp_millis(),
            "41100",
            "41300",
            "41000",
            "41200",
            "12.5"
        ],
        [
            h1.timestamp_millis(),
            "41000",
            "41200",
            "40900",
            "41100",
            "20.0"
        ],
        [
            h2.timestamp_millis(),
            "40800",
            "41100",
            "40750",
            "41000",
            "18.0"
        ],
        [
            h3.timestamp_millis(),
            "40700",
            "40900",
            "40650",
            "40800",
            "15.0"
        ],
    ]);

    Mock::given(method("GET"))
        .and(path("/BTC-EUR/candles"))
        .and(query_param("interval", "1h"))
        .and(query_param("limit", "4"))
        .respond_with(ResponseTemplate::new(200).set_body_json(payload))
        .mount(&server)
        .await;

    let dir = tempfile::tempdir().unwrap();
    let mybook = dir.path().join("mybook");
    std::fs::create_dir_all(&mybook).unwrap();
    let mybook_str = mybook.to_string_lossy().to_string();
    let base = server.uri();
    let (out, err, ok) = stdout(
        dir.path(),
        &[
            "--json",
            "ingest-bitvavo",
            "--market",
            "BTC-EUR",
            "--interval",
            "1h",
            "--days",
            "4",
            "--base-url",
            &base,
            "--mybook",
            &mybook_str,
        ],
    );
    assert!(ok, "stderr={err}");
    let report: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["symbol"], "BTCEUR_1H");
    assert_eq!(report["interval"], "1h");
    assert_eq!(report["bars_received"], 4);
    assert_eq!(report["bars_dropped_open"], 1);
    assert_eq!(report["bars_archived"], 3);
    assert_eq!(report["bars_stored"], 3);
}
