//! `lucina-trading` — the operator's entrypoint into the experiment.
//!
//! Subcommands map one-to-one onto the pipeline: check the machine (`status`),
//! archive market data (`ingest-csv`, `ingest-eu`, `ingest-bitvavo`), judge a rule
//! before risking anything (`backtest`), ask that rule about a position you already
//! hold (`hold-check`), read the gauge for a market and the rules behind it (`meter`,
//! `strategies`), read the book (`report`), look at the demo account
//! (`paper-check`), run one fully audited decision cycle against it
//! (`paper-cycle`), or leave the cycles to a timer and watch them over a read-only
//! local interface (`serve`). `desk` is the owner's own surface: Lucina proposes,
//! the owner approves, and an order goes out only after a confirmation code.
//! `bitvavo-balance` reads that exchange's account and nothing else;
//! `ingest-bitvavo` reads its public candles and nothing else. `compute` is the heavy
//! half on its own machine: it lists the archive, ingests public candles and backtests
//! rules, and holds no credential, places no order and writes no journal.
//! `paper-auto` is the engine that runs those cycles by itself, on simulated fills only:
//! it holds no credential, reaches no order path and moves no money.
//! No subcommand sends an order the owner has not confirmed, and `serve` refuses a
//! policy that asks for live trading.

mod commands;
mod compute;
mod csv;
mod desk;
mod explain;
mod paper_auto;
mod pnl;
mod serve;
mod signals_ext;
mod yahoo;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use chrono::{NaiveDate, Utc};
use clap::{Parser, Subcommand};

use lucina_trading_broker::BitvavoClient;
use lucina_trading_strategy::{DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS};

use commands::{
    BacktestRun, CostModel, IngestBitvavoRun, IngestEuRun, PaperCycleRun, Paths,
    DEFAULT_SYNTHETIC_BARS, DEFAULT_SYNTHETIC_SEED,
};

/// LucinaTrading: the reckless experiment, run with a seatbelt.
#[derive(Debug, Parser)]
#[command(name = "lucina-trading", version, about, long_about = None)]
struct Cli {
    /// Emit machine-readable JSON instead of the human report.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Report the GPU window, MyBook health, journal health and policy verdicts.
    Status {
        /// Policy file to validate. Omit to skip the policy section.
        #[arg(long, value_name = "PATH")]
        policy: Option<PathBuf>,
        /// MyBook archive root. Defaults to $LUCINA_MYBOOK_ROOT or the host mount.
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        /// Local SQLite journal. Defaults to $LUCINA_JOURNAL_PATH or ./lucina-journal.db.
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
    },
    /// Parse an OHLCV CSV and upsert it into the MyBook Parquet archive.
    IngestCsv {
        /// Instrument key used for the archive file, e.g. VWCEd_EQ.
        #[arg(long)]
        symbol: String,
        /// CSV to read: date,open,high,low,close,volume (a header row is accepted).
        #[arg(long)]
        input: PathBuf,
        /// Listing currency for rows the file does not label. Without it and without
        /// a `currency` column, the archive records no currency and FX fees cannot be
        /// priced later.
        #[arg(long, value_name = "CODE")]
        currency: Option<String>,
        /// Keep every timestamp the file carries instead of collapsing same-date rows
        /// to one bar per UTC day, for a CSV of intraday candles.
        #[arg(long)]
        intraday: bool,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// Fetch European daily bars from Yahoo Finance and merge them into MyBook.
    IngestEu {
        /// Comma-separated tickers, e.g. `VWCEd_EQ,SAPd_EQ`. Defaults to every
        /// row of the EU mapping table.
        #[arg(long, value_delimiter = ',', value_name = "TICKERS")]
        symbols: Vec<String>,
        /// Chart window to request: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max.
        #[arg(long, default_value = yahoo::DEFAULT_RANGE, value_name = "RANGE")]
        range: String,
        /// Replace or add a mapping as `TICKER:YAHOO_SYMBOL:CURRENCY[:VENUE]`.
        /// Repeatable, e.g. `--map ASMLa_EQ:ASML.AS:EUR`.
        #[arg(long = "map", value_name = "SPEC")]
        map: Vec<String>,
        /// Chart host override, for a mirror. Never a trading endpoint.
        #[arg(long, value_name = "URL")]
        base_url: Option<String>,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// Fetch completed candles from Bitvavo's public API and merge them into MyBook.
    IngestBitvavo {
        /// Bitvavo market to read, e.g. BTC-EUR.
        #[arg(long, value_name = "MARKET")]
        market: String,
        /// MyBook instrument key. Defaults to the market without its dash for 1d
        /// (BTCEUR), or `<MARKET>_<INTERVAL>` for intraday (e.g. BTCEUR_1H, BTCEUR_15M).
        #[arg(long, value_name = "SYMBOL")]
        symbol: Option<String>,
        /// Bitvavo candle interval (e.g. 5m, 15m, 30m, 1h, 4h, 1d).
        #[arg(long, default_value = commands::BITVAVO_INTERVAL, value_name = "INTERVAL")]
        interval: String,
        /// Candles to request, 1 up to the most one exchange call may ask for (1000).
        #[arg(long, default_value_t = commands::DEFAULT_BITVAVO_DAYS, value_name = "N")]
        days: usize,
        /// REST host override, for a mirror. Never a trading endpoint.
        #[arg(long, value_name = "URL")]
        base_url: Option<String>,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// Collapse same-date duplicate daily bars in one symbol's MyBook archive.
    MybookRepair {
        /// Instrument key as archived in MyBook, e.g. BTCEUR.
        #[arg(long)]
        symbol: String,
        /// MyBook archive root. Defaults to $LUCINA_MYBOOK_ROOT or the host mount.
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        /// Rewrite the archive; without it this is a dry run that writes nothing.
        #[arg(long)]
        apply: bool,
    },
    /// Run the BNF baseline over archived or synthetic bars and journal the audit trail.
    Backtest {
        #[arg(long)]
        symbol: String,
        #[arg(long, value_name = "PATH")]
        policy: PathBuf,
        /// Benchmark instrument to buy-and-hold against, read from MyBook.
        #[arg(long)]
        benchmark: Option<String>,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        /// Use the deterministic synthetic fixture instead of archived bars.
        #[arg(long)]
        synthetic_demo: bool,
        /// Number of synthetic bars to generate (with --synthetic-demo).
        #[arg(long, default_value_t = DEFAULT_SYNTHETIC_BARS)]
        bars: usize,
        /// Seed for the synthetic fixture (with --synthetic-demo).
        #[arg(long, default_value_t = DEFAULT_SYNTHETIC_SEED)]
        seed: u64,
        /// Fixed commission charged per simulated fill.
        #[arg(long, value_name = "AMOUNT", default_value_t = 0.0)]
        commission_per_order: f64,
        /// Assumed full quoted spread in basis points.
        #[arg(long, value_name = "BPS", default_value_t = 0.0)]
        spread_bps: f64,
        /// Adverse selection applied to every fill, in basis points.
        #[arg(long, value_name = "BPS", default_value_t = 0.0)]
        slippage_bps: f64,
        /// Currency conversion fee, in basis points, for foreign listings.
        #[arg(long, value_name = "BPS", default_value_t = 0.0)]
        fx_fee_bps: f64,
        /// Venue fee on every fill, buy and sell, in basis points of fill notional.
        #[arg(long, value_name = "BPS", default_value_t = 0.0)]
        fee_bps: f64,
        /// Rule set to run: `baseline` is the published reference, `crypto` the
        /// volatility-scaled starting values documented in the strategy crate.
        #[arg(long, value_name = "NAME", default_value = "baseline")]
        profile: String,
        /// Override the annualisation; default 365 when the bars trade on weekends
        /// (crypto), else 252.
        #[arg(long, value_name = "N")]
        periods_per_year: Option<f64>,
    },
    /// Report what the book is worth, up or down by how much, and why.
    Report {
        /// Policy file, for the declared starting capital and base currency.
        #[arg(long, value_name = "PATH")]
        policy: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
    },
    /// Ask the rules about a position you hold: hold or exit, and why. Read-only.
    HoldCheck {
        /// Instrument key as archived in MyBook, e.g. BTCEUR.
        #[arg(long)]
        symbol: String,
        /// Policy file, for the base currency and the authorized universe.
        #[arg(long, value_name = "PATH")]
        policy: PathBuf,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        /// Price the position was opened at, in the listing currency.
        #[arg(long, value_name = "PRICE")]
        entry_price: f64,
        /// Units held.
        #[arg(long, value_name = "QTY")]
        quantity: f64,
        /// Day the position was opened, YYYY-MM-DD.
        #[arg(long, value_name = "DATE")]
        entry_date: String,
        /// Rule set to judge the holding with: `baseline` or the crypto starting values.
        #[arg(long, value_name = "NAME", default_value = "baseline")]
        profile: String,
    },
    /// Read the Lucina meter for one market: the gauge, its parts and their reasons.
    /// Read-only — it informs a decision, it never places one.
    Meter {
        /// Instrument key as archived in MyBook, e.g. BTCEUR.
        #[arg(long)]
        symbol: String,
        /// Comma-separated rule ids whose consensus counts, e.g. `sma-cross,macd-trend`.
        /// Defaults to every rule the registry holds.
        #[arg(long, value_delimiter = ',', value_name = "IDS")]
        strategies: Vec<String>,
        /// Venue fee the consensus backtests charge per side, in basis points. Zero is
        /// allowed, but only when asked for: a rule that works free works nowhere.
        #[arg(long, value_name = "BPS", default_value_t = DEFAULT_FEE_BPS)]
        fee_bps: f64,
        /// Adverse price moved against every simulated fill, in basis points.
        #[arg(long, value_name = "BPS", default_value_t = DEFAULT_SLIPPAGE_BPS)]
        slippage_bps: f64,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// List the selectable strategies, and how each would have done on a symbol's bars.
    Strategies {
        /// Instrument key to backtest each rule on. Omit to only list the registry.
        #[arg(long)]
        symbol: Option<String>,
        /// First UTC day to read, YYYY-MM-DD, inclusive. Defaults to the archive's first bar.
        #[arg(long, value_name = "DATE")]
        from: Option<String>,
        /// Last UTC day to read, YYYY-MM-DD, inclusive. Defaults to the archive's last bar.
        #[arg(long, value_name = "DATE")]
        to: Option<String>,
        /// Venue fee on every fill, buy and sell, in basis points.
        #[arg(long, value_name = "BPS", default_value_t = DEFAULT_FEE_BPS)]
        fee_bps: f64,
        /// Adverse price moved against every simulated fill, in basis points.
        #[arg(long, value_name = "BPS", default_value_t = DEFAULT_SLIPPAGE_BPS)]
        slippage_bps: f64,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// Read the Bitvavo account balance. Read-only: prices in, nothing out.
    BitvavoBalance {
        /// Directory holding the API key and secret files.
        #[arg(long, value_name = "PATH")]
        secrets_dir: Option<PathBuf>,
    },
    /// Read the Trading 212 demo account and reconcile it against the journal.
    PaperCheck {
        #[arg(long, value_name = "PATH")]
        policy: Option<PathBuf>,
        /// Directory holding the API key and secret files.
        #[arg(long, value_name = "PATH")]
        secrets_dir: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
    },
    /// One audited paper cycle: signal, risk gate, journal, optional demo order.
    PaperCycle {
        #[arg(long)]
        symbol: String,
        /// Trading 212 ticker used when placing the order.
        #[arg(long)]
        ticker: String,
        #[arg(long, value_name = "PATH")]
        policy: PathBuf,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        /// Decide and log, but never submit an order.
        #[arg(long)]
        dry_run: bool,
        /// Activate the shutdown policy for this cycle (operator kill switch): no
        /// new entries, and a cancel-and-hold policy pulls every working order.
        #[arg(long)]
        halt: bool,
    },
    /// Run the autonomous paper-trading engine: judge the roster over live Bitvavo
    /// candles and outside context, evolve how much each rule is trusted, and record
    /// what it would have done with simulated fills. Paper money only — no broker
    /// credential, no order path, no money movement.
    PaperAuto {
        /// Comma-separated Bitvavo EUR markets to trade.
        #[arg(long, default_value = paper_auto::DEFAULT_MARKETS, value_name = "CSV")]
        markets: String,
        /// Candle cadence the rules are read on.
        #[arg(long, default_value = paper_auto::DEFAULT_INTERVAL, value_name = "INTERVAL")]
        interval: String,
        /// The paper bankroll a fresh state starts with, in EUR.
        #[arg(long, default_value_t = paper_auto::DEFAULT_CAPITAL_EUR, value_name = "EUR")]
        capital: f64,
        /// Simulated venue fee, in basis points, charged on both sides.
        #[arg(long, default_value_t = paper_auto::DEFAULT_FEE_BPS, value_name = "BPS")]
        fee_bps: f64,
        /// Simulated adverse fill slippage, in basis points, charged on both sides.
        #[arg(long, default_value_t = paper_auto::DEFAULT_SLIPPAGE_BPS, value_name = "BPS")]
        slippage_bps: f64,
        /// Thompson-sampling weight exploration temperature, in `0.0..=1.0`.
        #[arg(
            long,
            default_value_t = paper_auto::DEFAULT_EXPLORATION_TEMP,
            value_name = "TEMP"
        )]
        exploration_temp: f64,
        /// Seconds between cycles when running continuously.
        #[arg(long, default_value_t = paper_auto::DEFAULT_POLL_SECS, value_name = "SECS")]
        poll_secs: u64,
        /// Run exactly one complete cycle, then exit. Ideal for cron and for testing.
        #[arg(long)]
        once: bool,
        /// The JSON state file the engine continues from. Defaults to the sibling of
        /// the MyBook root named `paper-auto-state.json` (matching `desk`).
        #[arg(long, value_name = "PATH")]
        state_file: Option<PathBuf>,
        /// The append-only JSONL thinking and trigger log. Defaults to the sibling of
        /// the MyBook root named `paper-thinking.jsonl` (matching `desk`).
        #[arg(long, value_name = "PATH")]
        thinking_log: Option<PathBuf>,
        /// MyBook archive root. Defaults to $LUCINA_MYBOOK_ROOT or the host mount.
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
    },
    /// Run the trading desk: Lucina proposes, the owner approves, and only then
    /// does an order go out. Loopback HTTP, authenticated by a token file.
    Desk {
        /// Policy file, for the authorized instruments, the limits and the capital.
        #[arg(long, value_name = "PATH")]
        policy: PathBuf,
        /// Address to serve on. Outside the loopback range it needs --allow-non-loopback.
        #[arg(long, default_value = serve::DEFAULT_BIND, value_name = "ADDR:PORT")]
        bind: String,
        /// The file holding the token every authenticated route demands: a regular
        /// file, mode 0600, owned by the running user, at least 32 bytes.
        #[arg(long, value_name = "PATH")]
        token_file: PathBuf,
        /// MyBook archive root. Defaults to $LUCINA_MYBOOK_ROOT or the host mount.
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        /// Local SQLite journal. Defaults to $LUCINA_JOURNAL_PATH or ./lucina-journal.db.
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        /// Directory holding the venue API key and secret files.
        #[arg(long, value_name = "PATH")]
        secrets_dir: Option<PathBuf>,
        /// The paper engine's state file, read by `GET /api/paper-auto`. Defaults to
        /// the sibling of the MyBook root named `paper-auto-state.json`.
        #[arg(long, value_name = "PATH")]
        paper_state: Option<PathBuf>,
        /// The paper engine's thinking log, whose last lines `GET /api/paper-auto`
        /// answers. Defaults to the sibling of the MyBook root named
        /// `paper-thinking.jsonl`.
        #[arg(long, value_name = "PATH")]
        paper_log: Option<PathBuf>,
        /// Allow a bind address other than 127.0.0.1 or ::1.
        #[arg(long)]
        allow_non_loopback: bool,
    },
    /// Run the heavy half of Lucina on its own machine: archive listings, ingest and
    /// rule backtests over loopback HTTP. Read-only — no credential, no order, no
    /// journal write, no money.
    Compute {
        /// Address to serve on. Outside the loopback range it needs --allow-non-loopback.
        #[arg(long, default_value = compute::DEFAULT_BIND, value_name = "ADDR:PORT")]
        bind: String,
        /// The file holding the token every authenticated route demands: a regular
        /// file, mode 0600, owned by the running user, at least 32 bytes.
        #[arg(long, value_name = "PATH")]
        token_file: PathBuf,
        /// MyBook archive root. Defaults to $LUCINA_MYBOOK_ROOT or the host mount.
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        /// Allow a bind address other than 127.0.0.1 or ::1.
        #[arg(long)]
        allow_non_loopback: bool,
    },
    /// Run paper cycles on a timer and serve read-only status over loopback HTTP.
    Serve {
        /// Policy file, for the authorized instruments, the limits and the capital.
        #[arg(long, value_name = "PATH")]
        policy: PathBuf,
        /// Address to serve on. Outside the loopback range it needs --allow-non-loopback.
        #[arg(long, default_value = serve::DEFAULT_BIND, value_name = "ADDR:PORT")]
        bind: String,
        /// Seconds between cycles.
        #[arg(long, default_value_t = serve::DEFAULT_INTERVAL_SECS, value_name = "SECS")]
        interval_secs: u64,
        #[arg(long, value_name = "PATH")]
        mybook: Option<PathBuf>,
        #[arg(long, value_name = "PATH")]
        journal: Option<PathBuf>,
        /// Decide and journal every cycle, but never submit an order.
        #[arg(long)]
        dry_run: bool,
        /// Where orders go: the Trading 212 demo account, or a local book priced
        /// from live data. `auto` takes the demo account when its credentials are
        /// present and the local book otherwise.
        #[arg(long, value_enum, default_value_t = serve::Venue::Auto)]
        venue: serve::Venue,
        /// Allow a bind address other than 127.0.0.1 or ::1.
        #[arg(long)]
        allow_non_loopback: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("error: cannot start the async runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(dispatch(&cli)) {
        Ok(rendered) => {
            println!("{}", rendered.render(cli.json));
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            for cause in error.chain().skip(1) {
                eprintln!("  caused by: {cause}");
            }
            ExitCode::FAILURE
        }
    }
}

/// A cost quoted in basis points has to be a finite, non-negative number to mean
/// anything; a negative fee is a subsidy nobody negotiated.
fn checked_bps(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(anyhow::anyhow!(
            "--{name} must be a finite non-negative number"
        ));
    }
    Ok(())
}

async fn dispatch(cli: &Cli) -> Result<commands::Rendered> {
    let now = Utc::now();
    match &cli.command {
        Command::Status {
            policy,
            mybook,
            journal,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: journal.clone(),
            };
            commands::status(policy.as_deref(), &paths, now)
        }
        Command::IngestCsv {
            symbol,
            input,
            currency,
            intraday,
            mybook,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: None,
            };
            commands::ingest_csv(symbol, input, currency.as_deref(), &paths, *intraday)
        }
        Command::IngestEu {
            symbols,
            range,
            map,
            base_url,
            mybook,
        } => {
            let instruments = yahoo::resolve_universe(symbols, map)
                .context("cannot resolve the EU instrument table")?;
            let client = match base_url {
                Some(url) => yahoo::YahooClient::with_base_url(url),
                None => yahoo::YahooClient::new(),
            };
            let run = IngestEuRun {
                instruments,
                range: range.clone(),
                client,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
            };
            commands::ingest_eu(&run).await.context("eu ingest failed")
        }
        Command::IngestBitvavo {
            market,
            symbol,
            interval,
            days,
            base_url,
            mybook,
        } => {
            let client = match base_url {
                Some(url) => BitvavoClient::public().with_base_url(url),
                None => BitvavoClient::public(),
            };
            let run = IngestBitvavoRun {
                market: market.clone(),
                symbol: symbol.clone(),
                interval: interval.clone(),
                days: *days,
                client,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
                now,
            };
            commands::ingest_bitvavo(&run).await
        }
        Command::MybookRepair {
            symbol,
            mybook,
            apply,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: None,
            };
            commands::mybook_repair(symbol, &paths, *apply)
        }
        Command::Backtest {
            symbol,
            policy,
            benchmark,
            mybook,
            journal,
            synthetic_demo,
            bars,
            seed,
            commission_per_order,
            spread_bps,
            slippage_bps,
            fx_fee_bps,
            fee_bps,
            profile,
            periods_per_year,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: journal.clone(),
            };
            let costs = CostModel {
                commission_per_order: *commission_per_order,
                spread_bps: *spread_bps,
                slippage_bps: *slippage_bps,
                fx_fee_bps: *fx_fee_bps,
                fee_bps: *fee_bps,
            };
            for (name, value) in [
                ("commission-per-order", *commission_per_order),
                ("spread-bps", *spread_bps),
                ("slippage-bps", *slippage_bps),
                ("fx-fee-bps", *fx_fee_bps),
                ("fee-bps", *fee_bps),
                ("bars", *bars as f64),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(anyhow::anyhow!(
                        "--{name} must be a finite non-negative number"
                    ));
                }
            }
            let run = BacktestRun {
                symbol: symbol.clone(),
                benchmark: benchmark.clone(),
                policy_path: policy.clone(),
                synthetic_demo: *synthetic_demo,
                bars: *bars,
                seed: *seed,
                costs,
                profile: profile
                    .parse()
                    .map_err(|reason: String| anyhow::anyhow!(reason))?,
                paths,
                now,
            };
            commands::backtest_with_periods_per_year(&run, *periods_per_year)
                .context("backtest cycle failed")
        }
        Command::Report {
            policy,
            mybook,
            journal,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: journal.clone(),
            };
            commands::report(policy.as_deref(), &paths, now)
                .await
                .context("report failed")
        }
        Command::HoldCheck {
            symbol,
            policy,
            mybook,
            entry_price,
            quantity,
            entry_date,
            profile,
        } => {
            let entry_date = NaiveDate::parse_from_str(entry_date, "%Y-%m-%d")
                .with_context(|| format!("--entry-date must be YYYY-MM-DD, got {entry_date:?}"))?;
            let run = commands::HoldCheckRun {
                symbol: symbol.clone(),
                policy_path: policy.clone(),
                entry_price: *entry_price,
                quantity: *quantity,
                entry_date,
                profile: profile
                    .parse()
                    .map_err(|reason: String| anyhow::anyhow!(reason))?,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
            };
            commands::hold_check(&run).context("hold check failed")
        }
        Command::Meter {
            symbol,
            strategies,
            fee_bps,
            slippage_bps,
            mybook,
        } => {
            checked_bps("fee-bps", *fee_bps)?;
            checked_bps("slippage-bps", *slippage_bps)?;
            let run = commands::MeterRun {
                symbol: symbol.clone(),
                strategies: strategies.clone(),
                fee_bps: *fee_bps,
                slippage_bps: *slippage_bps,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
            };
            commands::meter(&run).context("meter failed")
        }
        Command::Strategies {
            symbol,
            from,
            to,
            fee_bps,
            slippage_bps,
            mybook,
        } => {
            checked_bps("fee-bps", *fee_bps)?;
            checked_bps("slippage-bps", *slippage_bps)?;
            let run = commands::StrategiesRun {
                symbol: symbol.clone(),
                from: from.clone(),
                to: to.clone(),
                fee_bps: *fee_bps,
                slippage_bps: *slippage_bps,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
            };
            commands::strategies(&run).context("strategies failed")
        }
        Command::BitvavoBalance { secrets_dir } => {
            commands::bitvavo_balance(secrets_dir.as_deref())
                .await
                .context("bitvavo balance failed")
        }
        Command::PaperCheck {
            policy,
            secrets_dir,
            journal,
        } => {
            let paths = Paths {
                mybook: None,
                journal: journal.clone(),
            };
            commands::paper_check(policy.as_deref(), secrets_dir.as_deref(), &paths, now)
                .await
                .context("paper check failed")
        }
        Command::PaperCycle {
            symbol,
            ticker,
            policy,
            mybook,
            journal,
            dry_run,
            halt,
        } => {
            let paths = Paths {
                mybook: mybook.clone(),
                journal: journal.clone(),
            };
            let run = PaperCycleRun {
                symbol: symbol.clone(),
                ticker: ticker.clone(),
                policy_path: policy.clone(),
                dry_run: *dry_run,
                halt: *halt,
                paths,
                now,
            };
            commands::paper_cycle(&run)
                .await
                .context("paper cycle failed")
        }
        Command::Desk {
            policy,
            bind,
            token_file,
            mybook,
            journal,
            secrets_dir,
            paper_state,
            paper_log,
            allow_non_loopback,
        } => {
            let config = desk::DeskConfig {
                policy_path: policy.clone(),
                bind: bind.clone(),
                token_file: token_file.clone(),
                secrets_dir: secrets_dir.clone(),
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: journal.clone(),
                },
                paper_state: paper_state.clone(),
                paper_log: paper_log.clone(),
                allow_non_loopback: *allow_non_loopback,
                json: cli.json,
            };
            desk::run(config).await.context("desk failed")
        }
        Command::PaperAuto {
            markets,
            interval,
            capital,
            fee_bps,
            slippage_bps,
            exploration_temp,
            poll_secs,
            once,
            state_file,
            thinking_log,
            mybook,
        } => {
            paper_auto::check_capital(*capital)?;
            checked_bps("fee-bps", *fee_bps)?;
            checked_bps("slippage-bps", *slippage_bps)?;
            paper_auto::check_temp(*exploration_temp)?;
            paper_auto::check_poll_secs(*poll_secs)?;
            let markets = paper_auto::parse_markets(markets)?;
            let interval = paper_auto::check_interval(interval)?;
            let paths = Paths {
                mybook: mybook.clone(),
                journal: None,
            };
            let mybook_root = paths.mybook().root().to_path_buf();
            let resolved_state = state_file.clone().unwrap_or_else(|| {
                paper_auto::default_beside_mybook(&mybook_root, paper_auto::STATE_FILE_NAME)
            });
            let resolved_log = thinking_log.clone().unwrap_or_else(|| {
                paper_auto::default_beside_mybook(&mybook_root, paper_auto::THINKING_LOG_NAME)
            });
            let config = paper_auto::PaperAutoConfig {
                markets,
                interval,
                capital_eur: *capital,
                fee_bps: *fee_bps,
                slippage_bps: *slippage_bps,
                exploration_temp: *exploration_temp,
                poll_secs: *poll_secs,
                once: *once,
                state_file: resolved_state,
                thinking_log: resolved_log,
                paths,
                client: BitvavoClient::public(),
                signals: signals_ext::SignalsClient::new(),
                seed: paper_auto::startup_seed(),
            };
            paper_auto::PaperAuto::new(config)
                .run()
                .await
                .context("paper-auto failed")
        }
        Command::Compute {
            bind,
            token_file,
            mybook,
            allow_non_loopback,
        } => {
            let config = compute::ComputeConfig {
                bind: bind.clone(),
                token_file: token_file.clone(),
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: None,
                },
                allow_non_loopback: *allow_non_loopback,
                json: cli.json,
            };
            compute::run(config).await.context("compute failed")
        }
        Command::Serve {
            policy,
            bind,
            interval_secs,
            mybook,
            journal,
            dry_run,
            venue,
            allow_non_loopback,
        } => {
            let config = serve::ServeConfig {
                policy_path: policy.clone(),
                bind: bind.clone(),
                interval_secs: *interval_secs,
                paths: Paths {
                    mybook: mybook.clone(),
                    journal: journal.clone(),
                },
                dry_run: *dry_run,
                venue: *venue,
                allow_non_loopback: *allow_non_loopback,
                json: cli.json,
            };
            serve::run(config).await.context("serve failed")
        }
    }
}
