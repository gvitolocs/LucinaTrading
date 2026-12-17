//! `lucina-trading compute` — the heavy half of Lucina, on a machine of its own.
//!
//! The desk proposes and the owner confirms; this process does the arithmetic the desk
//! is too small to carry: it lists what MyBook holds, pulls completed Bitvavo candles,
//! runs every rule in the registry over an archive, a window, or a whole sweep of symbols
//! and cost regimes, draws a forward scenario fan over the same bars, and reads the
//! outside world — live fees, sentiment, funding and the wire — into one context. It is
//! meant to run on `nezopt` while the desk runs on `tetris`.
//!
//! What it is not: it reads no broker credential, places no order, writes no journal row
//! and moves no money. The only thing it writes is the Parquet bars an ingest route was
//! asked for, and the only network it reaches is public and read-only: Bitvavo's candles
//! and its book, the fear and greed index, a perp premium index and the wire's RSS. Those
//! last four are context rather than a signal — each one degrades into a record when it
//! does not answer, and nothing here turns a reading of the world into an order.
//!
//! Three things hold the design together:
//!
//! * every route but `GET /health` demands the same token, read the same way and
//!   compared in the same constant time as the desk's — [`crate::desk::Token`] is
//!   shared rather than copied, so neither surface can weaken the other's check;
//! * the CPU work runs on [`tokio::task::spawn_blocking`] and never on the runtime that
//!   answers the requests, with a sweep bounding itself by a semaphore;
//! * every refusal carries `{"error":{"code","message"}}`, the desk's own contract.

use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response as HttpResponse};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{NaiveDate, SecondsFormat, Utc};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;

use lucina_trading_broker::bitvavo::{CANDLE_INTERVALS, MAX_CANDLE_LIMIT};
use lucina_trading_broker::BitvavoClient;
use lucina_trading_core::Bar;
use lucina_trading_storage::MyBook;
use lucina_trading_strategy::backtest::buy_and_hold;
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::{
    periods_per_year_of, simulate_scenarios, stochastic_ensemble, Registry, RuleBacktest,
    RuleCosts, ScenarioConfig, ScenarioRegime, ScenarioReport, StochasticEnsemble,
    DEFAULT_BLOCK_LEN, DEFAULT_FEE_BPS, DEFAULT_HORIZON_BARS, DEFAULT_PATHS, DEFAULT_SLIPPAGE_BPS,
    MAX_BLOCK_LEN, MAX_HORIZON_BARS, MAX_PATHS, MIN_BLOCK_LEN, MIN_HISTORY_BARS, MIN_HORIZON_BARS,
    MIN_PATHS,
};

use crate::commands::{self, Paths, Rendered};
use crate::desk::{presented_token, unauthorized, DeskError, Token};
use crate::serve;
use crate::signals_ext::{
    ExternalContext, FeedStatus, SignalsClient, BITVAVO_MAKER_FEE_BPS, BITVAVO_TAKER_FEE_BPS,
    TAKER_SLIPPAGE_BPS_PER_SIDE,
};

/// Address the compute server binds when the operator names none.
pub const DEFAULT_BIND: &str = "127.0.0.1:18769";
/// Cap on one request's body, so a caller cannot grow the process with a sweep.
pub const MAX_REQUEST_BYTES: usize = 256 * 1024;
/// A heavy backtest is allowed five minutes before the server gives up on it.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// How many symbols one sweep may name.
pub const MAX_SYMBOLS: usize = 20;
/// How many cost regimes one sweep may name.
pub const MAX_REGIMES: usize = 6;
/// Maximum characters a custom regime label may carry.
pub const MAX_REGIME_LABEL_LEN: usize = 64;
/// How many CPU-bound rule runs one sweep may have in flight at once.
pub const SWEEP_CONCURRENCY: usize = 4;
/// Candle interval `POST /compute/ingest` reads when the caller names none.
pub const DEFAULT_INTERVAL: &str = "1d";
/// Candles `POST /compute/ingest` reads when the caller names none.
pub const DEFAULT_INGEST_DAYS: usize = 1000;
/// The capital one rule's backtest starts from, as `lucina-trading strategies` does.
pub const BACKTEST_CAPITAL: f64 = 1_000.0;
/// Basis points to a fraction of the notional.
pub const BPS: f64 = 10_000.0;
/// The route that answers without a token, so a host can see the server is up.
pub const HEALTH_PATH: &str = "/health";
/// The window a whole-archive sweep run reports under.
pub const SPLIT_FULL: &str = "full";
/// The window a split sweep reports before `oos_from` under.
pub const SPLIT_IN_SAMPLE: &str = "in_sample";
/// The window a split sweep reports from `oos_from` onwards under.
pub const SPLIT_OUT_OF_SAMPLE: &str = "out_of_sample";
/// The friction `POST /compute/scenarios` charges when the caller names none: the maker
/// regime `default_regimes` already prices, the cheapest way to rest an order.
pub const SCENARIO_FEE_BPS: f64 = 15.0;
pub const SCENARIO_SLIPPAGE_BPS: f64 = 2.0;
/// The exploration temperature the sleeve draws at when the caller names none: enough to
/// move a rule's weight, not enough to overwrite the rule's own backtest.
pub const DEFAULT_EXPLORATION_TEMP: f64 = 0.15;
/// The paths `POST /compute/outlook` draws when the caller names none. Smaller than a pure
/// scenario run's, because the same request also waits on four live feeds.
pub const DEFAULT_OUTLOOK_PATHS: usize = 300;
/// The execution modes `POST /compute/outlook` prices a round trip under.
pub const EXECUTION_MODES: [&str; 2] = ["maker", "taker"];

// ---------------------------------------------------------------------------
// The cost regimes a sweep runs under
// ---------------------------------------------------------------------------

/// One execution-cost assumption: what the venue charges per side and how far the price
/// moves against every fill.
#[derive(Debug, Clone, PartialEq)]
pub struct Regime {
    pub label: String,
    pub fee_bps: f64,
    pub slippage_bps: f64,
}

impl Regime {
    pub fn value(&self) -> Value {
        json!({
            "label": self.label,
            "fee_bps": self.fee_bps,
            "slippage_bps": self.slippage_bps,
        })
    }
}

/// The regimes a sweep runs when the caller names none: a taker pays the most, a maker
/// rests an order and pays less, and a gross run charges nothing at all so the rule can
/// be read without friction.
pub fn default_regimes() -> Vec<Regime> {
    vec![
        Regime {
            label: "taker".to_string(),
            fee_bps: 25.0,
            slippage_bps: 5.0,
        },
        Regime {
            label: "maker".to_string(),
            fee_bps: 15.0,
            slippage_bps: 2.0,
        },
        Regime {
            label: "gross".to_string(),
            fee_bps: 0.0,
            slippage_bps: 0.0,
        },
    ]
}

// ---------------------------------------------------------------------------
// The server
// ---------------------------------------------------------------------------

/// What `lucina-trading compute` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct ComputeConfig {
    pub bind: String,
    pub token_file: PathBuf,
    pub paths: Paths,
    pub allow_non_loopback: bool,
    pub json: bool,
}

/// One compute process: the token it demands, the archive it reads and the address it
/// answers on. Nothing else is held, because nothing else is written.
pub struct Compute {
    token: Arc<Token>,
    paths: Paths,
    bind_addr: SocketAddr,
    rule_count: usize,
    permits: Arc<Semaphore>,
    context_permits: Arc<Semaphore>,
    signals: Arc<SignalsClient>,
    seed_counter: AtomicU64,
}

impl Compute {
    /// Build the server, refusing to start on anything the operator has not set up.
    pub fn new(config: &ComputeConfig) -> Result<Self> {
        let token = Token::load(&config.token_file)?;
        let bind_addr = serve::authorize_bind(&config.bind, config.allow_non_loopback)
            .map_err(|error| anyhow!("compute: {error}"))?;
        Ok(Self {
            token: Arc::new(token),
            paths: config.paths.clone(),
            bind_addr,
            rule_count: Registry::builtin().len(),
            permits: Arc::new(Semaphore::new(SWEEP_CONCURRENCY)),
            context_permits: Arc::new(Semaphore::new(SWEEP_CONCURRENCY)),
            signals: Arc::new(SignalsClient::new()),
            seed_counter: AtomicU64::new(startup_seed()),
        })
    }

    pub fn permits(&self) -> Arc<Semaphore> {
        Arc::clone(&self.permits)
    }

    pub fn context_permits(&self) -> Arc<Semaphore> {
        Arc::clone(&self.context_permits)
    }

    pub fn signals(&self) -> &SignalsClient {
        &self.signals
    }

    pub fn next_seed(&self) -> u64 {
        let step = self.seed_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos() as u64);
        let mut z = (step ^ nanos).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn token(&self) -> &Token {
        &self.token
    }

    pub fn paths(&self) -> &Paths {
        &self.paths
    }

    pub fn book(&self) -> MyBook {
        self.paths.mybook()
    }

    pub fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    pub fn rule_count(&self) -> usize {
        self.rule_count
    }
}

/// `lucina-trading compute`: bind the surface and run until the process is stopped.
pub async fn run(config: ComputeConfig) -> Result<Rendered> {
    let compute = Arc::new(Compute::new(&config)?);
    let listener = TcpListener::bind(compute.bind_addr())
        .await
        .with_context(|| format!("cannot bind {}", compute.bind_addr()))?;
    let bound = listener.local_addr().context("the bound address cannot be read back")?;

    if !config.json {
        announce(&config, &compute, bound);
    }

    serve_http(listener, Arc::clone(&compute)).await?;

    Ok(Rendered {
        value: json!({
            "command": "compute",
            "bind": bound.to_string(),
        }),
        lines: vec![format!("stopped       compute on {bound}")],
    })
}

/// What the operator sees before the first request lands. Nothing here names a key, a
/// secret or a signature, because there is none to name.
fn announce(config: &ComputeConfig, compute: &Compute, bound: SocketAddr) {
    let health = compute.book().check_health();
    println!(
        "serving       the compute server on {bound}: archive listings, public candle ingest and \
         rule backtests over HTTP"
    );
    println!(
        "storage       mybook {} · {}",
        health.root.display(),
        if health.available {
            "available"
        } else {
            "UNAVAILABLE"
        },
    );
    println!(
        "token         {} · {} bytes, mode 0600, owned by the running user",
        config.token_file.display(),
        compute.token().bytes().len()
    );
    println!(
        "registry      {} rules · at most {MAX_SYMBOLS} symbols and {MAX_REGIMES} regimes per \
         sweep",
        compute.rule_count()
    );
    println!(
        "note          no broker credential is read here: no route places an order, writes a \
         journal row or moves money"
    );
}

/// Answer every connection until the listener stops.
pub async fn serve_http(listener: TcpListener, compute: Arc<Compute>) -> Result<()> {
    axum::serve(listener, router(compute))
        .await
        .context("the compute listener stopped")
}

/// The compute routes, each with its handler, and over all of them the token gate, the
/// body cap, the request timeout and the promise that every refusal carries the
/// contract's body.
pub fn router(compute: Arc<Compute>) -> Router {
    Router::new()
        .route(HEALTH_PATH, get(health))
        .route("/compute/archives", get(archives))
        .route("/compute/ingest", post(ingest))
        .route("/compute/strategies", post(strategies))
        .route("/compute/sweep", post(sweep))
        .route("/compute/context", post(context))
        .route("/compute/scenarios", post(scenarios))
        .route("/compute/outlook", post(outlook))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .layer(middleware::from_fn(contract_errors))
        .layer(middleware::from_fn(time_limit))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&compute),
            require_token,
        ))
        .with_state(compute)
}

// ---------------------------------------------------------------------------
// What stands between a request and a route
// ---------------------------------------------------------------------------

/// Refuse every route but [`HEALTH_PATH`] without the token the operator's file holds.
async fn require_token(
    State(compute): State<Arc<Compute>>,
    request: Request,
    next: Next,
) -> HttpResponse {
    if authorized(&compute, request.method(), request.uri(), request.headers()) {
        return next.run(request).await;
    }
    unauthorized().into_response()
}

/// Whether this request may through: the health check answers without a token so a host
/// can see the server is up before it holds one, and everything else carries it.
fn authorized(compute: &Compute, method: &Method, uri: &Uri, headers: &HeaderMap) -> bool {
    let open = *method == Method::GET && uri.path() == HEALTH_PATH;
    open || compute.token().accepts(presented_token(headers))
}

/// Drop a request the server has not answered within [`REQUEST_TIMEOUT`], so one slow
/// rule cannot hold a connection open forever.
async fn time_limit(request: Request, next: Next) -> HttpResponse {
    match tokio::time::timeout(REQUEST_TIMEOUT, next.run(request)).await {
        Ok(answered) => answered,
        Err(_) => DeskError::new(
            408,
            "timeout",
            "the compute server gave up waiting for this request",
        )
        .into_response(),
    }
}

/// Every refusal the contract answers carries `{"error":{"code","message"}}`. The bodies
/// axum writes for its own rejections — a body over the cap, a path served by another
/// method — are not json and carry no message of this server's own, so one of the
/// contract's is put in their place here.
async fn contract_errors(request: Request, next: Next) -> HttpResponse {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let answered = next.run(request).await;
    let status = answered.status();
    if !(status.is_client_error() || status.is_server_error()) {
        return answered;
    }
    let (mut parts, body) = answered.into_parts();
    let bytes = to_bytes(body, MAX_REQUEST_BYTES).await.unwrap_or_default();
    let already_json = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"));
    if already_json && !bytes.is_empty() {
        return HttpResponse::from_parts(parts, Body::from(bytes));
    }
    let refusal = refusal(status, &method, &path);
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let body = serde_json::to_string(&refusal.value()).unwrap_or_else(|_| "{}".to_string());
    HttpResponse::from_parts(parts, Body::from(body))
}

/// The refusal a status axum chose is answered with. The code names the status, and a
/// body over the cap names the cap, because that is what the caller has to change.
fn refusal(status: StatusCode, method: &Method, path: &str) -> DeskError {
    let code = match status.as_u16() {
        400 => "bad_request",
        401 => "unauthorized",
        403 => "forbidden",
        404 => "not_found",
        405 => "method_not_allowed",
        408 => "timeout",
        413 => "payload_too_large",
        _ => "error",
    };
    let message = match status {
        StatusCode::PAYLOAD_TOO_LARGE => format!(
            "the compute server reads a body of at most {MAX_REQUEST_BYTES} bytes, and this one \
             was longer"
        ),
        StatusCode::NOT_FOUND => format!("no route: {method} {path}"),
        _ => format!("the compute server answered {status}"),
    };
    DeskError::new(status.as_u16(), code, message)
}

/// A path this server does not serve. The token is asked for here too, because the layer
/// that asks for it does not wrap this handler.
async fn not_found(
    State(compute): State<Arc<Compute>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
) -> HttpResponse {
    if !authorized(&compute, &method, &uri, &headers) {
        return unauthorized().into_response();
    }
    DeskError::not_found(format!("no route: {method} {}", uri.path())).into_response()
}

// ---------------------------------------------------------------------------
// The routes
// ---------------------------------------------------------------------------

/// That the server is up, what it can see and how many rules it holds.
async fn health(State(compute): State<Arc<Compute>>) -> Json<Value> {
    let paths = compute.paths().clone();
    let rule_count = compute.rule_count();
    let (available, symbols) = tokio::task::spawn_blocking(move || {
        let book = paths.mybook();
        let health = book.check_health();
        let symbols = if health.available {
            book.stored_symbols().map_or(0, |symbols| symbols.len())
        } else {
            0
        };
        (health.available, symbols)
    })
    .await
    .unwrap_or((false, 0));
    Json(json!({
        "ok": true,
        "role": "compute",
        "mybook_available": available,
        "symbols": symbols,
        "strategies": rule_count,
    }))
}

/// Every symbol the archive holds, how long its history is and what cadence it reads as.
async fn archives(State(compute): State<Arc<Compute>>) -> Result<Json<Value>, DeskError> {
    let permit = compute
        .permits()
        .acquire_owned()
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    let paths = compute.paths().clone();
    let rows = tokio::task::spawn_blocking(move || -> Result<Vec<Value>, DeskError> {
        let _permit = permit;
        let book = paths.mybook();
        let symbols = book
            .stored_symbols()
            .map_err(|error| DeskError::internal(format!("cannot list the archive: {error}")))?;
        let mut rows = Vec::with_capacity(symbols.len());
        for symbol in symbols {
            let bars = book.load_bars(&symbol).map_err(|error| {
                DeskError::internal(format!("cannot read bars for {symbol}: {error}"))
            })?;
            rows.push(json!({
                "symbol": symbol,
                "bars": bars.len(),
                "first_bar": bars.first().map(|bar| bar.timestamp.to_rfc3339_opts(SecondsFormat::Secs, true)),
                "last_bar": bars.last().map(|bar| bar.timestamp.to_rfc3339_opts(SecondsFormat::Secs, true)),
                "periods_per_year": (bars.len() >= 2).then(|| periods_per_year_of(&bars)),
            }));
        }
        Ok(rows)
    })
    .await
    .map_err(|error| DeskError::internal(format!("the archive worker stopped: {error}")))??;
    Ok(Json(json!({
        "archives": rows,
        "count": rows.len(),
    })))
}

/// Pull completed Bitvavo candles into the archive. The public endpoint needs no key, so
/// no credential is read on this path.
async fn ingest(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<Value>, DeskError> {
    let body = parse_json(&body)?;
    let market = market_of(&text(&body, "market")?)?;
    let interval = optional_text(&body, "interval")?
        .unwrap_or_else(|| DEFAULT_INTERVAL.to_string());
    if !CANDLE_INTERVALS.contains(&interval.as_str()) {
        return Err(DeskError::bad_request(format!(
            "'interval' must be one of {CANDLE_INTERVALS:?}, got `{interval}`"
        )));
    }
    let days = number(&body, "days", DEFAULT_INGEST_DAYS)?;
    if days > MAX_CANDLE_LIMIT {
        return Err(DeskError::bad_request(format!(
            "'days' must be between 1 and {MAX_CANDLE_LIMIT}, got {days}"
        )));
    }
    let symbol = match optional_text(&body, "symbol")? {
        Some(raw) => Some(valid_symbol(&compute.book(), &raw)?),
        None => None,
    };

    let run = commands::IngestBitvavoRun {
        market,
        symbol,
        interval,
        days,
        client: BitvavoClient::public(),
        paths: compute.paths().clone(),
        now: Utc::now(),
    };
    let rendered = commands::ingest_bitvavo(&run)
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    Ok(Json(rendered.value))
}

/// Run every rule the caller named — or every rule the registry holds — over one symbol's
/// archived bars.
async fn strategies(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<Value>, DeskError> {
    let body = parse_json(&body)?;
    let request = rule_request(&compute, &body)?;
    let permit = compute
        .permits()
        .acquire_owned()
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    Ok(Json(compute_blocking(request, permit).await?))
}

/// Run every rule over every symbol and every cost regime, and — when `oos_from` is
/// named — over the in-sample and out-of-sample halves of the window too, with a bounded
/// number of rule runs in flight at once.
async fn sweep(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<Value>, DeskError> {
    let body = parse_json(&body)?;
    let book = compute.book();
    let symbols = symbol_list(&body, &book)?;
    let regimes = regime_list(&body)?;
    let (from, to) = window(&body)?;
    let oos_from = day(&body, "oos_from")?;
    if let Some(oos_from) = oos_from {
        if let Some(from) = from {
            if oos_from <= from {
                return Err(DeskError::bad_request(format!(
                    "'oos_from' ({oos_from}) has to fall after 'from' ({from}) for the split to hold anything"
                )));
            }
        }
        if let Some(to) = to {
            if oos_from > to {
                return Err(DeskError::bad_request(format!(
                    "'oos_from' ({oos_from}) has to fall inside the window, which ends at 'to' ({to})"
                )));
            }
        }
    }
    let strategies = strategy_ids(&body, &Registry::builtin())?;

    let splits = match oos_from {
        None => vec![(SPLIT_FULL, None, None)],
        Some(oos_from) => {
            let is_end = oos_from.pred_opt().ok_or_else(|| {
                DeskError::bad_request(format!(
                    "'oos_from' ({oos_from}) has no preceding UTC day for an in-sample split"
                ))
            })?;
            vec![
                (SPLIT_FULL, None, None),
                (SPLIT_IN_SAMPLE, None, Some(is_end)),
                (SPLIT_OUT_OF_SAMPLE, Some(oos_from), None),
            ]
        }
    };

    // Process-wide semaphore + JoinSet: concurrency is bounded across every concurrent
    // request, and dropping JoinSet on timeout or an early error aborts every remaining
    // queued task immediately instead of leaking detached CPU work.
    let permits = compute.permits();
    let total = symbols.len() * regimes.len() * splits.len();
    let mut jobs: JoinSet<(usize, Result<Value, DeskError>)> = JoinSet::new();
    let mut index = 0usize;
    for symbol in &symbols {
        for regime in &regimes {
            for &(split, split_from, split_to) in &splits {
                let request = RuleRequest {
                    paths: compute.paths().clone(),
                    symbol: symbol.clone(),
                    from: split_from.or(from),
                    to: split_to.or(to),
                    strategies: strategies.clone(),
                    fee_bps: regime.fee_bps,
                    slippage_bps: regime.slippage_bps,
                };
                let permits = Arc::clone(&permits);
                let regime = regime.clone();
                let slot = index;
                index += 1;
                jobs.spawn(async move {
                    let permit = match permits.acquire_owned().await {
                        Ok(permit) => permit,
                        Err(error) => return (slot, Err(DeskError::internal(error.to_string()))),
                    };
                    let outcome = async move {
                        let mut value = compute_blocking(request, permit).await?;
                        value["split"] = json!(split);
                        value["regime"] = regime.value();
                        Ok(value)
                    }
                    .await;
                    (slot, outcome)
                });
            }
        }
    }

    // Reassembled in deterministic spawn order: symbol by symbol, regime by regime,
    // whole window before its halves.
    let mut slots: Vec<Option<Value>> = vec![None; total];
    while let Some(joined) = jobs.join_next().await {
        let (slot, outcome) = joined.map_err(|error| {
            DeskError::internal(format!("the sweep worker stopped: {error}"))
        })?;
        slots[slot] = Some(outcome?);
    }
    let results: Vec<Value> = slots.into_iter().flatten().collect();

    Ok(Json(json!({
        "symbols": symbols,
        "regimes": regimes.iter().map(Regime::value).collect::<Vec<Value>>(),
        "from": from.map(|day| day.to_string()),
        "to": to.map(|day| day.to_string()),
        "oos_from": oos_from.map(|day| day.to_string()),
        "strategies": strategies,
        "results": results,
    })))
}

// ---------------------------------------------------------------------------
// The routes that read the outside world
// ---------------------------------------------------------------------------

/// The live external context for one market: Bitvavo's fees and book, the fear and greed
/// index, perp funding and the wire, read in parallel and composed into one record.
///
/// Nothing here is a prediction, and no quiet feed is a refusal: a source that does not
/// answer degrades into its record and lowers `confidence`. Only a market the venue cannot
/// quote is refused, and it is refused before a single request goes out.
async fn context(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<ExternalContext>, DeskError> {
    let body = parse_json(&body)?;
    let market = market_of(&text(&body, "market")?)?;
    let _permit = compute
        .context_permits()
        .acquire_owned()
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    let read = compute
        .signals()
        .fetch_context(&market)
        .await
        .map_err(DeskError::bad_request)?;
    Ok(Json(read))
}

/// A forward scenario fan over one symbol's archived bars, and the Thompson-sampled sleeve
/// that reads the same rules against the same costs.
///
/// Both are drawn from one seed, so an operator can name a seed and replay the whole answer.
async fn scenarios(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<ScenariosAnswer>, DeskError> {
    let body = parse_json(&body)?;
    let request = scenario_request(&compute, &body)?;
    let symbol = request.symbol.clone();
    let permit = compute
        .permits()
        .acquire_owned()
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    let (report, ensemble) = scenarios_blocking(request, permit).await?;
    Ok(Json(ScenariosAnswer {
        symbol,
        scenarios: report,
        ensemble,
    }))
}

/// The whole reading in one call: the live outside world, the fees that reading implies, a
/// forward fan drawn in the regime the outside world recommends, and a verdict that says
/// plainly what answered, what a round trip costs and what the paths did.
async fn outlook(
    State(compute): State<Arc<Compute>>,
    body: Bytes,
) -> Result<Json<OutlookAnswer>, DeskError> {
    let body = parse_json(&body)?;
    let market = market_of(&text(&body, "market")?)?;
    let mode = execution_mode(&body)?;
    let book = compute.book();
    let market_key = market.replace('-', "");
    let symbol = match optional_text(&body, "symbol")? {
        Some(asked) => {
            let valid = valid_symbol(&book, &asked)?;
            let upper = valid.to_ascii_uppercase();
            let prefix = format!("{market_key}_");
            if upper != market_key && !upper.starts_with(&prefix) {
                return Err(DeskError::bad_request(format!(
                    "'symbol' ({valid}) does not belong to market {market} (expected {market_key} or {market_key}_<INTERVAL>)"
                )));
            }
            valid
        }
        // A market named without a symbol reads the archive key it becomes, because the
        // caller should not have to know that BTC-EUR is stored as BTCEUR_1D.
        None => valid_symbol(&book, &market_key)?,
    };
    let strategies = strategy_ids(&body, &Registry::builtin())?;
    let horizon_bars = bounded_count(
        &body,
        "horizon_bars",
        DEFAULT_HORIZON_BARS,
        MIN_HORIZON_BARS,
        MAX_HORIZON_BARS,
    )?;
    let paths = bounded_count(&body, "paths", DEFAULT_OUTLOOK_PATHS, MIN_PATHS, MAX_PATHS)?;
    let exploration_temp = bounded_fraction(
        &body,
        "exploration_temp",
        DEFAULT_EXPLORATION_TEMP,
        0.0,
        1.0,
    )?;
    let seed = seed_of(&body, &compute)?;

    let read = {
        let _ctx_permit = compute
            .context_permits()
            .acquire_owned()
            .await
            .map_err(|error| DeskError::internal(error.to_string()))?;
        compute
            .signals()
            .fetch_context(&market)
            .await
            .map_err(DeskError::bad_request)?
    };
    let costs = live_costs(read.venue.spread_bps, mode == "maker");
    let request = ScenarioRequest {
        archive: compute.paths().clone(),
        symbol,
        strategies,
        exploration_temp,
        live_round_trip_bps: all_in_bps(&costs),
        config: ScenarioConfig {
            horizon_bars,
            paths,
            block_len: DEFAULT_BLOCK_LEN,
            seed,
            // The regime the wire, the crowd and the tape point at. An unreadable name
            // falls back to the archive's own volatility rather than to a guess.
            regime: ScenarioRegime::from_str(read.recommended_regime)
                .unwrap_or(ScenarioRegime::Neutral),
            news_bias: read.news.news_score.clamp(-1.0, 1.0),
            costs,
            capital: BACKTEST_CAPITAL,
        },
    };
    let asked_symbol = request.symbol.clone();
    let permit = compute
        .permits()
        .acquire_owned()
        .await
        .map_err(|error| DeskError::internal(error.to_string()))?;
    let (report, ensemble) = scenarios_blocking(request, permit).await?;
    let verdict = outlook_verdict(&read, &ensemble, &report, mode);
    Ok(Json(OutlookAnswer {
        market,
        symbol: asked_symbol,
        live_price: read.venue.mid,
        execution_mode: mode,
        all_in_round_trip_bps: all_in_bps(&costs),
        external_context: read,
        ensemble,
        scenarios: report,
        verdict,
    }))
}

/// What `POST /compute/scenarios` answers.
#[derive(Serialize)]
struct ScenariosAnswer {
    symbol: String,
    scenarios: ScenarioReport,
    ensemble: StochasticEnsemble,
}

/// What `POST /compute/outlook` answers.
#[derive(Serialize)]
struct OutlookAnswer {
    market: String,
    symbol: String,
    /// The venue's mid, and nothing at all when its book did not answer.
    live_price: Option<f64>,
    execution_mode: &'static str,
    all_in_round_trip_bps: f64,
    external_context: ExternalContext,
    ensemble: StochasticEnsemble,
    scenarios: ScenarioReport,
    verdict: OutlookVerdict,
}

/// The combined reading: a stance, how much of the world answered, what the fee gate says,
/// and the lines that explain each of them.
#[derive(Serialize)]
struct OutlookVerdict {
    stance: &'static str,
    confidence: f64,
    fee_gate: &'static str,
    summary: Vec<String>,
}

/// The honest combined reading. Every line names what it was drawn from, and the last one
/// says what a bootstrap is not.
fn outlook_verdict(
    read: &ExternalContext,
    ensemble: &StochasticEnsemble,
    report: &ScenarioReport,
    mode: &str,
) -> OutlookVerdict {
    let mut summary = Vec::with_capacity(9);
    let traded = ensemble
        .members
        .iter()
        .filter(|member| member.avg_edge_rt_bps.is_some())
        .count();
    summary.push(format!(
        "{} rules read on {} bars, and {traded} of them traded often enough to have a \
         round trip worth comparing against a live one",
        ensemble.members.len(),
        report.bars_used
    ));
    match read.news.status {
        FeedStatus::Ok => summary.push(format!(
            "the wire scored {:+.2} over {} kept of {} headlines, with event risk {} on {} \
             high-impact terms",
            read.news.news_score,
            read.news.items_kept,
            read.news.items_seen,
            read.news.event_risk,
            read.news.event_risk_hits
        )),
        FeedStatus::Unavailable => summary.push(gap("the wire", read.news.detail.as_deref())),
    }
    match read.sentiment.status {
        FeedStatus::Ok => {
            let value = match read.sentiment.value {
                Some(value) => format!("{value:.0}"),
                None => "no reading".to_string(),
            };
            let label = read
                .sentiment
                .classification
                .as_deref()
                .unwrap_or("unclassified");
            summary.push(format!(
                "fear & greed reads {value} ({label}), which is contrarian {:+.2}",
                read.sentiment.contrarian_score
            ));
        }
        FeedStatus::Unavailable => {
            summary.push(gap("fear & greed", read.sentiment.detail.as_deref()))
        }
    }
    match read.funding.status {
        FeedStatus::Ok => {
            let basis = match read.funding.basis_bps {
                Some(basis) => format!("{basis:.1} bps"),
                None => "no index to read".to_string(),
            };
            summary.push(format!(
                "funding on {} is {:.1} bps against {}, putting positioning at {:+.2}",
                read.funding.symbol,
                read.funding.funding_rate_bps,
                basis,
                read.funding.positioning_score
            ));
        }
        FeedStatus::Unavailable => {
            summary.push(gap("perp funding", read.funding.detail.as_deref()))
        }
    }
    match read.venue.status {
        FeedStatus::Ok => {
            let spread = read
                .venue
                .spread_bps
                .map_or_else(|| "unquoted".to_string(), |spread| format!("{spread:.1} bps"));
            let moved = match read.venue.change_24h_pct {
                Some(change) => format!("{change:+.2}%"),
                None => "nothing readable".to_string(),
            };
            summary.push(format!(
                "the book on {} shows a {spread} and a day that moved {moved}",
                read.venue.market
            ));
        }
        FeedStatus::Unavailable => {
            summary.push(gap("the Bitvavo book", read.venue.detail.as_deref()))
        }
    }
    summary.push(format!(
        "a {mode} round trip on {} costs {:.1} bps against a weighted historical edge of \
         {:+.1} bps, so the fee gate reads {}",
        read.market,
        ensemble.live_round_trip_cost_bps,
        ensemble.expected_edge_rt_bps,
        ensemble.fee_hurdle
    ));
    let fan = &report.price_fan;
    summary.push(format!(
        "{} paths of {} bars drawn in the {} regime from a last close of {:.2} end at a \
         median of {:.2} with a 5th percentile of {:.2}; {:.0}% finish above where they \
         started and the worst 5% average {:+.2}%",
        report.paths,
        report.horizon_bars,
        report.regime,
        report.last_close,
        fan.p50,
        fan.p5,
        fan.prob_up * 100.0,
        fan.cvar_95_return * 100.0
    ));
    let viable = report.strategies.iter().filter(|row| row.fee_viable).count();
    summary.push(format!(
        "{viable} of {} rules are fee-viable over the horizon; a rule that entered and left \
         at random medians {:+.2}% over the same paths while paying {:.1} bps of fee drag",
        report.strategies.len(),
        report.random_baseline.p50_return * 100.0,
        report.random_baseline.avg_fee_drag_bps
    ));
    summary.push(format!(
        "these paths resample this archive's own volatility, so they describe a \
         distribution of the past and not a promise; confidence is {:.2} because not every \
         feed answered",
        read.confidence
    ));

    OutlookVerdict {
        stance: ensemble.stance.as_str(),
        confidence: read.confidence,
        fee_gate: ensemble.fee_hurdle.as_str(),
        summary,
    }
}

/// The line a feed that did not answer leaves behind. A missing feed is a fact about the
/// reading, so it is named with the reason it gave rather than left blank.
fn gap(feed: &str, detail: Option<&str>) -> String {
    match detail {
        Some(detail) => format!("{feed} did not answer: {detail}"),
        None => format!("{feed} did not answer and gave no reason"),
    }
}

// ---------------------------------------------------------------------------
// The scenario fan, and the request that describes it
// ---------------------------------------------------------------------------

/// One unit of heavy work: read a symbol's bars, draw the fan and the sleeve over them.
///
/// Owned end to end, because it crosses into a blocking thread: no registry, no borrow of
/// the server, nothing that cannot be moved.
struct ScenarioRequest {
    archive: Paths,
    symbol: String,
    strategies: Vec<String>,
    exploration_temp: f64,
    /// What one live round trip costs, the number the sleeve's edge is judged against.
    live_round_trip_bps: f64,
    config: ScenarioConfig,
}

/// Validate a scenario body and turn it into the work to hand to a blocking thread. Every
/// bound is checked here, before a permit is taken or a thread is spawned.
fn scenario_request(compute: &Compute, body: &Value) -> Result<ScenarioRequest, DeskError> {
    let book = compute.book();
    let symbol = valid_symbol(&book, &text(body, "symbol")?)?;
    let strategies = strategy_ids(body, &Registry::builtin())?;
    let horizon_bars = bounded_count(
        body,
        "horizon_bars",
        DEFAULT_HORIZON_BARS,
        MIN_HORIZON_BARS,
        MAX_HORIZON_BARS,
    )?;
    let paths = bounded_count(body, "paths", DEFAULT_PATHS, MIN_PATHS, MAX_PATHS)?;
    let block_len = bounded_count(
        body,
        "block_len",
        DEFAULT_BLOCK_LEN,
        MIN_BLOCK_LEN,
        MAX_BLOCK_LEN,
    )?;
    let config = ScenarioConfig {
        horizon_bars,
        paths,
        block_len,
        seed: seed_of(body, compute)?,
        regime: regime_of(body)?,
        news_bias: bounded_fraction(body, "news_bias", 0.0, -1.0, 1.0)?,
        costs: RuleCosts {
            fee_bps: bps(body, "fee_bps", SCENARIO_FEE_BPS)?,
            slippage_bps: bps(body, "slippage_bps", SCENARIO_SLIPPAGE_BPS)?,
        },
        capital: BACKTEST_CAPITAL,
    };
    Ok(ScenarioRequest {
        archive: compute.paths().clone(),
        symbol,
        strategies,
        exploration_temp: bounded_fraction(
            body,
            "exploration_temp",
            DEFAULT_EXPLORATION_TEMP,
            0.0,
            1.0,
        )?,
        live_round_trip_bps: all_in_bps(&config.costs),
        config,
    })
}

/// Hand the fan and the sleeve to a blocking thread. Paths over paths of bars is CPU, and
/// the runtime that answers the other requests must not be the one doing it.
async fn scenarios_blocking(
    request: ScenarioRequest,
    permit: OwnedSemaphorePermit,
) -> Result<(ScenarioReport, StochasticEnsemble), DeskError> {
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        run_scenarios(&request)
    })
    .await
    .map_err(|error| DeskError::internal(format!("the compute worker stopped: {error}")))?
}

/// Draw the fan and sample the sleeve. Pure CPU and disk: no await, no network, nothing
/// held across a yield.
fn run_scenarios(
    request: &ScenarioRequest,
) -> Result<(ScenarioReport, StochasticEnsemble), DeskError> {
    let bars = request
        .archive
        .mybook()
        .load_bars(&request.symbol)
        .map_err(|error| {
            DeskError::internal(format!("cannot read bars for {}: {error}", request.symbol))
        })?;
    if bars.len() < MIN_HISTORY_BARS {
        return Err(DeskError::not_found(format!(
            "{} holds {} bars, and a scenario bootstraps from at least {MIN_HISTORY_BARS}",
            request.symbol,
            bars.len()
        )));
    }
    let report = simulate_scenarios(&bars, &request.strategies, &request.config)
        .map_err(DeskError::bad_request)?;
    let ensemble = stochastic_ensemble(
        &bars,
        &request.strategies,
        &request.config.costs,
        request.exploration_temp,
        request.config.seed,
        request.live_round_trip_bps,
    )
    .map_err(DeskError::bad_request)?;
    Ok((report, ensemble))
}

/// What one round trip costs at these friction levels: both sides pay the fee and the slip.
fn all_in_bps(costs: &RuleCosts) -> f64 {
    2.0 * (costs.fee_bps + costs.slippage_bps)
}

/// The friction a live round trip really carries, read off the venue's own book.
///
/// A maker rests an order and pays the published maker fee plus half the spread; a taker
/// crosses and pays the taker fee plus half the spread plus the slip a crossing costs. When
/// the book did not answer there is no spread to read, and the schedule is all that is
/// known — which is why the answer says so rather than quoting a price nobody saw.
fn live_costs(spread_bps: Option<f64>, maker: bool) -> RuleCosts {
    let spread = spread_bps.unwrap_or(0.0);
    if maker {
        return RuleCosts {
            fee_bps: BITVAVO_MAKER_FEE_BPS,
            slippage_bps: spread / 2.0,
        };
    }
    RuleCosts {
        fee_bps: BITVAVO_TAKER_FEE_BPS,
        slippage_bps: spread / 2.0 + TAKER_SLIPPAGE_BPS_PER_SIDE,
    }
}

// ---------------------------------------------------------------------------
// The CPU work, and the request that describes it
// ---------------------------------------------------------------------------

/// One unit of heavy work: read a symbol's bars, window them, and run every rule named.
///
/// Owned end to end, because it crosses into a blocking thread: no registry, no borrow of
/// the server, nothing that cannot be moved.
#[derive(Debug, Clone)]
struct RuleRequest {
    paths: Paths,
    symbol: String,
    from: Option<NaiveDate>,
    to: Option<NaiveDate>,
    strategies: Vec<String>,
    fee_bps: f64,
    slippage_bps: f64,
}

/// Validate a request body and turn it into the work to hand to a blocking thread.
fn rule_request(compute: &Compute, body: &Value) -> Result<RuleRequest, DeskError> {
    let book = compute.book();
    let symbol = valid_symbol(&book, &text(body, "symbol")?)?;
    let (from, to) = window(body)?;
    let strategies = strategy_ids(body, &Registry::builtin())?;
    Ok(RuleRequest {
        paths: compute.paths().clone(),
        symbol,
        from,
        to,
        strategies,
        fee_bps: bps(body, "fee_bps", DEFAULT_FEE_BPS)?,
        slippage_bps: bps(body, "slippage_bps", DEFAULT_SLIPPAGE_BPS)?,
    })
}

/// Hand the work to a blocking thread. A rule over a thousand bars is CPU, and the
/// runtime that answers the other requests must not be the one doing it.
async fn compute_blocking(
    request: RuleRequest,
    permit: OwnedSemaphorePermit,
) -> Result<Value, DeskError> {
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        run_rules(&request)
    })
    .await
    .map_err(|error| DeskError::internal(format!("the compute worker stopped: {error}")))?
}

/// Read the bars, window them and run every rule. Pure CPU and disk: no await, no
/// network, nothing held across a yield.
fn run_rules(request: &RuleRequest) -> Result<Value, DeskError> {
    let bars = windowed_bars(&request.paths.mybook(), &request.symbol, request.from, request.to)?;
    let registry = Registry::builtin();
    let picked = registry
        .select(&request.strategies)
        .map_err(DeskError::bad_request)?;
    let costs = RuleCosts {
        fee_bps: request.fee_bps,
        slippage_bps: request.slippage_bps,
    };
    let rules = picked
        .into_iter()
        .map(|strategy| rule_json(&registry_backtest(strategy, &bars, BACKTEST_CAPITAL, &costs)))
        .collect::<Vec<Value>>();
    Ok(json!({
        "symbol": request.symbol,
        "bars_available": bars.len(),
        "periods_per_year": periods_per_year_of(&bars),
        "from": request.from.map(|day| day.to_string()),
        "to": request.to.map(|day| day.to_string()),
        "benchmark_return": buy_and_hold(&bars),
        "costs": { "fee_bps": request.fee_bps, "slippage_bps": request.slippage_bps },
        "rules": rules,
    }))
}

/// One rule's answer, plus what one round trip of it is worth in basis points.
fn rule_json(result: &RuleBacktest) -> Value {
    let edge = average_edge_bps(result.trades, result.total_return);
    json!({
        "id": result.strategy,
        "name": result.name,
        "trades": result.trades,
        "total_return": result.total_return,
        "sharpe": result.sharpe,
        "max_drawdown": result.max_drawdown,
        "last_signal": result.last_signal.to_string(),
        "edge": result.edge.as_ref().map(|edge| edge.verdict),
        "edge_unavailable": result.edge_unavailable.clone(),
        "avg_edge_rt_bps": edge,
        "breakeven_side_bps": edge.map(|bps| bps / 2.0),
    })
}

/// The geometric mean return of one round trip, in basis points.
///
/// Compounding the window's whole return across its trades answers "what does one round
/// trip of this rule earn on average", which is the number a cost has to be compared
/// against. A rule that never traded, or that lost everything it deployed, has no round
/// trip to average and gets `None` rather than a number that reads as an edge.
fn average_edge_bps(trades: usize, total_return: f64) -> Option<f64> {
    if trades == 0 || !total_return.is_finite() || total_return <= -1.0 {
        return None;
    }
    let per_trade = (1.0 + total_return).powf(1.0 / trades as f64) - 1.0;
    per_trade.is_finite().then_some(per_trade * BPS)
}

/// The archived bars that fall inside the inclusive UTC day window, read the way the
/// CLI's `strategies --from/--to` reads them.
fn windowed_bars(
    book: &MyBook,
    symbol: &str,
    from: Option<NaiveDate>,
    to: Option<NaiveDate>,
) -> Result<Vec<Bar>, DeskError> {
    let bars = book
        .load_bars(symbol)
        .map_err(|error| {
            DeskError::internal(format!("cannot read bars for {symbol}: {error}"))
        })?;
    let bars: Vec<Bar> = bars
        .into_iter()
        .filter(|bar| {
            let day = bar.timestamp.date_naive();
            from.is_none_or(|start| day >= start) && to.is_none_or(|end| day <= end)
        })
        .collect();
    if bars.is_empty() {
        let start = from.map_or_else(|| "the archive's start".to_string(), |day| day.to_string());
        let end = to.map_or_else(|| "the archive's end".to_string(), |day| day.to_string());
        return Err(DeskError::not_found(format!(
            "no archived bars for {symbol} between {start} and {end}"
        )));
    }
    Ok(bars)
}

// ---------------------------------------------------------------------------
// Reading a request body
// ---------------------------------------------------------------------------

/// The body as JSON. An absent body is `null`, which the routes read as "nothing asked
/// for" and then refuse on the fields they need.
fn parse_json(body: &[u8]) -> Result<Value, DeskError> {
    if body.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(body)
        .map_err(|error| DeskError::bad_request(format!("the body is not JSON: {error}")))
}

/// One named text field, trimmed and not empty.
fn text(body: &Value, name: &str) -> Result<String, DeskError> {
    body.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| DeskError::bad_request(format!("the body names no '{name}'")))
}

/// One optional text field: absent or null reads as nothing asked for.
fn optional_text(body: &Value, name: &str) -> Result<Option<String>, DeskError> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => Ok(Some(text(body, name)?)),
    }
}

/// One whole number, with the default the route answers with when none was named.
fn number(body: &Value, name: &str, default: usize) -> Result<usize, DeskError> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(value)) => value
            .as_u64()
            .map(|value| value as usize)
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                DeskError::bad_request(format!("'{name}' must be a positive whole number"))
            }),
        Some(_) => {
            Err(DeskError::bad_request(format!("'{name}' must be a whole number")))
        }
    }
}

/// One cost in basis points: finite and non-negative, since a negative fee is a subsidy
/// nobody negotiated.
fn bps(body: &Value, name: &str, default: f64) -> Result<f64, DeskError> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| DeskError::bad_request(format!("'{name}' must be a number")))?;
            if !number.is_finite() || number < 0.0 {
                return Err(DeskError::bad_request(
                    format!("'{name}' must be a finite non-negative number of basis points"),
                ));
            }
            Ok(number)
        }
    }
}

/// One required cost in basis points: custom regimes must state both fee and slippage
/// explicitly so a partial regime never silently runs cost-free.
fn required_bps(body: &Value, name: &str) -> Result<f64, DeskError> {
    match body.get(name) {
        None | Some(Value::Null) => Err(DeskError::bad_request(format!(
            "each custom regime must specify '{name}'"
        ))),
        Some(_) => bps(body, name, 0.0),
    }
}

/// One end of the window. A silent misreading of a date would quietly backtest the wrong
/// history, so anything that is not `YYYY-MM-DD` is refused.
fn day(body: &Value, name: &str) -> Result<Option<NaiveDate>, DeskError> {
    match optional_text(body, name)? {
        None => Ok(None),
        Some(value) => NaiveDate::parse_from_str(&value, "%Y-%m-%d")
            .map(Some)
            .map_err(|_| {
                DeskError::bad_request(format!("'{name}' wants a day as YYYY-MM-DD, got `{value}`"))
            }),
    }
}

/// The inclusive window, refused when its ends are the wrong way round.
fn window(body: &Value) -> Result<(Option<NaiveDate>, Option<NaiveDate>), DeskError> {
    let from = day(body, "from")?;
    let to = day(body, "to")?;
    if let (Some(from), Some(to)) = (from, to) {
        if from > to {
            return Err(DeskError::bad_request(format!(
                "'from' ({from}) falls after 'to' ({to})"
            )));
        }
    }
    Ok((from, to))
}

/// The rule ids the caller named, checked against the registry before any work starts. An
/// empty list means every rule the registry holds, which is what the CLI does too.
fn strategy_ids(body: &Value, registry: &Registry) -> Result<Vec<String>, DeskError> {
    let max_rules = registry.len();
    let ids: Vec<String> = match body.get("strategies") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(rows)) => {
            if rows.len() > max_rules {
                return Err(DeskError::bad_request(format!(
                    "'strategies' may name at most {max_rules} rules, got {}",
                    rows.len()
                )));
            }
            let mut seen = std::collections::BTreeSet::new();
            let mut deduped = Vec::with_capacity(rows.len());
            for row in rows {
                let id = row
                    .as_str()
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| {
                        DeskError::bad_request("every 'strategies' entry must be a rule id")
                    })?;
                if seen.insert(id.to_string()) {
                    deduped.push(id.to_string());
                }
            }
            deduped
        }
        Some(_) => {
            return Err(DeskError::bad_request(
                "'strategies' must be a list of rule ids",
            ))
        }
    };
    // Validated here and again inside the worker: an unknown id has to be refused before a
    // blocking thread is spawned for it, not after.
    registry.select(&ids).map_err(DeskError::bad_request)?;
    Ok(ids)
}

/// One symbol the archive can hold, checked with the rule MyBook applies to the file name
/// it becomes.
fn valid_symbol(book: &MyBook, symbol: &str) -> Result<String, DeskError> {
    let trimmed = symbol.trim();
    book.bar_file(trimmed).map_err(|error| {
        DeskError::bad_request(format!("'{symbol}' is not an instrument key: {error}"))
    })?;
    Ok(trimmed.to_string())
}

/// The symbols a sweep reads, within its limits.
fn symbol_list(body: &Value, book: &MyBook) -> Result<Vec<String>, DeskError> {
    let rows = body
        .get("symbols")
        .and_then(Value::as_array)
        .ok_or_else(|| DeskError::bad_request("the body names no 'symbols' list"))?;
    if rows.is_empty() {
        return Err(DeskError::bad_request(
            "'symbols' has to name at least one instrument",
        ));
    }
    if rows.len() > MAX_SYMBOLS {
        return Err(DeskError::bad_request(format!(
            "a sweep reads at most {MAX_SYMBOLS} symbols, this one names {}",
            rows.len()
        )));
    }
    rows.iter()
        .map(|row| {
            let symbol = row
                .as_str()
                .ok_or_else(|| DeskError::bad_request("every 'symbols' entry must be a string"))?;
            valid_symbol(book, symbol)
        })
        .collect()
}

/// The cost regimes a sweep runs, or the defaults when none were named.
fn regime_list(body: &Value) -> Result<Vec<Regime>, DeskError> {
    let rows = match body.get("regimes") {
        None | Some(Value::Null) => return Ok(default_regimes()),
        Some(Value::Array(rows)) if rows.is_empty() => return Ok(default_regimes()),
        Some(Value::Array(rows)) => rows,
        Some(_) => return Err(DeskError::bad_request("'regimes' must be a list")),
    };
    if rows.len() > MAX_REGIMES {
        return Err(DeskError::bad_request(format!(
            "a sweep runs at most {MAX_REGIMES} regimes, this one names {}",
            rows.len()
        )));
    }
    rows.iter()
        .map(|row| {
            let label = text(row, "label")?;
            if label.chars().count() > MAX_REGIME_LABEL_LEN {
                return Err(DeskError::bad_request(format!(
                    "regime 'label' must be at most {MAX_REGIME_LABEL_LEN} characters"
                )));
            }
            Ok(Regime {
                label,
                fee_bps: required_bps(row, "fee_bps")?,
                slippage_bps: required_bps(row, "slippage_bps")?,
            })
        })
        .collect()
}

/// One Bitvavo EUR market, refused before a single request goes out.
fn market_of(asked: &str) -> Result<String, DeskError> {
    crate::desk::proposals::bitvavo_market(asked).ok_or_else(|| {
        DeskError::bad_request(format!("'{asked}' is not a Bitvavo EUR market such as BTC-EUR"))
    })
}

/// The execution mode a round trip is priced under, and the only two the venue publishes.
fn execution_mode(body: &Value) -> Result<&'static str, DeskError> {
    let asked = optional_text(body, "execution_mode")?.unwrap_or_else(|| "maker".to_string());
    match asked.to_ascii_lowercase().as_str() {
        "maker" => Ok("maker"),
        "taker" => Ok("taker"),
        other => Err(DeskError::bad_request(format!(
            "'execution_mode' must be one of {EXECUTION_MODES:?}, got `{other}`"
        ))),
    }
}

/// One whole number inside an inclusive range, refused with the bound it broke: a path
/// count of a million is a denial of service against the caller's own machine.
fn bounded_count(
    body: &Value,
    name: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, DeskError> {
    let value = number(body, name, default)?;
    if !(min..=max).contains(&value) {
        return Err(DeskError::bad_request(format!(
            "'{name}' must be between {min} and {max}, got {value}"
        )));
    }
    Ok(value)
}

/// One bounded fraction: a direction or a temperature rather than a cost, so a negative is
/// meaningful and has to be asked for inside its own range.
fn bounded_fraction(
    body: &Value,
    name: &str,
    default: f64,
    min: f64,
    max: f64,
) -> Result<f64, DeskError> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let asked = value
                .as_f64()
                .ok_or_else(|| DeskError::bad_request(format!("'{name}' must be a number")))?;
            if !asked.is_finite() || !(min..=max).contains(&asked) {
                return Err(DeskError::bad_request(format!(
                    "'{name}' must be a finite number between {min} and {max}, got {asked}"
                )));
            }
            Ok(asked)
        }
    }
}

/// The regime a scenario is drawn in: named by the caller, or left at the archive's own.
fn regime_of(body: &Value) -> Result<ScenarioRegime, DeskError> {
    let asked = optional_text(body, "regime")?.unwrap_or_else(|| "neutral".to_string());
    ScenarioRegime::from_str(&asked).map_err(DeskError::bad_request)
}

/// The seed: the caller's when one was named, the machine's own entropy when none was. A
/// negative or fractional seed is refused rather than quietly read as zero.
fn seed_of(body: &Value, compute: &Compute) -> Result<u64, DeskError> {
    Ok(parse_seed(body)?.unwrap_or_else(|| compute.next_seed()))
}

fn parse_seed(body: &Value) -> Result<Option<u64>, DeskError> {
    match body.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => match value.as_u64() {
            Some(seed) => Ok(Some(seed)),
            None => Err(DeskError::bad_request("'seed' must be a whole number")),
        },
        Some(_) => Err(DeskError::bad_request("'seed' must be a whole number")),
    }
}

/// A seed from the clock and the system's own entropy, so an operator who names none gets a
/// different fan every run — and the seed that came back is written in the answer, so that
/// run can still be replayed exactly.
fn startup_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let mut entropy = [0u8; 8];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        let _ = file.read_exact(&mut entropy);
    }
    (nanos ^ u64::from_le_bytes(entropy)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use std::collections::BTreeSet;
    use std::path::Path;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use crate::desk::TOKEN_HEADER;

    /// The token a test server's file holds.
    const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef";
    /// How many bars each fixture symbol holds.
    const FIXTURE_BARS: usize = 1200;

    #[test]
    fn a_round_trip_is_the_window_s_compounded_over_its_trades() {
        // Two trades compounding to +21%: 1.21 square rooted is 1.1, so 10% each way.
        let edge = average_edge_bps(2, 0.21).expect("two trades name a round trip");
        assert!((edge - 1_000.0).abs() < 1e-6, "{edge}");
        assert!((edge / 2.0 - 500.0).abs() < 1e-6, "the breakeven side");

        assert_eq!(average_edge_bps(0, 0.5), None, "no trades, no round trip");
        assert_eq!(average_edge_bps(3, -1.0), None, "everything lost");
        assert_eq!(average_edge_bps(3, f64::NAN), None);
        // A losing rule still has a round trip, and it is a negative number.
        assert!(average_edge_bps(4, -0.3).is_some_and(|bps| bps < 0.0));
    }

    #[test]
    fn a_sweep_runs_the_three_default_regimes_when_none_is_named() {
        let regimes = default_regimes();
        assert_eq!(
            regimes
                .iter()
                .map(|regime| regime.label.as_str())
                .collect::<Vec<_>>(),
            vec!["taker", "maker", "gross"]
        );
        assert_eq!((regimes[0].fee_bps, regimes[0].slippage_bps), (25.0, 5.0));
        assert_eq!((regimes[2].fee_bps, regimes[2].slippage_bps), (0.0, 0.0));
    }

    #[test]
    fn a_cost_has_to_be_a_finite_non_negative_number() {
        assert_eq!(bps(&json!({ "fee_bps": 25.0 }), "fee_bps", 0.0).unwrap(), 25.0);
        assert_eq!(bps(&json!({}), "fee_bps", 25.0).unwrap(), 25.0);
        assert_eq!(
            bps(&json!({ "fee_bps": null }), "fee_bps", 25.0).unwrap(),
            25.0
        );
        for bad in [json!({ "fee_bps": -1.0 }), json!({ "fee_bps": "25" })] {
            assert_eq!(
                bps(&bad, "fee_bps", 0.0).expect_err("a cost is refused").status,
                400
            );
        }
    }

    #[test]
    fn a_window_ends_in_the_right_order_or_not_at_all() {
        let (from, to) = window(&json!({ "from": "2025-01-01", "to": "2025-12-31" })).unwrap();
        assert!(from.is_some() && to.is_some());

        let backwards = json!({ "from": "2025-12-31", "to": "2025-01-01" });
        assert_eq!(window(&backwards).expect_err("ends the wrong way round").status, 400);

        let nonsense = json!({ "from": "01-01-2025" });
        assert_eq!(day(&nonsense, "from").expect_err("a date is refused").status, 400);
    }

    #[test]
    fn a_live_round_trip_is_the_fee_and_the_slip_on_both_sides() {
        // A maker rests an order: the published maker fee and half the spread.
        let maker = live_costs(Some(4.0), true);
        assert_eq!(all_in_bps(&maker), 2.0 * (BITVAVO_MAKER_FEE_BPS + 2.0));
        // A taker crosses: the taker fee, half the spread, and the slip a crossing costs.
        let taker = live_costs(Some(4.0), false);
        assert_eq!(
            all_in_bps(&taker),
            2.0 * (BITVAVO_TAKER_FEE_BPS + 2.0 + TAKER_SLIPPAGE_BPS_PER_SIDE)
        );
        // A book that did not answer leaves the schedule to speak for itself, and says so.
        let unknown = live_costs(None, false);
        assert_eq!(
            all_in_bps(&unknown),
            2.0 * (BITVAVO_TAKER_FEE_BPS + TAKER_SLIPPAGE_BPS_PER_SIDE)
        );
    }

    #[test]
    fn the_market_is_the_venues_or_the_request_is_refused() {
        let market = market_of("btc-eur");
        assert_eq!(market.expect("a Bitvavo EUR market"), "BTC-EUR");
        let refused = market_of("VWCEd_EQ");
        assert_eq!(refused.expect_err("not a venue market").status, 400);
    }

    #[test]
    fn the_scenario_knobs_are_read_within_their_bounds_or_not_at_all() {
        let named = json!({ "paths": 20, "horizon_bars": 10 });
        let paths = bounded_count(&named, "paths", DEFAULT_PATHS, MIN_PATHS, MAX_PATHS);
        assert_eq!(paths.expect("in range"), 20);
        let horizon = bounded_count(
            &named,
            "horizon_bars",
            DEFAULT_HORIZON_BARS,
            MIN_HORIZON_BARS,
            MAX_HORIZON_BARS,
        );
        assert_eq!(horizon.expect("in range"), 10);

        let defaulted = bounded_count(&json!({}), "paths", DEFAULT_PATHS, MIN_PATHS, MAX_PATHS);
        assert_eq!(defaulted.expect("the default"), DEFAULT_PATHS);

        let too_many = json!({ "paths": MAX_PATHS + 1 });
        let over = bounded_count(&too_many, "paths", DEFAULT_PATHS, MIN_PATHS, MAX_PATHS);
        assert_eq!(over.expect_err("over the cap").status, 400);

        let too_short = json!({ "horizon_bars": MIN_HORIZON_BARS - 1 });
        let under = bounded_count(
            &too_short,
            "horizon_bars",
            DEFAULT_HORIZON_BARS,
            MIN_HORIZON_BARS,
            MAX_HORIZON_BARS,
        );
        assert_eq!(under.expect_err("under the floor").status, 400);

        let direction = bounded_fraction(
            &json!({ "news_bias": -0.5 }),
            "news_bias",
            0.0,
            -1.0,
            1.0,
        );
        assert_eq!(direction.expect("a direction"), -0.5);
        let hot = json!({ "exploration_temp": 1.5 });
        let over_temp = bounded_fraction(
            &hot,
            "exploration_temp",
            DEFAULT_EXPLORATION_TEMP,
            0.0,
            1.0,
        );
        assert_eq!(over_temp.expect_err("over the temperature").status, 400);
    }

    #[test]
    fn the_regime_seed_and_execution_mode_are_read_or_refused() {
        let bear = regime_of(&json!({ "regime": "bear_crash" }));
        assert_eq!(bear.expect("a named regime"), ScenarioRegime::BearCrash);
        let quiet = regime_of(&json!({}));
        assert_eq!(quiet.expect("the default"), ScenarioRegime::Neutral);
        let moonshot = regime_of(&json!({ "regime": "moonshot" }));
        assert_eq!(moonshot.expect_err("no such regime").status, 400);

        let seed = parse_seed(&json!({ "seed": 7 }));
        assert_eq!(seed.expect("a seed"), Some(7));
        let negative = parse_seed(&json!({ "seed": -1 }));
        assert_eq!(negative.expect_err("not a count of draws").status, 400);

        let taker = execution_mode(&json!({ "execution_mode": "TAKER" }));
        assert_eq!(taker.expect("a mode, whatever case it arrived in"), "taker");
        let resting = execution_mode(&json!({}));
        assert_eq!(resting.expect("the default"), "maker");
        let swap = execution_mode(&json!({ "execution_mode": "swap" }));
        assert_eq!(swap.expect_err("no such mode").status, 400);
    }

    // -- the server answering on a real socket ----------------------------------

    /// A token file a test owns: regular, 0600, held by the user this process runs as.
    fn token_file(directory: &Path) -> PathBuf {
        let path = directory.join("compute-token");
        std::fs::write(&path, format!("{TEST_TOKEN}\n")).expect("the token writes");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                .expect("the mode applies");
        }
        path
    }

    /// Mean-reverting bars at a fixed step, through the same generator the CLI's
    /// synthetic demo uses, so the fixture is identical on every machine and rules have
    /// something to trade on.
    fn seeded_bars(symbol: &str, count: usize, step: chrono::Duration) -> Vec<Bar> {
        let start = Utc
            .with_ymd_and_hms(2024, 1, 2, 0, 0, 0)
            .single()
            .expect("a valid instant");
        let mut state = 20_261_207u64;
        let mut price = 100.0f64;
        let mut bars = Vec::with_capacity(count);
        for index in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
            let cycle = (index as f64 / 8.0).sin() * 14.0;
            price = (price + 0.25 * (100.0 + cycle - price) + noise * 1.5).max(1.0);
            let open = price * (1.0 + noise * 0.003);
            bars.push(Bar::new(
                symbol,
                start + step * index as i32,
                open,
                open.max(price) * 1.005,
                open.min(price) * 0.995,
                price,
                1_000_000.0,
                None::<String>,
            ));
        }
        bars
    }

    /// A server on an ephemeral loopback port over a temporary MyBook of synthetic bars.
    struct Surface {
        _temp: tempfile::TempDir,
        address: SocketAddr,
    }

    impl Surface {
        async fn new() -> Surface {
            let temp = tempfile::tempdir().expect("a temporary directory");
            let mybook = temp.path().join("mybook");
            std::fs::create_dir_all(&mybook).expect("the archive directory is made");
            let book = MyBook::new(mybook.as_path());
            for (symbol, step) in [
                ("BTCEUR_4H", chrono::Duration::hours(4)),
                ("BTCEUR_1D", chrono::Duration::days(1)),
            ] {
                book.upsert_bars(symbol, &seeded_bars(symbol, FIXTURE_BARS, step))
                    .expect("the bars write");
            }
            let config = ComputeConfig {
                bind: "127.0.0.1:0".to_string(),
                token_file: token_file(temp.path()),
                paths: Paths {
                    mybook: Some(mybook),
                    journal: None,
                },
                allow_non_loopback: false,
                json: true,
            };
            let compute = Arc::new(Compute::new(&config).expect("the server builds"));
            let listener = TcpListener::bind(compute.bind_addr())
                .await
                .expect("the port binds");
            let address = listener.local_addr().expect("the address reads back");
            tokio::spawn(async move { axum::serve(listener, router(compute)).await });
            Surface {
                _temp: temp,
                address,
            }
        }

        async fn ask(&self, request: &[u8]) -> String {
            let socket = TcpStream::connect(self.address)
                .await
                .expect("the server answers");
            let (mut reader, mut writer) = socket.into_split();
            // Written from its own task: a server that refuses a body over its cap stops
            // reading, and the refusal is what this is testing, not the write.
            let payload = request.to_vec();
            let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
            let writing = tokio::spawn(async move {
                let _ = writer.write_all(&payload).await;
                let _ = writer.flush().await;
                let _ = done_rx.await;
            });
            let mut answered = Vec::new();
            reader
                .read_to_end(&mut answered)
                .await
                .expect("the answer reads");
            let _ = done_tx.send(());
            let _ = writing.await;
            String::from_utf8_lossy(&answered).into_owned()
        }

        async fn get(&self, target: &str, token: Option<&str>) -> String {
            self.ask(&request("GET", target, token, b"")).await
        }

        async fn post(&self, target: &str, token: Option<&str>, body: Value) -> String {
            self.ask(&request(
                "POST",
                target,
                token,
                serde_json::to_vec(&body).expect("the body serialises").as_slice(),
            ))
            .await
        }
    }

    /// A request the server answers and then hangs up on, so the answer can be read.
    fn request(method: &str, target: &str, token: Option<&str>, body: &[u8]) -> Vec<u8> {
        let mut head = format!("{method} {target} HTTP/1.1\r\nhost: 127.0.0.1\r\n");
        if let Some(token) = token {
            head.push_str(&format!("{TOKEN_HEADER}: {token}\r\n"));
        }
        if !body.is_empty() {
            head.push_str(&format!(
                "content-type: application/json\r\ncontent-length: {}\r\n",
                body.len()
            ));
        }
        head.push_str("connection: close\r\n\r\n");
        let mut raw = head.into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    fn status_of(answer: &str) -> u16 {
        answer
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or(0)
    }

    fn body_of(answer: &str) -> &str {
        answer
            .split_once("\r\n\r\n")
            .map(|(_, body)| body)
            .unwrap_or("")
    }

    fn json_of(answer: &str) -> Value {
        serde_json::from_str(body_of(answer)).expect("the body is json")
    }

    #[tokio::test]
    async fn the_health_check_answers_without_a_token() {
        let surface = Surface::new().await;
        let answered = surface.get(HEALTH_PATH, None).await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let body = json_of(&answered);
        assert_eq!(body["ok"], true);
        assert_eq!(body["role"], "compute");
        assert_eq!(body["mybook_available"], true);
        assert_eq!(body["symbols"], 2);
        assert_eq!(body["strategies"], Registry::builtin().len());
    }

    #[tokio::test]
    async fn every_route_but_health_demands_the_token() {
        let surface = Surface::new().await;
        for target in [
            "/compute/archives",
            "/compute/ingest",
            "/compute/strategies",
            "/compute/sweep",
            "/compute/context",
            "/compute/scenarios",
            "/compute/outlook",
        ] {
            let missing = surface.get(target, None).await;
            assert_eq!(status_of(&missing), 401, "{target} was refused: {missing}");
            assert_eq!(json_of(&missing)["error"]["code"], "unauthorized");

            let wrong = surface.get(target, Some("00000000000000000000000000000000")).await;
            assert_eq!(status_of(&wrong), 401, "{target} took a wrong token");
        }
        // The header is found whatever case it arrived in.
        let mixed = format!(
            "GET /compute/archives HTTP/1.1\r\nhost: 127.0.0.1\r\n\
             X-Lucina-Plugin-Token: {TEST_TOKEN}\r\nconnection: close\r\n\r\n"
        )
        .into_bytes();
        assert_eq!(status_of(&surface.ask(&mixed).await), 200);
    }

    #[tokio::test]
    async fn the_archives_route_lists_every_symbol_with_its_history() {
        let surface = Surface::new().await;
        let answered = surface.get("/compute/archives", Some(TEST_TOKEN)).await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let body = json_of(&answered);
        assert_eq!(body["count"], 2);
        let rows = body["archives"].as_array().expect("the rows");
        let symbols: Vec<&str> = rows
            .iter()
            .map(|row| row["symbol"].as_str().expect("a symbol"))
            .collect();
        assert_eq!(symbols, vec!["BTCEUR_1D", "BTCEUR_4H"]);
        for row in rows {
            assert_eq!(row["bars"], FIXTURE_BARS);
            assert!(row["first_bar"]
                .as_str()
                .is_some_and(|stamp| stamp.ends_with('Z')));
            assert!(row["last_bar"]
                .as_str()
                .is_some_and(|stamp| stamp.ends_with('Z')));
            assert!(row["periods_per_year"]
                .as_f64()
                .is_some_and(|cadence| cadence > 0.0));
        }
    }

    #[tokio::test]
    async fn the_strategies_route_costs_every_rule_and_reports_its_round_trip() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/strategies",
                Some(TEST_TOKEN),
                json!({ "symbol": "BTCEUR_4H", "fee_bps": 25.0, "slippage_bps": 5.0 }),
            )
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let body = json_of(&answered);
        assert_eq!(body["symbol"], "BTCEUR_4H");
        assert_eq!(body["bars_available"], FIXTURE_BARS);
        assert_eq!(body["costs"]["fee_bps"], 25.0);
        assert_eq!(body["costs"]["slippage_bps"], 5.0);
        assert!(body["benchmark_return"].as_f64().is_some());
        assert!(body["periods_per_year"].as_f64().is_some());

        let rules = body["rules"].as_array().expect("the rules");
        assert_eq!(rules.len(), Registry::builtin().len());
        assert!(
            rules
                .iter()
                .any(|rule| rule["trades"].as_u64().unwrap_or(0) > 0),
            "the fixture has to trade at least once"
        );
        for rule in rules {
            for field in [
                "id",
                "name",
                "trades",
                "total_return",
                "sharpe",
                "max_drawdown",
                "last_signal",
                "edge_unavailable",
            ] {
                assert!(rule.get(field).is_some(), "{field} is missing: {rule}");
            }
            let trades = rule["trades"].as_u64().expect("a trade count");
            let total = rule["total_return"].as_f64().expect("a return");
            match rule["avg_edge_rt_bps"].as_f64() {
                Some(edge) => {
                    assert!(trades > 0 && total > -1.0, "{rule}");
                    let breakeven = rule["breakeven_side_bps"]
                        .as_f64()
                        .expect("a breakeven");
                    assert!((breakeven - edge / 2.0).abs() < 1e-9, "{rule}");
                }
                None => assert!(
                    trades == 0 || total <= -1.0,
                    "a rule with trades and a return has a round trip: {rule}"
                ),
            }
        }
    }

    #[tokio::test]
    async fn the_strategies_route_windows_the_bars_it_was_asked_for() {
        let surface = Surface::new().await;
        let from = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap();
        let to = from + chrono::Duration::days(30);
        let answered = surface
            .post(
                "/compute/strategies",
                Some(TEST_TOKEN),
                json!({
                    "symbol": "BTCEUR_4H",
                    "from": from.to_string(),
                    "to": to.to_string(),
                    "strategies": ["sma-cross"],
                }),
            )
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let answer = json_of(&answered);
        let bars = answer["bars_available"].as_u64().expect("a bar count");
        assert!(bars > 0 && bars < FIXTURE_BARS as u64, "the window narrowed the bars: {bars}");
        assert_eq!(answer["rules"].as_array().expect("the rules").len(), 1);
        assert_eq!(answer["from"], from.to_string());
        assert_eq!(answer["to"], to.to_string());
    }

    #[tokio::test]
    async fn the_sweep_route_runs_every_symbol_regime_and_split() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/sweep",
                Some(TEST_TOKEN),
                json!({
                    "symbols": ["BTCEUR_4H", "BTCEUR_1D"],
                    "regimes": [
                        { "label": "taker", "fee_bps": 25.0, "slippage_bps": 5.0 },
                        { "label": "gross", "fee_bps": 0.0, "slippage_bps": 0.0 },
                    ],
                    "oos_from": "2024-06-01",
                    "strategies": ["sma-cross", "rsi2-reversion"],
                }),
            )
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let answer = json_of(&answered);
        let cells = answer["results"].as_array().expect("the cells");
        // 2 symbols x 2 regimes x 3 splits.
        assert_eq!(cells.len(), 12, "{}", cells.len());
        let splits: BTreeSet<&str> = cells
            .iter()
            .map(|cell| cell["split"].as_str().expect("a split"))
            .collect();
        assert_eq!(
            splits
                .into_iter()
                .collect::<Vec<_>>(),
            vec!["full", "in_sample", "out_of_sample"]
        );
        for cell in cells {
            assert!(cell["symbol"].as_str().is_some());
            assert!(cell["regime"]["label"].as_str().is_some());
            assert_eq!(cell["rules"].as_array().expect("the rules").len(), 2);
        }
        // The in-sample window ends the day before the split, the out-of-sample one
        // starts on it.
        let in_sample = cells
            .iter()
            .find(|cell| cell["split"] == SPLIT_IN_SAMPLE)
            .expect("an in-sample cell");
        let out_of_sample = cells
            .iter()
            .find(|cell| cell["split"] == SPLIT_OUT_OF_SAMPLE)
            .expect("an out-of-sample cell");
        assert_eq!(in_sample["to"], "2024-05-31");
        assert_eq!(out_of_sample["from"], "2024-06-01");
    }

    #[tokio::test]
    async fn the_sweep_route_defaults_its_regimes() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/sweep",
                Some(TEST_TOKEN),
                json!({ "symbols": ["BTCEUR_1D"], "strategies": ["sma-cross"] }),
            )
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let answer = json_of(&answered);
        let regimes = answer["regimes"].as_array().expect("the regimes");
        assert_eq!(regimes.len(), 3);
        assert_eq!(regimes[0]["label"], "taker");
        assert_eq!(answer["results"].as_array().expect("the cells").len(), 3);
    }

    #[tokio::test]
    async fn a_bad_request_is_refused_with_the_contract_body() {
        let surface = Surface::new().await;
        let cases: Vec<(String, Value)> = vec![
            ("/compute/strategies".to_string(), json!({ "symbol": "not a symbol!!" })),
            (
                "/compute/strategies".to_string(),
                json!({ "symbol": "BTCEUR_4H", "fee_bps": -1.0 }),
            ),
            (
                "/compute/strategies".to_string(),
                json!({ "symbol": "BTCEUR_4H", "slippage_bps": -0.5 }),
            ),
            (
                "/compute/strategies".to_string(),
                json!({ "symbol": "BTCEUR_4H", "strategies": ["no-such-rule"] }),
            ),
            (
                "/compute/strategies".to_string(),
                json!({ "symbol": "BTCEUR_4H", "from": "2025-01-02", "to": "2025-01-01" }),
            ),
            ("/compute/sweep".to_string(), json!({ "symbols": [] })),
            (
                "/compute/sweep".to_string(),
                json!({ "symbols": ["BTCEUR_1D"], "oos_from": "2024-06-01", "to": "2024-05-01" }),
            ),
            (
                "/compute/sweep".to_string(),
                json!({ "symbols": ["BTCEUR_1D"], "oos_from": "2024-06-01", "from": "2024-07-01" }),
            ),
            (
                "/compute/ingest".to_string(),
                json!({ "market": "VWCEd_EQ", "days": 10 }),
            ),
            ("/compute/ingest".to_string(), json!({ "market": "BTC-EUR", "days": 0 })),
            (
                "/compute/ingest".to_string(),
                json!({ "market": "BTC-EUR", "days": MAX_CANDLE_LIMIT + 1 }),
            ),
            (
                "/compute/ingest".to_string(),
                json!({ "market": "BTC-EUR", "symbol": "../escape" }),
            ),
            (
                "/compute/strategies".to_string(),
                json!({ "symbol": "BTCEUR_4H", "strategies": vec!["sma-cross"; Registry::builtin().len() + 1] }),
            ),
            (
                "/compute/sweep".to_string(),
                json!({
                    "symbols": ["BTCEUR_1D"],
                    "regimes": [{ "label": "partial", "fee_bps": 15.0 }]
                }),
            ),
            (
                "/compute/sweep".to_string(),
                json!({
                    "symbols": ["BTCEUR_1D"],
                    "regimes": [{ "label": "x".repeat(MAX_REGIME_LABEL_LEN + 1), "fee_bps": 15.0, "slippage_bps": 2.0 }]
                }),
            ),
            (
                "/compute/sweep".to_string(),
                json!({ "symbols": ["BTCEUR_1D"], "oos_from": NaiveDate::MIN.to_string() }),
            ),
        ];
        for (target, body) in cases {
            let answered = surface.post(&target, Some(TEST_TOKEN), body.clone()).await;
            assert_eq!(
                status_of(&answered),
                400,
                "{target} with {body} was refused with {answered}"
            );
            let refusal = json_of(&answered);
            assert_eq!(refusal["error"]["code"], "bad_request", "{refusal}");
            assert!(refusal["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()));
        }
    }

    #[tokio::test]
    async fn a_symbol_the_archive_holds_nothing_for_is_a_404() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/strategies",
                Some(TEST_TOKEN),
                json!({ "symbol": "BTCEUR_15M" }),
            )
            .await;
        assert_eq!(status_of(&answered), 404, "{answered}");
        assert_eq!(json_of(&answered)["error"]["code"], "not_found");
    }

    #[tokio::test]
    async fn an_unknown_route_is_a_404_and_a_oversized_body_is_refused() {
        let surface = Surface::new().await;
        let unknown = surface.get("/compute/nothing", Some(TEST_TOKEN)).await;
        assert_eq!(status_of(&unknown), 404, "{unknown}");
        assert_eq!(json_of(&unknown)["error"]["code"], "not_found");

        let body = vec![b'x'; MAX_REQUEST_BYTES + 1024];
        let oversized = surface
            .ask(&request("POST", "/compute/strategies", Some(TEST_TOKEN), &body))
            .await;
        assert_eq!(status_of(&oversized), 413, "{oversized}");
        let refusal = json_of(&oversized);
        assert_eq!(refusal["error"]["code"], "payload_too_large");
        assert!(
            refusal["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("262144")),
            "the refusal names the cap: {refusal}"
        );
    }

    // -- the routes that read the world, and the fan drawn over the archive -----------

    #[tokio::test]
    async fn the_live_routes_refuse_a_post_that_carries_no_token() {
        let surface = Surface::new().await;
        for target in [
            "/compute/context",
            "/compute/scenarios",
            "/compute/outlook",
        ] {
            let missing = surface
                .post(target, None, json!({ "market": "BTC-EUR" }))
                .await;
            assert_eq!(status_of(&missing), 401, "{target} was refused: {missing}");
            assert_eq!(json_of(&missing)["error"]["code"], "unauthorized");

            let wrong = surface
                .post(
                    target,
                    Some("00000000000000000000000000000000"),
                    json!({ "market": "BTC-EUR" }),
                )
                .await;
            assert_eq!(status_of(&wrong), 401, "{target} took a wrong token");
        }
    }

    #[tokio::test]
    async fn the_scenarios_route_draws_a_fan_and_a_sleeve() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/scenarios",
                Some(TEST_TOKEN),
                json!({
                    "symbol": "BTCEUR_4H",
                    "strategies": ["sma-cross", "rsi2-reversion"],
                    "horizon_bars": 15,
                    "paths": 30,
                    "seed": 7,
                }),
            )
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let body = json_of(&answered);
        assert_eq!(body["symbol"], "BTCEUR_4H");

        let scenarios = &body["scenarios"];
        assert_eq!(scenarios["bars_used"], FIXTURE_BARS);
        assert_eq!(scenarios["horizon_bars"], 15);
        assert_eq!(scenarios["paths"], 30);
        assert_eq!(scenarios["seed"], 7);
        assert_eq!(scenarios["regime"], "neutral");
        assert_eq!(scenarios["news_bias"], 0.0);
        assert_eq!(scenarios["costs"]["fee_bps"], SCENARIO_FEE_BPS);
        assert_eq!(scenarios["costs"]["slippage_bps"], SCENARIO_SLIPPAGE_BPS);
        assert!(scenarios["last_close"].as_f64().is_some_and(|close| close > 0.0));

        let fan = &scenarios["price_fan"];
        let prices = [
            fan["p5"].as_f64().expect("a 5th percentile price"),
            fan["p25"].as_f64().expect("a price"),
            fan["p50"].as_f64().expect("a median price"),
            fan["p75"].as_f64().expect("a price"),
            fan["p95"].as_f64().expect("a 95th percentile price"),
        ];
        for price in prices {
            assert!(price > 0.0, "every terminal price is positive: {prices:?}");
        }
        for pair in prices.windows(2) {
            assert!(pair[0] <= pair[1], "the fan is ordered: {prices:?}");
        }
        let prob_up = fan["prob_up"].as_f64().expect("a share");
        assert!((0.0..=1.0).contains(&prob_up), "{prob_up} is not a share");
        let tail = fan["cvar_95_return"].as_f64().expect("a tail");
        let p5 = fan["p5_return"].as_f64().expect("a 5th percentile return");
        assert!(tail <= p5, "the tail is worse than the 5% mark: {tail} vs {p5}");

        let rules = scenarios["strategies"].as_array().expect("the rules");
        assert_eq!(rules.len(), 2);
        for rule in rules {
            for field in [
                "id",
                "name",
                "prob_profit",
                "prob_beat_bh",
                "p5_return",
                "p50_return",
                "p95_return",
                "cvar_95_return",
                "p50_max_drawdown",
                "p95_max_drawdown",
                "avg_trades",
                "avg_fee_drag_bps",
                "fee_viable",
            ] {
                assert!(rule.get(field).is_some(), "{field} is missing: {rule}");
            }
            let share = rule["prob_profit"].as_f64().expect("a share");
            assert!((0.0..=1.0).contains(&share), "{rule}");
        }

        let baseline = &scenarios["random_baseline"];
        for field in ["p5_return", "p50_return", "p95_return", "prob_profit", "avg_trades"] {
            assert!(baseline[field].is_number(), "{field} is missing: {baseline}");
        }

        let ensemble = &body["ensemble"];
        assert_eq!(ensemble["seed"], 7);
        assert_eq!(ensemble["exploration_temp"], DEFAULT_EXPLORATION_TEMP);
        assert!(ensemble["stance"].as_str().is_some());
        assert!(ensemble["fee_hurdle"].as_str().is_some());
        assert!(ensemble["live_round_trip_cost_bps"].as_f64().is_some_and(|cost| cost > 0.0));
        let members = ensemble["members"].as_array().expect("the members");
        assert_eq!(members.len(), 2);
        for member in members {
            for field in [
                "id",
                "last_signal",
                "edge_verdict",
                "base_weight",
                "sampled_weight",
                "historical_sharpe",
            ] {
                assert!(member.get(field).is_some(), "{field} is missing: {member}");
            }
        }
    }

    #[tokio::test]
    async fn a_named_seed_replays_the_same_fan_and_the_same_sleeve() {
        let surface = Surface::new().await;
        let body = json!({
            "symbol": "BTCEUR_1D",
            "strategies": ["sma-cross"],
            "horizon_bars": 10,
            "paths": 20,
            "seed": 11,
        });
        let first = surface
            .post("/compute/scenarios", Some(TEST_TOKEN), body.clone())
            .await;
        let second = surface
            .post("/compute/scenarios", Some(TEST_TOKEN), body.clone())
            .await;
        let first_body = json_of(&first);
        let second_body = json_of(&second);
        assert_eq!(first_body["scenarios"], second_body["scenarios"]);
        assert_eq!(first_body["ensemble"], second_body["ensemble"]);
    }

    #[tokio::test]
    async fn the_scenario_route_refuses_a_body_outside_its_bounds() {
        let surface = Surface::new().await;
        let cases: Vec<Value> = vec![
            json!({}),
            json!({ "symbol": "not a symbol!!" }),
            json!({ "symbol": "BTCEUR_4H", "paths": MIN_PATHS - 1 }),
            json!({ "symbol": "BTCEUR_4H", "paths": MAX_PATHS + 1 }),
            json!({ "symbol": "BTCEUR_4H", "horizon_bars": MIN_HORIZON_BARS - 1 }),
            json!({ "symbol": "BTCEUR_4H", "horizon_bars": MAX_HORIZON_BARS + 1 }),
            json!({ "symbol": "BTCEUR_4H", "block_len": MIN_BLOCK_LEN - 1 }),
            json!({ "symbol": "BTCEUR_4H", "block_len": MAX_BLOCK_LEN + 1 }),
            json!({ "symbol": "BTCEUR_4H", "exploration_temp": -0.1 }),
            json!({ "symbol": "BTCEUR_4H", "exploration_temp": 1.5 }),
            json!({ "symbol": "BTCEUR_4H", "regime": "moonshot" }),
            json!({ "symbol": "BTCEUR_4H", "news_bias": 2.0 }),
            json!({ "symbol": "BTCEUR_4H", "news_bias": "loud" }),
            json!({ "symbol": "BTCEUR_4H", "fee_bps": -1.0 }),
            json!({ "symbol": "BTCEUR_4H", "slippage_bps": -0.5 }),
            json!({ "symbol": "BTCEUR_4H", "seed": -1 }),
            json!({ "symbol": "BTCEUR_4H", "strategies": ["no-such-rule"] }),
        ];
        for body in cases {
            let answered = surface
                .post("/compute/scenarios", Some(TEST_TOKEN), body.clone())
                .await;
            assert_eq!(
                status_of(&answered),
                400,
                "{body} was refused with {answered}"
            );
            let refusal = json_of(&answered);
            assert_eq!(refusal["error"]["code"], "bad_request", "{refusal}");
            assert!(refusal["error"]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()));
        }
    }

    #[tokio::test]
    async fn a_scenario_over_history_too_short_to_draw_is_a_404() {
        let surface = Surface::new().await;
        let answered = surface
            .post(
                "/compute/scenarios",
                Some(TEST_TOKEN),
                json!({ "symbol": "BTCEUR_15M" }),
            )
            .await;
        assert_eq!(status_of(&answered), 404, "{answered}");
        assert_eq!(json_of(&answered)["error"]["code"], "not_found");
    }

    #[tokio::test]
    async fn the_live_routes_refuse_a_body_before_they_reach_out() {
        let surface = Surface::new().await;
        let cases: Vec<(&str, Value)> = vec![
            ("/compute/context", json!({})),
            ("/compute/context", json!({ "market": "VWCEd_EQ" })),
            ("/compute/outlook", json!({ "market": "VWCEd_EQ" })),
            (
                "/compute/outlook",
                json!({ "market": "BTC-EUR", "symbol": "not a symbol!!" }),
            ),
            (
                "/compute/outlook",
                json!({ "market": "ETH-EUR", "symbol": "BTCEUR_4H" }),
            ),
            (
                "/compute/outlook",
                json!({ "market": "BTC-EUR", "symbol": "BTCEUR_4H", "execution_mode": "swap" }),
            ),
            (
                "/compute/outlook",
                json!({
                    "market": "BTC-EUR",
                    "symbol": "BTCEUR_4H",
                    "paths": MAX_PATHS + 1,
                }),
            ),
            (
                "/compute/outlook",
                json!({
                    "market": "BTC-EUR",
                    "symbol": "BTCEUR_4H",
                    "exploration_temp": 2.0,
                }),
            ),
        ];
        for (target, body) in cases {
            let answered = surface.post(target, Some(TEST_TOKEN), body.clone()).await;
            assert_eq!(
                status_of(&answered),
                400,
                "{target} with {body} was refused with {answered}"
            );
            assert_eq!(json_of(&answered)["error"]["code"], "bad_request", "{answered}");
        }
    }
}