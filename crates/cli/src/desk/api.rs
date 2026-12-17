//! The desk's HTTP surface: axum routes, one handler per route, one JSON contract.
//!
//! Every route but `GET /plugin.json` and `GET /health` demands the token the
//! operator's file holds, compared in constant time, and every refusal is
//! `{"error":{"code","message"}}`. [`ROUTES`] is the whole surface, and the test at
//! the bottom of this file reads it for the words that would name a route moving
//! money between accounts.
//!
//! Nothing here invents a route that withdraws, deposits or transfers: the desk
//! reads, proposes, and places only what the owner approved.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::body::{to_bytes, Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response as HttpResponse};
use axum::routing::{delete, get, post};
use axum::Router;
use chrono::Utc;
use serde_json::{json, Value};
use tokio::net::TcpListener;

use lucina_trading_core::Bar;
use lucina_trading_storage::WatchlistItem;
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::{Registry, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS};

use crate::desk::proposals::{self, Held, RefreshOptions, PROPOSAL_PAGE};
use crate::desk::{
    plugin_manifest, presented_token, unauthorized, Desk, DeskError, DESK_PAGE, MAX_REQUEST_BYTES,
    REQUEST_TIMEOUT,
};
use crate::paper_auto::THOUGHT_PAGE;

/// Every route the desk answers, as (method, path), with parameters in braces.
///
/// The table is the surface: axum answers a request for a path that is not here
/// with a 404 and a request for a path that is here under another method with a
/// 405, and [`methods_on`] reads this table to name the methods a 405 should point
/// at. The test at the bottom of this file reads it for the words that would name a
/// route moving money between accounts.
const ROUTES: [(&str, &str); 19] = [
    ("GET", "/plugin.json"),
    ("GET", "/health"),
    ("GET", "/ui"),
    ("GET", "/ui/"),
    ("GET", "/api/overview"),
    ("GET", "/api/watchlist"),
    ("PUT", "/api/watchlist"),
    ("GET", "/api/strategies"),
    ("GET", "/api/meter"),
    ("GET", "/api/signals"),
    ("GET", "/api/proposals"),
    ("POST", "/api/proposals/refresh"),
    ("POST", "/api/proposals"),
    ("POST", "/api/proposals/{id}/approve"),
    ("POST", "/api/proposals/{id}/confirm"),
    ("POST", "/api/proposals/{id}/reject"),
    ("DELETE", "/api/orders/{venue}/{orderId}"),
    ("GET", "/api/journal"),
    ("GET", "/api/paper-auto"),
];

/// The two routes that answer without a token, so a host can find the desk and
/// see that it is up before the owner's page holds one.
const OPEN_ROUTES: [&str; 2] = ["/plugin.json", "/health"];

/// The most journal rows one read answers.
const JOURNAL_PAGE: usize = 50;

// ---------------------------------------------------------------------------
// The answer
// ---------------------------------------------------------------------------

/// One answer: a status, a content type and a body.
struct Response {
    status: u16,
    content_type: &'static str,
    body: String,
}

impl Response {
    fn json(value: Value) -> Self {
        Self::answer(value, 200, "application/json")
    }

    fn html(body: &str) -> Self {
        Self {
            status: 200,
            content_type: "text/html; charset=utf-8",
            body: body.to_string(),
        }
    }

    /// The contract's refusal: a status, and `{"error":{"code","message"}}`.
    fn problem(error: &DeskError) -> Self {
        Self::answer(error.value(), error.status, "application/json")
    }

    fn answer(value: Value, status: u16, content_type: &'static str) -> Self {
        Self {
            status,
            content_type,
            body: serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string()),
        }
    }
}

impl IntoResponse for Response {
    /// No CORS header at all: the desk answers the host that holds its token and
    /// gives no other origin a say. The length is left to the body, which declares
    /// itself.
    fn into_response(self) -> HttpResponse {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (
            status,
            [(header::CONTENT_TYPE, self.content_type)],
            self.body,
        )
            .into_response()
    }
}

impl IntoResponse for DeskError {
    fn into_response(self) -> HttpResponse {
        Response::problem(&self).into_response()
    }
}

fn parse_query(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// One value from a request's query string.
fn query_value(uri: &Uri, key: &str) -> Option<String> {
    parse_query(uri.query().unwrap_or_default())
        .into_iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// The body as JSON. An absent body is `null`, which the routes that take one read
/// as "nothing asked for".
fn parse_json(body: &[u8]) -> Result<Value, DeskError> {
    if body.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_slice(body)
        .map_err(|error| DeskError::bad_request(format!("the body is not JSON: {error}")))
}

// ---------------------------------------------------------------------------
// Serving
// ---------------------------------------------------------------------------

/// Answer every connection until the listener stops.
pub async fn serve_http(listener: TcpListener, desk: Arc<Desk>) -> Result<()> {
    axum::serve(listener, router(desk))
        .await
        .context("the desk listener stopped")
}

/// The desk's routes, each with its handler, and over all of them the token gate,
/// the body cap, the request timeout and the promise that every refusal carries the
/// contract's body.
pub fn router(desk: Arc<Desk>) -> Router {
    Router::new()
        .route("/plugin.json", get(manifest))
        .route("/health", get(health))
        .route("/ui", get(page))
        .route("/ui/", get(page))
        .route("/ui/{asset}", get(page_asset))
        .route("/api/overview", get(overview))
        .route("/api/watchlist", get(watchlist).put(replace_watchlist))
        .route("/api/strategies", get(list_strategies))
        .route("/api/meter", get(read_meter))
        .route("/api/signals", get(signals))
        .route("/api/proposals", get(list_proposals).post(own_order))
        .route("/api/proposals/refresh", post(refresh))
        .route("/api/proposals/{id}/approve", post(approve))
        .route("/api/proposals/{id}/confirm", post(confirm))
        .route("/api/proposals/{id}/reject", post(reject))
        .route("/api/orders/{venue}/{orderId}", delete(cancel))
        .route("/api/journal", get(read_journal))
        .route("/api/paper-auto", get(paper_auto))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .layer(middleware::from_fn(contract_errors))
        .layer(middleware::from_fn(time_limit))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&desk),
            require_token,
        ))
        .with_state(desk)
}

// ---------------------------------------------------------------------------
// What stands between a request and a route
// ---------------------------------------------------------------------------

/// Refuse every route but [`OPEN_ROUTES`] without the token.
async fn require_token(
    State(desk): State<Arc<Desk>>,
    request: Request,
    next: Next,
) -> HttpResponse {
    if authorized(&desk, request.method(), request.uri(), request.headers()) {
        return next.run(request).await;
    }
    Response::problem(&unauthorized()).into_response()
}

/// Whether this request may through to the routes: the manifest and the health
/// check answer without a token, so a host can find the desk and see that it is up
/// before the owner's page holds one; everything else carries it.
fn authorized(desk: &Desk, method: &Method, uri: &Uri, headers: &HeaderMap) -> bool {
    let open = *method == Method::GET && OPEN_ROUTES.contains(&uri.path());
    open || desk.token().accepts(presented_token(headers))
}

/// Drop a request the desk has not answered within [`REQUEST_TIMEOUT`], so one slow
/// client cannot hold a connection open forever.
async fn time_limit(request: Request, next: Next) -> HttpResponse {
    match tokio::time::timeout(REQUEST_TIMEOUT, next.run(request)).await {
        Ok(answered) => answered,
        Err(_) => Response::problem(&DeskError::new(
            408,
            "timeout",
            "the desk gave up waiting for this request",
        ))
        .into_response(),
    }
}

/// Every refusal the contract answers carries `{"error":{"code","message"}}`. The
/// bodies axum writes for its own rejections — a body over the cap, a path served
/// by another method — are not json and carry no message of the desk's own, so
/// one of the contract's is put in their place here.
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
    let refusal = Response::problem(&refusal(status, &method, &path));
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(refusal.content_type),
    );
    HttpResponse::from_parts(parts, Body::from(refusal.body))
}

/// The refusal a status axum chose is answered with. The code names the status, and
/// a 405 also names the methods the path does answer, so the owner's page can say
/// what to send instead.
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
        StatusCode::METHOD_NOT_ALLOWED => format!(
            "the desk does not answer {method} on {path}; that path is served by {}",
            methods_on(path).join(", ")
        ),
        StatusCode::PAYLOAD_TOO_LARGE => format!(
            "the desk reads a body of at most {MAX_REQUEST_BYTES} bytes, and this one was longer"
        ),
        _ => format!("the desk answered {status}"),
    };
    DeskError::new(status.as_u16(), code, message)
}

/// The methods [`ROUTES`] serves this path under.
fn methods_on(path: &str) -> Vec<&'static str> {
    ROUTES
        .iter()
        .filter(|(_, known)| shape_matches(known, path))
        .map(|(method, _)| *method)
        .collect()
}

/// One route pattern against one concrete path, where `{name}` stands for any
/// single segment.
fn shape_matches(pattern: &str, path: &str) -> bool {
    let pattern: Vec<&str> = pattern.split('/').collect();
    let path: Vec<&str> = path.split('/').collect();
    pattern.len() == path.len()
        && pattern
            .iter()
            .zip(&path)
            .all(|(expected, actual)| expected.starts_with('{') || expected == actual)
}

/// A path the desk does not serve. The token is asked for here too, because the
/// layer that asks for it does not wrap this handler.
async fn not_found(
    State(desk): State<Arc<Desk>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
) -> HttpResponse {
    if !authorized(&desk, &method, &uri, &headers) {
        return Response::problem(&unauthorized()).into_response();
    }
    Response::problem(&DeskError::not_found(format!(
        "no route: {method} {}",
        uri.path()
    )))
    .into_response()
}

// ---------------------------------------------------------------------------
// The routes
// ---------------------------------------------------------------------------

async fn manifest() -> Response {
    Response::json(plugin_manifest())
}

async fn health() -> Response {
    Response::json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn page() -> Response {
    Response::html(DESK_PAGE)
}

/// The page is one self-contained file, so it has no other assets.
async fn page_asset() -> Result<Response, DeskError> {
    Err(DeskError::not_found(
        "the desk page is one self-contained file, so it has no other assets",
    ))
}

/// What the desk sees: the venues, what they hold, and the limits it enforces.
async fn overview(State(desk): State<Arc<Desk>>) -> Response {
    let now = Utc::now();
    let base = desk
        .policy()
        .base_currency()
        .unwrap_or("EUR")
        .to_ascii_uppercase();
    let mut venues = Vec::new();
    let mut total = 0.0;
    for venue in desk.venues().all() {
        let row = venue.overview().await;
        if let Some(positions) = row["positions"].as_array() {
            for position in positions {
                total += number(position.get("valueEur"));
            }
        }
        if let Some(cash) = row["cash"].as_array() {
            for row in cash {
                if row.get("currency").and_then(Value::as_str) == Some(base.as_str()) {
                    total += number(row.get("available"));
                }
            }
        }
        venues.push(row);
    }
    let policy = desk.policy();
    Response::json(json!({
        "asOf": now,
        "venues": venues,
        "totalValueEur": total,
        "policy": {
            "liveAuthorized": policy.live_authorized,
            "maximumPositionSize": policy.maximum_position_size,
            "maximumDailyLoss": policy.maximum_daily_loss,
            "experimentalCapital": policy.experimental_capital,
            "baseCurrency": policy.base_currency(),
        },
    }))
}

/// The watchlist as the contract answers it.
fn watchlist_items(items: &[WatchlistItem]) -> Value {
    Value::Array(
        items
            .iter()
            .map(|item| {
                json!({
                    "symbol": item.symbol,
                    "venue": item.venue,
                    "strategies": item.strategies,
                })
            })
            .collect(),
    )
}

async fn watchlist(State(desk): State<Arc<Desk>>) -> Response {
    Response::json(json!({ "items": watchlist_items(&desk.watchlist()) }))
}

/// Replace the watchlist. Every row is validated before one is written, so a list
/// the desk cannot propose on never reaches the journal.
async fn replace_watchlist(
    State(desk): State<Arc<Desk>>,
    body: Bytes,
) -> Result<Response, DeskError> {
    let body = parse_json(&body)?;
    let rows = body
        .get("items")
        .and_then(Value::as_array)
        .ok_or_else(|| DeskError::bad_request("the body names no 'items' list"))?;
    let registry = Registry::builtin();
    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let item = WatchlistItem {
            symbol: row
                .get("symbol")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default()
                .to_string(),
            venue: row
                .get("venue")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default()
                .to_ascii_lowercase(),
            strategies: row
                .get("strategies")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default(),
        };
        proposals::validate_item(&item, &registry).map_err(DeskError::bad_request)?;
        items.push(item);
    }
    desk.set_watchlist(&items)
        .map_err(|error| DeskError::internal(error.to_string()))?;
    Ok(Response::json(json!({ "items": watchlist_items(&items) })))
}

/// The selectable rules, and how each would have done on one symbol's bars.
async fn list_strategies(State(desk): State<Arc<Desk>>, uri: Uri) -> Response {
    let registry = Registry::builtin();
    let symbol = query_value(&uri, "symbol")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let bars = symbol.as_deref().map(|symbol| archived(&desk, symbol));
    let rows = registry
        .strategies()
        .into_iter()
        .map(|strategy| {
            let mut row = json!({
                "id": strategy.id(),
                "name": strategy.name(),
                "description": strategy.description(),
                "params": strategy.params(),
            });
            if let Some(bars) = &bars {
                let result = registry_backtest(
                    strategy,
                    bars,
                    proposals::BACKTEST_CAPITAL,
                    &proposals::rule_costs(),
                );
                row["backtest"] = json!({
                    "totalReturn": result.total_return,
                    "maxDrawdown": result.max_drawdown,
                    "sharpe": result.sharpe,
                    "trades": result.trades,
                    "edgeVerdict": result.edge.as_ref().map(|edge| edge.verdict.as_str()),
                    "psr": result.edge.as_ref().map(|edge| edge.psr),
                    "periodsPerYear": result.periods_per_year,
                });
            }
            row
        })
        .collect::<Vec<Value>>();
    Response::json(json!({ "strategies": rows }))
}

/// The gauge for one symbol, in the shape `lucina-trading meter --json` prints.
async fn read_meter(State(desk): State<Arc<Desk>>, uri: Uri) -> Result<Response, DeskError> {
    let symbol = query_value(&uri, "symbol")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| DeskError::bad_request("the meter needs ?symbol="))?;
    let bars = archived(&desk, &symbol);
    let registry = Registry::builtin();
    let wanted = query_value(&uri, "strategies")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();
    let picked = registry.select(&wanted).map_err(DeskError::bad_request)?;
    let reading = proposals::meter_reading(&symbol, &bars, &picked);
    Ok(Response::json(json!({
        "symbol": reading.symbol,
        "as_of": reading.at,
        "score": reading.score,
        "label": reading.label.to_string(),
        "confidence": reading.confidence,
        "close": bars.last().map(|bar| bar.close),
        "bars_available": bars.len(),
        "strategies_consulted": picked.iter().map(|strategy| strategy.id()).collect::<Vec<_>>(),
        "costs": { "fee_bps": DEFAULT_FEE_BPS, "slippage_bps": DEFAULT_SLIPPAGE_BPS },
        "disclaimer": reading.disclaimer,
        "components": reading.components,
    })))
}

/// What every watchlist item says right now: the gauge, the rules behind it and
/// whether anything is held.
async fn signals(State(desk): State<Arc<Desk>>) -> Response {
    // Held first: a registry holds `dyn Strategy`, which cannot cross an await.
    let held = holdings(&desk).await;
    let registry = Registry::builtin();
    let mut items = Vec::new();
    for item in desk.watchlist() {
        let key = proposals::book_key(&item);
        let bars = desk.book().load_bars(&key).unwrap_or_else(|error| {
            eprintln!("warn: desk: bars for {key} could not be read: {error}");
            Vec::new()
        });
        let picked = registry.select(&item.strategies).unwrap_or_default();
        let reading = proposals::meter_reading(&item.symbol, &bars, &picked);
        let rows = picked
            .iter()
            .map(|strategy| {
                let result = registry_backtest(
                    *strategy,
                    &bars,
                    proposals::BACKTEST_CAPITAL,
                    &proposals::rule_costs(),
                );
                json!({
                    "id": strategy.id(),
                    "signal": result.last_signal,
                    "edgeVerdict": result.edge.as_ref().map(|edge| edge.verdict.as_str()),
                })
            })
            .collect::<Vec<Value>>();
        let holding = held.get(&item.symbol).copied().map(|held| {
            let check = proposals::hold_check(
                &bars,
                held.quantity,
                held.average_price,
                proposals::profile_for(&item),
            );
            json!({
                "quantity": held.quantity,
                "entryPrice": held.average_price,
                "holdCheck": check.as_ref().map(|check| json!({
                    "action": check.action,
                    "rationale": check.rationale,
                    "stop": check.stop,
                })),
            })
        });
        items.push(json!({
            "symbol": item.symbol,
            "venue": item.venue,
            "meter": {
                "score": reading.score,
                "label": reading.label.to_string(),
                "confidence": reading.confidence,
            },
            "strategies": rows,
            "holding": holding,
        }));
    }
    Response::json(json!({ "items": items }))
}

/// What the venues say the owner holds, keyed by the symbol they report it under.
async fn holdings(desk: &Desk) -> BTreeMap<String, Held> {
    let mut held = BTreeMap::new();
    for venue in desk.venues().all() {
        if let Ok(positions) = venue.positions().await {
            for position in positions {
                if position.quantity > 0.0 {
                    held.insert(
                        position.symbol.clone(),
                        Held {
                            quantity: position.quantity,
                            average_price: position.average_price,
                        },
                    );
                }
            }
        }
    }
    held
}

async fn list_proposals(State(desk): State<Arc<Desk>>, uri: Uri) -> Result<Response, DeskError> {
    let status = query_value(&uri, "status")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("all"));
    let limit = query_value(&uri, "limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(PROPOSAL_PAGE)
        .min(PROPOSAL_PAGE);
    let found = proposals::list(&desk, status.as_deref(), limit)?;
    Ok(Response::json(json!({
        "proposals": found.iter().map(proposals::proposal_json).collect::<Vec<Value>>(),
    })))
}

/// Run the proposer now. The body may ask for a protective stop beside every new
/// buy; nothing is attached unless the owner asks.
async fn refresh(State(desk): State<Arc<Desk>>, body: Bytes) -> Result<Response, DeskError> {
    let body = parse_json(&body)?;
    let options = RefreshOptions {
        with_protective_stop: body
            .get("withProtectiveStop")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    let made = proposals::refresh(&desk, Utc::now(), options).await?;
    Ok(Response::json(json!({
        "proposals": made.iter().map(proposals::proposal_json).collect::<Vec<Value>>(),
    })))
}

/// The owner's own order idea, costed and decided like any other.
async fn own_order(State(desk): State<Arc<Desk>>, body: Bytes) -> Result<Response, DeskError> {
    let body = parse_json(&body)?;
    let proposal = proposals::own_order(&desk, &body, Utc::now()).await?;
    Ok(Response::json(proposals::proposal_json(&proposal)))
}

/// Approve: re-cost at a fresh price, then hand the owner a code. Nothing sent.
async fn approve(
    State(desk): State<Arc<Desk>>,
    Path(id): Path<String>,
) -> Result<Response, DeskError> {
    let (proposal, confirm) = proposals::approve(&desk, &id, Utc::now()).await?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
        "confirm": confirm,
    })))
}

/// Confirm: spend the code and place, exactly once.
async fn confirm(
    State(desk): State<Arc<Desk>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Response, DeskError> {
    let body = parse_json(&body)?;
    let code = body
        .get("code")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| DeskError::bad_request("the body names no 'code'"))?;
    let (proposal, order) = proposals::confirm(&desk, &id, code, Utc::now()).await?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
        "order": order,
    })))
}

async fn reject(
    State(desk): State<Arc<Desk>>,
    Path(id): Path<String>,
) -> Result<Response, DeskError> {
    let proposal = proposals::reject(&desk, &id, Utc::now())?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
    })))
}

/// The two names in `/api/orders/{venue}/{orderId}`.
#[derive(serde::Deserialize)]
struct OrderPath {
    venue: String,
    #[serde(rename = "orderId")]
    order_id: String,
}

/// Pull one working order and report what the venue now says about it.
async fn cancel(
    State(desk): State<Arc<Desk>>,
    Path(path): Path<OrderPath>,
) -> Result<Response, DeskError> {
    let status = proposals::cancel(&desk, &path.venue, &path.order_id).await?;
    Ok(Response::json(
        serde_json::to_value(&status).map_err(|error| DeskError::internal(error.to_string()))?,
    ))
}

/// The recent record: orders, fills and the decisions that were refused.
async fn read_journal(State(desk): State<Arc<Desk>>, uri: Uri) -> Result<Response, DeskError> {
    let limit = query_value(&uri, "limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(JOURNAL_PAGE)
        .clamp(1, 500);
    desk.with_journal(|journal| {
        let orders = journal.load_orders()?;
        let fills = journal.load_fills()?;
        let decisions = journal.load_rejected_candidates(limit)?;
        Ok(json!({
            "orders": orders.into_iter().rev().take(limit).collect::<Vec<_>>(),
            "fills": fills.into_iter().rev().take(limit).collect::<Vec<_>>(),
            "decisions": decisions,
        }))
    })
    .map(Response::json)
    .map_err(|error| DeskError::internal(error.to_string()))
}

/// The paper engine's own record: its state, and the last cycles it thought through.
///
/// This route reads two files the engine writes beside the archive and it never
/// refuses. A state file that does not exist yet, a log that cannot be read, or a
/// half-written last line all answer `{"active": false, "state": null,
/// "recent_thoughts": []}` — a desk that answered a question about an engine that has
/// not started with a 500 would be lying about it. The files are read on a blocking
/// thread, because a twenty-megabyte thinking log is not something to read on the
/// runtime that answers every other request.
async fn paper_auto(State(desk): State<Arc<Desk>>) -> Response {
    let state_path = desk.paper_state().to_path_buf();
    let log_path = desk.paper_log().to_path_buf();
    let read = tokio::task::spawn_blocking(move || {
        let state = crate::paper_auto::load_state(Some(state_path.as_path()));
        let recent_thoughts =
            crate::paper_auto::read_recent_thoughts(Some(log_path.as_path()), THOUGHT_PAGE);
        json!({
            "active": state.is_some() || !recent_thoughts.is_empty(),
            "state": state,
            "recent_thoughts": recent_thoughts,
        })
    });
    match read.await {
        Ok(answer) => Response::json(answer),
        Err(_) => Response::json(json!({
            "active": false,
            "state": Value::Null,
            "recent_thoughts": Vec::<Value>::new(),
        })),
    }
}

// ---------------------------------------------------------------------------
// Small readings
// ---------------------------------------------------------------------------

/// The archived bars a symbol names, resolved the way the watchlist resolves them.
fn archived(desk: &Desk, symbol: &str) -> Vec<Bar> {
    let key = desk
        .watchlist()
        .iter()
        .find(|item| item.symbol.eq_ignore_ascii_case(symbol))
        .map(proposals::book_key)
        .unwrap_or_else(|| symbol.replace('-', ""));
    desk.book().load_bars(&key).unwrap_or_default()
}

/// A number a route reports, or zero when the venue gave nothing usable.
fn number(value: Option<&Value>) -> f64 {
    value
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .unwrap_or(0.0)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::desk::TOKEN_HEADER;
    use std::path::{Path, PathBuf};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use crate::commands::Paths;
    use crate::desk::{load_policy, venues, DeskConfig, LoadedPolicy};

    /// A policy the desk runs with: no live authorization, so nothing here can
    /// place an order however the routes are asked.
    const PAPER_POLICY: &str = r#"base_currency = "EUR"
experimental_capital = 1000.0
maximum_position_size = 250.0
maximum_daily_loss = 50.0
maximum_total_loss = 200.0
maximum_portfolio_exposure = 800.0
maximum_sector_exposure = 400.0
maximum_order_frequency_per_day = 20
minimum_liquidity_daily_volume = 1000.0
maximum_spread_bps = 50.0
"#;

    /// The token the test desk's file holds.
    const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn no_route_moves_money_between_accounts() {
        for (method, path) in ROUTES {
            let lowered = path.to_ascii_lowercase();
            for word in ["withdraw", "deposit", "transfer"] {
                assert!(
                    !lowered.contains(word),
                    "{method} {path} names '{word}': the desk reads and proposes, it never \
                     moves money between accounts"
                );
            }
        }
    }

    #[test]
    fn a_query_is_read_into_pairs() {
        assert_eq!(
            parse_query("symbol=BTC-EUR&strategies=sma-cross,macd-trend"),
            vec![
                ("symbol".to_string(), "BTC-EUR".to_string()),
                ("strategies".to_string(), "sma-cross,macd-trend".to_string()),
            ]
        );
        assert!(parse_query("").is_empty());
        assert!(
            parse_query("novalue").is_empty(),
            "a pair with no '=' names nothing"
        );
    }

    #[test]
    fn a_refusal_carries_a_status_and_the_contract_body() {
        let response = Response::problem(&DeskError::conflict("venue is not live"));
        assert_eq!(response.status, 409);
        let body: Value = serde_json::from_str(&response.body).expect("the body is json");
        assert_eq!(body["error"]["code"], "conflict");
        assert_eq!(body["error"]["message"], "venue is not live");
    }

    // -- a desk answering on a real socket ---------------------------------------

    /// A token file a test owns: mode `0600`, held by the user this process runs as.
    fn token_file(directory: &Path) -> PathBuf {
        let path = directory.join("desk-token");
        std::fs::write(&path, format!("{TEST_TOKEN}\n")).expect("the token writes");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                .expect("the mode applies");
        }
        path
    }

    /// A request the desk answers and then hangs up on, so the answer can be read to
    /// its end.
    fn request(method: &str, target: &str, token: Option<&str>, body: &[u8]) -> Vec<u8> {
        let mut head = format!("{method} {target} HTTP/1.1\r\nhost: 127.0.0.1\r\n");
        if let Some(token) = token {
            head.push_str(&format!("{TOKEN_HEADER}: {token}\r\n"));
        }
        if !body.is_empty() {
            head.push_str(&format!("content-length: {}\r\n", body.len()));
        }
        head.push_str("connection: close\r\n\r\n");
        let mut raw = head.into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    /// The number in an answer's status line.
    fn status_of(answer: &str) -> u16 {
        answer
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or(0)
    }

    /// An answer's body, past the blank line that ends its head.
    fn body_of(answer: &str) -> &str {
        answer
            .split_once("\r\n\r\n")
            .map(|(_, body)| body)
            .unwrap_or("")
    }

    /// The desk answering on an ephemeral loopback port over a real socket, so a
    /// test writes the bytes it wants and reads the bytes the desk answers with.
    struct Surface {
        _temp: tempfile::TempDir,
        address: std::net::SocketAddr,
    }

    impl Surface {
        async fn new() -> Surface {
            Surface::with_paper(None, None).await
        }

        /// The same desk, with the paper engine's two files named explicitly.
        async fn with_paper(paper_state: Option<PathBuf>, paper_log: Option<PathBuf>) -> Surface {
            let temp = tempfile::tempdir().expect("a temporary directory");
            let policy_path = temp.path().join("policy.toml");
            std::fs::write(&policy_path, PAPER_POLICY).expect("the policy writes");
            let config = DeskConfig {
                policy_path,
                bind: "127.0.0.1:0".to_string(),
                token_file: token_file(temp.path()),
                secrets_dir: None,
                paths: Paths {
                    mybook: Some(temp.path().join("mybook")),
                    journal: Some(temp.path().join("journal.db")),
                },
                paper_state,
                paper_log,
                allow_non_loopback: false,
                json: false,
            };
            let LoadedPolicy { policy, .. } =
                load_policy(&config.policy_path).expect("the policy parses");
            let venues = venues::build_mocked(
                &policy,
                None,
                None,
                None,
                ("http://127.0.0.1:9", "http://127.0.0.1:9"),
            )
            .expect("the venues build");
            let desk = Desk::new_mocked(&config, venues).expect("the desk builds");
            let listener = TcpListener::bind(desk.bind_addr())
                .await
                .expect("the port binds");
            let address = listener.local_addr().expect("the address reads back");
            tokio::spawn(async move { axum::serve(listener, router(Arc::new(desk))).await });
            Surface {
                _temp: temp,
                address,
            }
        }

        /// One conversation over a real socket.
        async fn ask(&self, request: &[u8]) -> String {
            let mut socket = TcpStream::connect(self.address)
                .await
                .expect("the desk answers");
            socket.write_all(request).await.expect("the request writes");
            socket.flush().await.expect("the request flushes");
            let mut answered = Vec::new();
            socket
                .read_to_end(&mut answered)
                .await
                .expect("the answer reads");
            String::from_utf8_lossy(&answered).into_owned()
        }
    }

    #[tokio::test]
    async fn a_body_that_arrives_after_the_head_is_still_read() {
        let surface = Surface::new().await;
        let body =
            br#"{"items":[{"symbol":"BTC-EUR","venue":"bitvavo","strategies":["sma-cross"]}]}"#
                .to_vec();
        let mut socket = TcpStream::connect(surface.address)
            .await
            .expect("the desk answers");
        // The head first, flushed on its own, with `Content-Length` last of all the
        // headers: a reader that takes the length from the first header line holding
        // a colon reads `host`, finds no length, and drops this body.
        socket
            .write_all(
                format!(
                    "PUT /api/watchlist HTTP/1.1\r\nhost: 127.0.0.1\r\n\
                     x-lucina-plugin-token: {TEST_TOKEN}\r\n\
                     content-type: application/json\r\n\
                     content-length: {}\r\n\
                     connection: close\r\n\r\n",
                    body.len()
                )
                .as_bytes(),
            )
            .await
            .expect("the head writes");
        socket.flush().await.expect("the head flushes");
        // The body, in a write of its own, after the head has been answered.
        socket.write_all(&body).await.expect("the body writes");
        let mut answered = Vec::new();
        socket
            .read_to_end(&mut answered)
            .await
            .expect("the answer reads");
        let answer = String::from_utf8_lossy(&answered).into_owned();
        assert_eq!(
            status_of(&answer),
            200,
            "the body was read, and the list came back: {answer}"
        );
        let written: Value = serde_json::from_str(body_of(&answer)).expect("the body is json");
        assert_eq!(written["items"][0]["symbol"], "BTC-EUR");
        assert_eq!(written["items"][0]["venue"], "bitvavo");
        assert_eq!(written["items"][0]["strategies"][0], "sma-cross");
    }

    #[tokio::test]
    async fn every_route_but_the_manifest_and_health_demands_the_token() {
        let surface = Surface::new().await;
        for target in [
            "/api/overview",
            "/api/watchlist",
            "/api/proposals",
            "/api/journal",
            "/api/paper-auto",
            "/ui",
        ] {
            let refused = surface.ask(&request("GET", target, None, b"")).await;
            assert_eq!(
                status_of(&refused),
                401,
                "{target} was refused with the wrong answer: {refused}"
            );
            assert!(
                refused.starts_with("HTTP/1.1 401 Unauthorized"),
                "the status line names the refusal: {refused}"
            );
            let body: Value = serde_json::from_str(body_of(&refused)).expect("the body is json");
            assert_eq!(body["error"]["code"], "unauthorized");
        }
        for target in ["/plugin.json", "/health"] {
            let open = surface.ask(&request("GET", target, None, b"")).await;
            assert_eq!(status_of(&open), 200, "{target} is open: {open}");
        }
        // A token that is not the owner's is no token at all.
        let wrong = surface
            .ask(&request(
                "GET",
                "/api/overview",
                Some("00000000000000000000000000000000"),
                b"",
            ))
            .await;
        assert_eq!(status_of(&wrong), 401);
        // The header is found whatever case it arrived in.
        let mixed = format!(
            "GET /api/overview HTTP/1.1\r\nhost: 127.0.0.1\r\n\
             X-Lucina-Plugin-Token: {TEST_TOKEN}\r\nconnection: close\r\n\r\n"
        )
        .into_bytes();
        let mixed = surface.ask(&mixed).await;
        assert_eq!(
            status_of(&mixed),
            200,
            "the header is found whatever case it arrived in: {mixed}"
        );
    }

    #[tokio::test]
    async fn an_unknown_path_is_a_404_and_a_known_path_with_the_wrong_method_a_405() {
        let surface = Surface::new().await;
        let unknown = surface
            .ask(&request("GET", "/api/nothing", Some(TEST_TOKEN), b""))
            .await;
        assert_eq!(status_of(&unknown), 404, "{unknown}");
        let unknown: Value = serde_json::from_str(body_of(&unknown)).expect("the body is json");
        assert_eq!(unknown["error"]["code"], "not_found");

        let wrong = surface
            .ask(&request("DELETE", "/api/watchlist", Some(TEST_TOKEN), b""))
            .await;
        assert_eq!(status_of(&wrong), 405, "{wrong}");
        let wrong: Value = serde_json::from_str(body_of(&wrong)).expect("the body is json");
        assert_eq!(wrong["error"]["code"], "method_not_allowed");
        let message = wrong["error"]["message"].as_str().expect("the message");
        assert!(
            message.contains("GET") && message.contains("PUT"),
            "the refusal names what the path serves: {message}"
        );
    }

    #[tokio::test]
    async fn the_answer_declares_its_length_and_gives_no_other_origin_a_say() {
        let surface = Surface::new().await;
        let answer = surface.ask(&request("GET", "/health", None, b"")).await;
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        let (head, body) = answer.split_once("\r\n\r\n").expect("the head ends");
        let lowered = head.to_ascii_lowercase();
        assert!(
            lowered.contains(&format!("content-length: {}", body.len())),
            "the length is declared: {lowered}"
        );
        assert!(
            lowered.contains("connection: close"),
            "the desk hangs up on the connection: {lowered}"
        );
        assert!(
            !lowered.contains("access-control-"),
            "the desk sends no CORS header at all: {lowered}"
        );
        let json: Value = serde_json::from_str(body).expect("the body is json");
        assert_eq!(json["status"], "ok");
    }

    #[tokio::test]
    async fn a_body_over_the_cap_is_refused() {
        let surface = Surface::new().await;
        let body = vec![b'x'; MAX_REQUEST_BYTES + 1024];
        let refused = surface
            .ask(&request("PUT", "/api/watchlist", Some(TEST_TOKEN), &body))
            .await;
        assert_eq!(
            status_of(&refused),
            413,
            "a body over the cap is refused: {refused}"
        );
        let json: Value = serde_json::from_str(body_of(&refused))
            .unwrap_or_else(|error| panic!("the refusal was not json ({error}): {refused}"));
        assert_eq!(json["error"]["code"], "payload_too_large");
        assert!(
            refused.contains("content-type: application/json"),
            "the refusal declares json: {refused}"
        );
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("65536")),
            "the refusal names the cap: {refused}"
        );
    }

    #[tokio::test]
    async fn the_page_is_one_file_with_no_other_assets() {
        let surface = Surface::new().await;
        for target in ["/ui", "/ui/"] {
            let answered = surface
                .ask(&request("GET", target, Some(TEST_TOKEN), b""))
                .await;
            assert_eq!(status_of(&answered), 200, "{target} answers the page");
            assert!(
                answered
                    .to_ascii_lowercase()
                    .contains("content-type: text/html"),
                "{target} answers the page as html"
            );
        }
        let asset = surface
            .ask(&request("GET", "/ui/desk.css", Some(TEST_TOKEN), b""))
            .await;
        assert_eq!(status_of(&asset), 404, "{asset}");
    }

    #[tokio::test]
    async fn an_order_path_needs_both_a_venue_and_an_id() {
        let surface = Surface::new().await;
        let both = surface
            .ask(&request(
                "DELETE",
                "/api/orders/bitvavo/abc-123",
                Some(TEST_TOKEN),
                b"",
            ))
            .await;
        assert_ne!(status_of(&both), 404, "the route is reached: {both}");
        let one = surface
            .ask(&request(
                "DELETE",
                "/api/orders/bitvavo",
                Some(TEST_TOKEN),
                b"",
            ))
            .await;
        assert_eq!(status_of(&one), 404, "{one}");
        let three = surface
            .ask(&request(
                "DELETE",
                "/api/orders/bitvavo/abc/def",
                Some(TEST_TOKEN),
                b"",
            ))
            .await;
        assert_eq!(status_of(&three), 404, "{three}");
    }

    // -- the read-only paper engine -------------------------------------------

    #[tokio::test]
    async fn the_paper_route_needs_a_token_and_never_errors_when_no_engine_ran() {
        let surface = Surface::new().await;
        let refused = surface
            .ask(&request("GET", "/api/paper-auto", None, b""))
            .await;
        assert_eq!(
            status_of(&refused),
            401,
            "the route sits behind the token middleware: {refused}"
        );
        let refused: Value = serde_json::from_str(body_of(&refused)).expect("the body is json");
        assert_eq!(refused["error"]["code"], "unauthorized");

        let answered = surface
            .ask(&request("GET", "/api/paper-auto", Some(TEST_TOKEN), b""))
            .await;
        assert_eq!(
            status_of(&answered),
            200,
            "a desk whose engine has not run is idle, not broken: {answered}"
        );
        let idle: Value = serde_json::from_str(body_of(&answered)).expect("the body is json");
        assert_eq!(idle["active"], false);
        assert!(idle["state"].is_null(), "no state file means no state: {answered}");
        assert_eq!(
            idle["recent_thoughts"].as_array().expect("a list").len(),
            0,
            "no thinking log means no thoughts: {answered}"
        );
    }

    #[tokio::test]
    async fn the_paper_route_reports_a_bankroll_and_the_last_thoughts() {
        let temp = tempfile::tempdir().expect("a temporary directory");
        let state_path = temp.path().join("paper-auto-state.json");
        let log_path = temp.path().join("logs").join("paper-thinking.jsonl");
        let now = Utc::now();

        let mut state = crate::paper_auto::PaperAutoState::fresh(
            1_000.0,
            crate::paper_auto::DEFAULT_FEE_BPS,
            crate::paper_auto::DEFAULT_SLIPPAGE_BPS,
            crate::paper_auto::DEFAULT_EXPLORATION_TEMP,
            now,
        );
        state.cycles = 3;
        state.cash_eur = 900.0;
        state.trades_count = 2;
        let thought = crate::paper_auto::ThoughtEntry {
            cycle: 3,
            at: now,
            paper_only: true,
            equity_eur: 900.0,
            cash_eur: 900.0,
            total_realised_pnl_eur: 0.0,
            thinking: vec!["paper money only, no order path".to_string()],
            markets: Vec::new(),
        };
        state.last_thought = Some(thought.clone());
        crate::paper_auto::save_state(&state, &state_path).expect("the state writes");
        crate::paper_auto::append_thought(&thought, &log_path).expect("the thinking appends");

        let surface = Surface::with_paper(Some(state_path), Some(log_path)).await;
        let answered = surface
            .ask(&request("GET", "/api/paper-auto", Some(TEST_TOKEN), b""))
            .await;
        assert_eq!(status_of(&answered), 200, "{answered}");
        let body: Value = serde_json::from_str(body_of(&answered)).expect("the body is json");
        assert_eq!(body["active"], true);
        assert_eq!(body["state"]["cycles"], 3);
        assert_eq!(body["state"]["cash_eur"], 900.0);
        assert_eq!(body["state"]["paper_only"], true);
        assert_eq!(
            body["state"]["strategy_weights"]
                .as_object()
                .expect("the sleeve is a map")
                .len(),
            crate::paper_auto::DEFAULT_PAPER_STRATEGIES.len()
        );
        let thoughts = body["recent_thoughts"].as_array().expect("a list");
        assert_eq!(thoughts.len(), 1);
        assert_eq!(thoughts[0]["cycle"], 3);
        assert_eq!(thoughts[0]["paper_only"], true);
        assert_eq!(thoughts[0]["thinking"][0], "paper money only, no order path");
    }
}
