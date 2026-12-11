//! The desk's HTTP surface: one request in, one framed answer out.
//!
//! The desk speaks HTTP/1.1 with `Connection: close` over raw tokio sockets, the
//! same shape `serve` uses, so the service adds no web framework to the build.
//! Every route but the plugin manifest and the health check demands the token the
//! operator's file holds, compared in constant time, and every refusal is
//! `{"error":{"code","message"}}`.
//!
//! Nothing here invents a route that moves money between an account and
//! somewhere else. [`ROUTES`] is the whole surface, and the test at the bottom of
//! this file reads it for the words that would name such a thing.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use lucina_trading_core::Bar;
use lucina_trading_storage::WatchlistItem;
use lucina_trading_strategy::registry::backtest as registry_backtest;
use lucina_trading_strategy::{Registry, DEFAULT_FEE_BPS, DEFAULT_SLIPPAGE_BPS};

use crate::desk::proposals::{self, Held, RefreshOptions, PROPOSAL_PAGE};
use crate::desk::{
    plugin_manifest, Desk, DeskError, DESK_PAGE, MAX_REQUEST_BYTES, REQUEST_TIMEOUT, TOKEN_HEADER,
};

/// Every route the desk answers, as (method, path), with parameters in braces.
///
/// The table is the surface: a request for a path that is not here is a 404, and a
/// request for a path that is here under another method is a 405. The test at the
/// bottom of this file reads it for the words that would name a route moving money
/// between accounts.
pub const ROUTES: [(&str, &str); 18] = [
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
];

/// The two routes that answer without a token, so a host can find the desk and
/// see that it is up before the owner's page holds one.
const OPEN_ROUTES: [&str; 2] = ["/plugin.json", "/health"];

/// The most journal rows one read answers.
const JOURNAL_PAGE: usize = 50;

// ---------------------------------------------------------------------------
// The request and the answer
// ---------------------------------------------------------------------------

/// One request: the request line, the headers and the body together.
struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn parse(raw: &[u8]) -> Result<Self> {
        let end = header_end(raw).unwrap_or(raw.len());
        let head = String::from_utf8_lossy(&raw[..end]).into_owned();
        let mut lines = head.lines();
        let request_line = lines
            .next()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .ok_or_else(|| anyhow!("empty request"))?;
        let mut words = request_line.split_whitespace();
        let method = words.next().unwrap_or_default().to_ascii_uppercase();
        let target = words
            .next()
            .ok_or_else(|| anyhow!("the request line names no target"))?;
        let (path, query) = match target.split_once('?') {
            Some((path, query)) => (path.to_string(), parse_query(query)),
            None => (target.to_string(), Vec::new()),
        };
        let headers = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
            .collect();
        Ok(Self {
            method,
            path,
            query,
            headers,
            body: raw[end..].to_vec(),
        })
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    fn query_value(&self, key: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    /// The body as JSON. An absent body is `null`, which the routes that take one
    /// read as "nothing asked for".
    fn json(&self) -> Result<Value, DeskError> {
        if self.body.is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_slice(&self.body)
            .map_err(|error| DeskError::bad_request(format!("the body is not JSON: {error}")))
    }
}

/// The offset just past the header block, when the block has been read whole.
fn header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|at| at + 4)
}

/// The `Content-Length` a request announced, when it announced one.
fn content_length(head: &str) -> Option<usize> {
    head.lines()
        .find_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
}

fn parse_query(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect()
}

/// A framed answer.
struct Response {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    body: String,
}

impl Response {
    fn json(value: Value) -> Self {
        Self::answer(value, 200, "OK", "application/json")
    }

    fn html(body: &str) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            body: body.to_string(),
        }
    }

    /// The contract's refusal: a status, and `{"error":{"code","message"}}`.
    fn problem(error: &DeskError) -> Self {
        Self::answer(
            error.value(),
            error.status,
            error.reason(),
            "application/json",
        )
    }

    fn answer(value: Value, status: u16, reason: &'static str, content_type: &'static str) -> Self {
        Self {
            status,
            reason,
            content_type,
            body: serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string()),
        }
    }

    /// HTTP/1.1 with `Connection: close`, and no CORS header at all: the desk
    /// answers the host that holds its token and gives no other origin a say.
    fn frame(&self) -> Vec<u8> {
        let head = format!(
            "HTTP/1.1 {} {}\r\ncontent-type: {}\r\ncontent-length: {}\r\ncache-control: \
             no-store\r\nconnection: close\r\n\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len(),
        );
        let mut framed = head.into_bytes();
        framed.extend_from_slice(self.body.as_bytes());
        framed
    }
}

// ---------------------------------------------------------------------------
// Serving
// ---------------------------------------------------------------------------

/// Accept and answer until the listener stops.
pub async fn serve_http(listener: TcpListener, desk: Arc<Desk>) -> Result<()> {
    loop {
        let (socket, _) = listener
            .accept()
            .await
            .context("the desk listener stopped")?;
        let desk = Arc::clone(&desk);
        tokio::spawn(async move {
            if let Err(error) = answer(socket, desk).await {
                eprintln!("warn: desk: {error}");
            }
        });
    }
}

/// Read one request, answer it, close.
async fn answer(mut socket: TcpStream, desk: Arc<Desk>) -> Result<()> {
    let raw = tokio::time::timeout(REQUEST_TIMEOUT, read_request(&mut socket))
        .await
        .map_err(|_| anyhow!("the client never sent a request"))??;
    let request = Request::parse(&raw).context("malformed request")?;
    let response = match route(&desk, &request).await {
        Ok(response) => response,
        Err(error) => Response::problem(&error),
    };
    socket
        .write_all(&response.frame())
        .await
        .context("the answer could not be written")?;
    socket
        .shutdown()
        .await
        .context("the connection could not be closed")
}

/// Read the header block and then the body it announced, capped so one client
/// cannot grow the process without bound.
async fn read_request(socket: &mut TcpStream) -> Result<Vec<u8>> {
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 1024];
    while header_end(&buffer).is_none() {
        let read = socket
            .read(&mut chunk)
            .await
            .context("the client hung up")?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.len() >= MAX_REQUEST_BYTES {
            return Err(anyhow!(
                "a request larger than {MAX_REQUEST_BYTES} bytes is refused"
            ));
        }
    }
    let end = header_end(&buffer).unwrap_or(buffer.len());
    let announced = content_length(&String::from_utf8_lossy(&buffer[..end])).unwrap_or(0);
    while buffer.len() < end.saturating_add(announced) {
        let read = socket
            .read(&mut chunk)
            .await
            .context("the client hung up mid-body")?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if buffer.len() >= MAX_REQUEST_BYTES {
            return Err(anyhow!(
                "a request larger than {MAX_REQUEST_BYTES} bytes is refused"
            ));
        }
    }
    Ok(buffer)
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

/// Route one request. The token is checked here, once, for every route that is
/// not in [`OPEN_ROUTES`].
async fn route(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    if !OPEN_ROUTES.contains(&request.path.as_str())
        && !desk
            .token()
            .accepts(request.header(TOKEN_HEADER).unwrap_or(""))
    {
        return Err(DeskError::new(
            401,
            "unauthorized",
            format!(
                "this route needs the {} header holding the token the operator's token file \
                 carries",
                TOKEN_HEADER.to_ascii_uppercase()
            ),
        ));
    }

    if request.method == "POST" {
        if let Some(id) = proposal_action(&request.path, "approve") {
            return approve(desk, id).await;
        }
        if let Some(id) = proposal_action(&request.path, "confirm") {
            return confirm(desk, request, id).await;
        }
        if let Some(id) = proposal_action(&request.path, "reject") {
            return reject(desk, id);
        }
    }
    if request.method == "DELETE" {
        if let Some((venue, order_id)) = order_path(&request.path) {
            return cancel(desk, venue, order_id).await;
        }
    }

    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/plugin.json") => Ok(Response::json(plugin_manifest())),
        ("GET", "/health") => Ok(Response::json(json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
        }))),
        ("GET", "/ui") | ("GET", "/ui/") => Ok(Response::html(DESK_PAGE)),
        ("GET", path) if path.starts_with("/ui/") => Err(DeskError::not_found(
            "the desk page is one self-contained file, so it has no other assets",
        )),
        ("GET", "/api/overview") => Ok(overview(desk, Utc::now()).await),
        ("GET", "/api/watchlist") => Ok(watchlist(desk)),
        ("PUT", "/api/watchlist") => Ok(replace_watchlist(desk, request)?),
        ("GET", "/api/strategies") => Ok(list_strategies(desk, request)),
        ("GET", "/api/meter") => Ok(read_meter(desk, request)?),
        ("GET", "/api/signals") => Ok(signals(desk).await),
        ("GET", "/api/proposals") => Ok(list_proposals(desk, request)?),
        ("POST", "/api/proposals/refresh") => refresh(desk, request).await,
        ("POST", "/api/proposals") => own_order(desk, request).await,
        ("GET", "/api/journal") => Ok(read_journal(desk, request)?),
        _ => {
            if route_exists(&request.path) {
                Err(DeskError::new(
                    405,
                    "method_not_allowed",
                    format!(
                        "the desk does not answer {} on {}; that path is served by another method",
                        request.method, request.path
                    ),
                ))
            } else {
                Err(DeskError::not_found(format!(
                    "no route: {} {}",
                    request.method, request.path
                )))
            }
        }
    }
}

/// Whether the table holds this path under some method, so a request that names a
/// real path with the wrong method is a 405 rather than a 404.
fn route_exists(path: &str) -> bool {
    ROUTES.iter().any(|(_, known)| shape_matches(known, path))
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

/// The proposal id in `/api/proposals/{id}/{action}`, when the path is one.
fn proposal_action<'a>(path: &'a str, action: &str) -> Option<&'a str> {
    let rest = path.strip_prefix("/api/proposals/")?;
    let (id, tail) = rest.split_once('/')?;
    if tail == action && !id.is_empty() && !id.contains('/') {
        Some(id)
    } else {
        None
    }
}

/// The venue and order id in `/api/orders/{venue}/{orderId}`, when the path is one.
fn order_path<'a>(path: &'a str) -> Option<(&'a str, &'a str)> {
    let rest = path.strip_prefix("/api/orders/")?;
    let (venue, order_id) = rest.split_once('/')?;
    if venue.is_empty() || order_id.is_empty() || order_id.contains('/') {
        None
    } else {
        Some((venue, order_id))
    }
}

// ---------------------------------------------------------------------------
// The routes
// ---------------------------------------------------------------------------

/// What the desk sees: the venues, what they hold, and the limits it enforces.
async fn overview(desk: &Desk, now: DateTime<Utc>) -> Response {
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

fn watchlist(desk: &Desk) -> Response {
    Response::json(json!({ "items": watchlist_items(&desk.watchlist()) }))
}

/// Replace the watchlist. Every row is validated before one is written, so a list
/// the desk cannot propose on never reaches the journal.
fn replace_watchlist(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let body = request.json()?;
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
fn list_strategies(desk: &Desk, request: &Request) -> Response {
    let registry = Registry::builtin();
    let symbol = request
        .query_value("symbol")
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let bars = symbol.map(|symbol| archived(desk, symbol));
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
fn read_meter(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let symbol = request
        .query_value("symbol")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| DeskError::bad_request("the meter needs ?symbol="))?
        .to_string();
    let bars = archived(desk, &symbol);
    let registry = Registry::builtin();
    let wanted = request
        .query_value("strategies")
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
async fn signals(desk: &Desk) -> Response {
    // Held first: a registry holds `dyn Strategy`, which cannot cross an await.
    let held = holdings(desk).await;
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

fn list_proposals(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let status = request
        .query_value("status")
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("all"));
    let limit = request
        .query_value("limit")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(PROPOSAL_PAGE)
        .min(PROPOSAL_PAGE);
    let found = proposals::list(desk, status, limit)?;
    Ok(Response::json(json!({
        "proposals": found.iter().map(proposals::proposal_json).collect::<Vec<Value>>(),
    })))
}

/// Run the proposer now. The body may ask for a protective stop beside every new
/// buy; nothing is attached unless the owner asks.
async fn refresh(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let body = request.json()?;
    let options = RefreshOptions {
        with_protective_stop: body
            .get("withProtectiveStop")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    let made = proposals::refresh(desk, Utc::now(), options).await?;
    Ok(Response::json(json!({
        "proposals": made.iter().map(proposals::proposal_json).collect::<Vec<Value>>(),
    })))
}

/// The owner's own order idea, costed and decided like any other.
async fn own_order(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let body = request.json()?;
    let proposal = proposals::own_order(desk, &body, Utc::now()).await?;
    Ok(Response::json(proposals::proposal_json(&proposal)))
}

/// Approve: re-cost at a fresh price, then hand the owner a code. Nothing sent.
async fn approve(desk: &Desk, id: &str) -> Result<Response, DeskError> {
    let (proposal, confirm) = proposals::approve(desk, id, Utc::now()).await?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
        "confirm": confirm,
    })))
}

/// Confirm: spend the code and place, exactly once.
async fn confirm(desk: &Desk, request: &Request, id: &str) -> Result<Response, DeskError> {
    let body = request.json()?;
    let code = body
        .get("code")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| DeskError::bad_request("the body names no 'code'"))?;
    let (proposal, order) = proposals::confirm(desk, id, code, Utc::now()).await?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
        "order": order,
    })))
}

fn reject(desk: &Desk, id: &str) -> Result<Response, DeskError> {
    let proposal = proposals::reject(desk, id, Utc::now())?;
    Ok(Response::json(json!({
        "proposal": proposals::proposal_json(&proposal),
    })))
}

/// Pull one working order and report what the venue now says about it.
async fn cancel(desk: &Desk, venue: &str, order_id: &str) -> Result<Response, DeskError> {
    let status = proposals::cancel(desk, venue, order_id).await?;
    Ok(Response::json(
        serde_json::to_value(&status).map_err(|error| DeskError::internal(error.to_string()))?,
    ))
}

/// The recent record: orders, fills and the decisions that were refused.
fn read_journal(desk: &Desk, request: &Request) -> Result<Response, DeskError> {
    let limit = request
        .query_value("limit")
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
    fn a_request_is_read_with_its_headers_and_its_body() {
        let body = b"{\"code\":\"123456\"}";
        let mut raw = format!(
            "POST /api/proposals/prop-1/confirm HTTP/1.1\r\nhost: 127.0.0.1:18768\r\n\
             x-lucina-plugin-token: the-token\r\ncontent-length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);
        let request = Request::parse(&raw).expect("the request parses");
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/api/proposals/prop-1/confirm");
        assert_eq!(
            request.header(TOKEN_HEADER),
            Some("the-token"),
            "the header is found whatever case it arrived in"
        );
        assert_eq!(request.body, body);
        assert_eq!(
            proposal_action(&request.path, "confirm"),
            Some("prop-1"),
            "the id is read out of the path"
        );
        assert_eq!(proposal_action(&request.path, "approve"), None);
    }

    #[test]
    fn a_query_is_read_into_pairs() {
        let raw = b"GET /api/meter?symbol=BTC-EUR&strategies=sma-cross,macd-trend HTTP/1.1\r\n\r\n";
        let request = Request::parse(raw).expect("the request parses");
        assert_eq!(request.query_value("symbol"), Some("BTC-EUR"));
        assert_eq!(
            request.query_value("strategies"),
            Some("sma-cross,macd-trend")
        );
        assert_eq!(request.query_value("nope"), None);
    }

    #[test]
    fn an_order_path_needs_both_a_venue_and_an_id() {
        assert_eq!(
            order_path("/api/orders/bitvavo/abc-123"),
            Some(("bitvavo", "abc-123"))
        );
        assert_eq!(order_path("/api/orders/bitvavo"), None);
        assert_eq!(order_path("/api/orders/bitvavo/abc/def"), None);
        assert_eq!(order_path("/api/proposals/abc"), None);
    }

    #[test]
    fn the_answer_declares_its_length_and_gives_no_other_origin_a_say() {
        let response = Response::json(json!({ "status": "ok" }));
        let framed = String::from_utf8(response.frame()).expect("the frame is utf-8");
        assert!(framed.starts_with("HTTP/1.1 200 OK\r\n"));
        let lowered = framed.to_ascii_lowercase();
        assert!(lowered.contains(&format!("content-length: {}", response.body.len())));
        assert!(lowered.contains("connection: close"));
        assert!(
            !lowered.contains("access-control-"),
            "the desk sends no CORS header at all"
        );
        assert!(framed.ends_with(&response.body));
    }

    #[test]
    fn a_refusal_carries_a_status_and_the_contract_body() {
        let response = Response::problem(&DeskError::conflict("venue is not live"));
        assert_eq!(response.status, 409);
        assert_eq!(response.reason, "Conflict");
        let body: Value = serde_json::from_str(&response.body).expect("the body is json");
        assert_eq!(body["error"]["code"], "conflict");
        assert_eq!(body["error"]["message"], "venue is not live");
    }
}
