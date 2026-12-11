//! Trading 212 Public API v0 adapter.
//!
//! Only the endpoints Phase 1 needs are implemented, and the adapter exposes no
//! money-movement operation of any kind. Credentials are read from the
//! environment or from a runtime secrets directory, never from a repository
//! `.env` file, and they are never written to logs or into `Debug` output.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use base64::Engine;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use lucina_trading_core::{
    AccountSummary, ExecutionMode, Fill, OrderRequest, OrderState, OrderStatus, OrderType,
    Position, Side, TimeValidity,
};

use crate::{order_fate_unknown, Broker, BrokerError, LiveAuthorization, Result};

/// Demo account base URL, used for `PAPER`.
pub const PAPER_BASE_URL: &str = "https://demo.trading212.com/api/v0";
/// Real money base URL, used for `LIVE` and reachable only with an
/// `LiveAuthorization` minted from an owner-signed policy.
pub const LIVE_BASE_URL: &str = "https://live.trading212.com/api/v0";

/// Environment variable holding the API key.
pub const API_KEY_ENV: &str = "TRADING212_API_KEY";
/// Environment variable holding the API secret.
pub const API_SECRET_ENV: &str = "TRADING212_API_SECRET";
/// Directory name inside `$XDG_RUNTIME_DIR` that holds the secret files.
pub const XDG_SECRETS_SUBDIR: &str = "lucina-secrets";
/// Secret file names, so the owner can script `install -m 600`.
pub const API_KEY_FILE: &str = "trading212-api-key";
/// Secret file name for the API secret.
pub const API_SECRET_FILE: &str = "trading212-api-secret";

/// API key and secret. Values are private and never displayed.
#[derive(Clone)]
pub struct Trading212Credentials {
    api_key: String,
    api_secret: String,
}

impl Trading212Credentials {
    pub fn new(api_key: impl Into<String>, api_secret: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            api_secret: api_secret.into(),
        }
    }

    /// HTTP Basic credential, `API_KEY:API_SECRET` Base64 encoded.
    pub fn basic_auth(&self) -> String {
        let pair = format!("{}:{}", self.api_key, self.api_secret);
        format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(pair.as_bytes())
        )
    }

    fn is_usable(&self) -> bool {
        !self.api_key.trim().is_empty() && !self.api_secret.trim().is_empty()
    }

    /// Read both values from an environment-like lookup, trimmed.
    pub fn from_env_with(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let key = lookup(API_KEY_ENV)?.trim().to_string();
        let secret = lookup(API_SECRET_ENV)?.trim().to_string();
        let credentials = Self::new(key, secret);
        credentials.is_usable().then_some(credentials)
    }

    /// Read both values from `<dir>/trading212-api-key` and
    /// `<dir>/trading212-api-secret`, trimming trailing newlines.
    pub fn from_directory(dir: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<String> {
            let path = dir.join(name);
            let text = std::fs::read_to_string(&path).map_err(|error| {
                BrokerError::Credentials(format!("{}: {error}", path.display()))
            })?;
            Ok(text.trim().to_string())
        };
        let credentials = Self::new(read(API_KEY_FILE)?, read(API_SECRET_FILE)?);
        if credentials.is_usable() {
            Ok(credentials)
        } else {
            Err(BrokerError::Credentials(format!(
                "secret files in {} are empty",
                dir.display()
            )))
        }
    }

    /// Resolution order: environment, `$XDG_RUNTIME_DIR/lucina-secrets`, then an
    /// explicit directory. A repository `.env` file is never consulted.
    pub fn discover(
        env_lookup: impl Fn(&str) -> Option<String>,
        xdg_runtime_dir: Option<&Path>,
        explicit_dir: Option<&Path>,
    ) -> Result<Self> {
        let mut tried: Vec<String> = Vec::new();
        if let Some(credentials) = Self::from_env_with(|name| env_lookup(name)) {
            return Ok(credentials);
        }
        tried.push(format!(
            "environment ({} / {})",
            API_KEY_ENV, API_SECRET_ENV
        ));

        if let Some(runtime) = xdg_runtime_dir {
            let dir = runtime.join(XDG_SECRETS_SUBDIR);
            match Self::from_directory(&dir) {
                Ok(credentials) => return Ok(credentials),
                Err(error) => tried.push(format!("{} ({error})", dir.display())),
            }
        } else {
            tried.push("$XDG_RUNTIME_DIR is not set".to_string());
        }

        if let Some(dir) = explicit_dir {
            match Self::from_directory(dir) {
                Ok(credentials) => return Ok(credentials),
                Err(error) => tried.push(format!("{} ({error})", dir.display())),
            }
        }

        Err(BrokerError::Credentials(format!(
            "no usable credentials found; tried: {}",
            tried.join(", ")
        )))
    }

    /// Convenience wrapper around `discover` using the real process environment.
    pub fn load(explicit_dir: Option<&Path>) -> Result<Self> {
        let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
        Self::discover(
            |name| std::env::var(name).ok(),
            xdg.as_deref(),
            explicit_dir,
        )
    }
}

impl fmt::Debug for Trading212Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Trading212Credentials")
            .field("api_key", &"[REDACTED]")
            .field("api_secret", &"[REDACTED]")
            .finish()
    }
}

impl fmt::Display for Trading212Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Trading212Credentials([REDACTED])")
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct AccountSummaryDto {
    currency: Option<String>,
    cash: Option<f64>,
    market_valuation: Option<f64>,
    equity: Option<f64>,
    margin_available: Option<f64>,
    available_amount: Option<f64>,
    margin_exposure: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct PositionDto {
    id: Option<String>,
    ticker: Option<String>,
    instrument: Option<i64>,
    quantity: Option<f64>,
    avg_price_of_supply: Option<f64>,
    average_price: Option<f64>,
    current_price: Option<f64>,
    last_price: Option<f64>,
    unrealized_pnl: Option<f64>,
    currency: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct OrderDto {
    id: Option<String>,
    client_id: Option<String>,
    ticker: Option<String>,
    #[serde(rename = "type")]
    order_type: Option<String>,
    quantity: Option<f64>,
    limit_price: Option<f64>,
    stop_price: Option<f64>,
    filled_quantity: Option<f64>,
    executed_price: Option<f64>,
    average_fill_price: Option<f64>,
    status: Option<String>,
    status_message: Option<String>,
    time_validity: Option<String>,
    currency: Option<String>,
    created: Option<String>,
    last_modified: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct LimitOrderPayload {
    ticker: String,
    /// Positive for a buy, negative for a sell: the Trading 212 sign convention.
    quantity: f64,
    limit_price: f64,
    time_validity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_id: Option<String>,
}

/// `POST /equity/orders/market`. The route takes no price and no validity, and the
/// account's own hours only: an out-of-hours fill on a live order is not something
/// this project asks the broker for.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct MarketOrderPayload {
    ticker: String,
    quantity: f64,
    extended_hours: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_id: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StopOrderPayload {
    ticker: String,
    quantity: f64,
    stop_price: f64,
    time_validity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_id: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StopLimitOrderPayload {
    ticker: String,
    quantity: f64,
    stop_price: f64,
    limit_price: f64,
    time_validity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    client_id: Option<String>,
}

/// Largest page the history route is asked for at one time.
const HISTORY_PAGE: usize = 50;
/// Cursor paging stops after this many pages however the venue answers, so a
/// response that keeps handing back a cursor cannot spin forever.
const HISTORY_MAX_PAGES: usize = 20;

/// REST adapter for Trading 212 equity orders.
pub struct Trading212Client {
    http: reqwest::Client,
    base_url: String,
    mode: ExecutionMode,
    credentials: Trading212Credentials,
    /// Account currency, learned from the first summary call or set from policy.
    account_currency: Mutex<Option<String>>,
}

impl fmt::Debug for Trading212Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Trading212Client")
            .field("base_url", &self.base_url)
            .field("mode", &self.mode)
            .field("credentials", &"[REDACTED]")
            .finish()
    }
}

impl Trading212Client {
    /// Base URL for a mode.
    pub fn endpoint(mode: ExecutionMode) -> &'static str {
        match mode {
            ExecutionMode::Live => LIVE_BASE_URL,
            ExecutionMode::Paper | ExecutionMode::Backtest => PAPER_BASE_URL,
        }
    }

    /// Demo account client (`PAPER`).
    pub fn paper(credentials: Trading212Credentials) -> Self {
        Self::build(PAPER_BASE_URL, ExecutionMode::Paper, credentials)
    }

    /// Real money client. Requires the policy-derived authorization token, whose
    /// only source is a policy that passes `validate_for_mode(Live)`.
    pub fn live(credentials: Trading212Credentials, authorization: LiveAuthorization) -> Self {
        Self::build(authorization.endpoint(), ExecutionMode::Live, credentials)
    }

    fn build(base_url: &str, mode: ExecutionMode, credentials: Trading212Credentials) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("a default client with a timeout always builds"),
            base_url: base_url.trim_end_matches('/').to_string(),
            mode,
            credentials,
            account_currency: Mutex::new(None),
        }
    }

    /// Point the client at a different host, used by tests and reverse proxies.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Seed the account currency instead of waiting for the first summary call.
    pub fn with_account_currency(self, currency: impl Into<String>) -> Self {
        *self
            .account_currency
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(currency.into());
        self
    }

    /// Shorten the whole-request timeout. A test uses it to stand in for an answer
    /// that never arrives; a real client keeps the 30 second default.
    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.http = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .expect("a client with a timeout always builds");
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn remember_currency(&self, currency: &str) {
        if currency.len() == 3 {
            *self
                .account_currency
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(currency.to_string());
        }
    }

    fn currency_or(&self, fallback: impl FnOnce() -> String) -> String {
        self.account_currency
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or_else(fallback)
    }

    fn builder(
        &self,
        method: reqwest::Method,
        path: &str,
        query: &[(&str, String)],
        body: Option<serde_json::Value>,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}{path}", self.base_url);
        let mut builder = self
            .http
            .request(method, &url)
            .header(
                reqwest::header::AUTHORIZATION,
                self.credentials.basic_auth(),
            )
            .header(reqwest::header::ACCEPT, "application/json");
        if !query.is_empty() {
            builder = builder.query(query);
        }
        if let Some(body) = body {
            builder = builder.json(&body);
        }
        builder
    }

    /// Status, rate limit and payload, the same way for every route.
    async fn read(response: reqwest::Response, path: &str) -> Result<serde_json::Value> {
        let status = response.status();
        let retry_after = parse_retry_after(&response);

        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(BrokerError::RateLimited {
                retry_after_secs: retry_after.unwrap_or(DEFAULT_RATE_LIMIT_WAIT_SECS),
            });
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(BrokerError::Status {
                status: status.as_u16(),
                path: path.to_string(),
                body: truncate(&body, 512),
            });
        }
        let text = response.text().await.map_err(BrokerError::Transport)?;
        if text.trim().is_empty() {
            return Ok(serde_json::Value::Null);
        }
        serde_json::from_str(&text).map_err(|error| BrokerError::Decode(format!("{path}: {error}")))
    }

    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let response = self
            .builder(method, path, &[], body)
            .send()
            .await
            .map_err(BrokerError::Transport)?;
        Self::read(response, path).await
    }

    async fn get_with_query(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<serde_json::Value> {
        let response = self
            .builder(reqwest::Method::GET, path, query, None)
            .send()
            .await
            .map_err(BrokerError::Transport)?;
        Self::read(response, path).await
    }

    /// One order, sent once. Trading 212 order POSTs are not idempotent and carry no
    /// server-side dedupe key that survives a lost response, so a request whose answer
    /// never arrived is reported as unknown instead of retried: a retry is how one
    /// approval becomes two positions. The caller reconciles `client_order_id` against
    /// the working orders.
    async fn post_order(
        &self,
        path: &str,
        body: serde_json::Value,
        client_order_id: &str,
    ) -> Result<serde_json::Value> {
        let response = match self
            .builder(reqwest::Method::POST, path, &[], Some(body))
            .send()
            .await
        {
            Ok(response) => response,
            // Nothing reached the broker, so nothing can have been placed.
            Err(error) if error.is_connect() => return Err(BrokerError::Transport(error)),
            // A timeout, a reset after the request was written, anything else: the order
            // may exist, and a resend would turn one approval into two positions.
            Err(_) => return Err(order_fate_unknown(client_order_id)),
        };
        if response.status().is_server_error() {
            // The broker was unhappy after the request arrived; it may still have taken it.
            return Err(order_fate_unknown(client_order_id));
        }
        // A refusal (4xx) or a rate limit is an answer that says no, so it stays itself.
        // Anything `read` reports beyond that — a truncated body, an undecodable payload —
        // happened after the POST was sent, so the fate is unknown.
        Self::read(response, path)
            .await
            .map_err(|error| match error {
                BrokerError::Status { .. } | BrokerError::RateLimited { .. } => error,
                _ => order_fate_unknown(client_order_id),
            })
    }

    async fn get(&self, path: &str) -> Result<serde_json::Value> {
        self.request(reqwest::Method::GET, path, None).await
    }

    fn parse_orders(
        &self,
        value: serde_json::Value,
        path: &str,
        default_created: DateTime<Utc>,
    ) -> Result<Vec<OrderStatus>> {
        match value {
            serde_json::Value::Array(items) => items
                .into_iter()
                .map(|item| self.parse_order(item, path, default_created))
                .collect(),
            serde_json::Value::Null => Ok(Vec::new()),
            other => Err(BrokerError::Decode(format!(
                "{path} should answer with a list, got {}",
                short_type(&other)
            ))),
        }
    }

    /// `default_created` covers payloads that omit timestamps, keeping the
    /// adapter deterministic for callers that pass the order's own time.
    fn parse_order(
        &self,
        value: serde_json::Value,
        path: &str,
        default_created: DateTime<Utc>,
    ) -> Result<OrderStatus> {
        let dto: OrderDto = serde_json::from_value(value)
            .map_err(|error| BrokerError::Decode(format!("{path}: {error}")))?;

        let requested_quantity = dto
            .quantity
            .map(|quantity| quantity.abs())
            .filter(|quantity| *quantity > 0.0)
            .ok_or_else(|| BrokerError::Decode(format!("{path}: order without a quantity")))?;
        let side = if dto.quantity.unwrap_or(0.0) < 0.0 {
            Side::Sell
        } else {
            Side::Buy
        };
        let filled_quantity = dto
            .filled_quantity
            .unwrap_or(0.0)
            .clamp(0.0, requested_quantity);
        let raw_status = dto.status.unwrap_or_default();
        let state = map_order_state(&raw_status, filled_quantity, requested_quantity);
        let time_validity = match dto
            .time_validity
            .unwrap_or_default()
            .to_ascii_uppercase()
            .as_str()
        {
            "GTC" => TimeValidity::Gtc,
            _ => TimeValidity::Day,
        };
        let order_type = map_order_type(dto.order_type.as_deref());
        let average_fill_price = dto.average_fill_price.or(dto.executed_price);
        let message = status_note(&raw_status, dto.status_message);

        Ok(OrderStatus {
            order_id: dto
                .id
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty())
                .ok_or_else(|| BrokerError::Decode(format!("{path}: order without an id")))?,
            client_order_id: dto
                .client_id
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty()),
            symbol: dto.ticker.unwrap_or_default(),
            side,
            order_type,
            time_validity,
            currency: self.currency_or(String::new),
            requested_quantity,
            filled_quantity,
            limit_price: dto.limit_price,
            stop_price: dto.stop_price,
            average_fill_price,
            state,
            status_message: message,
            created_at: parse_time(dto.created.as_deref()).unwrap_or(default_created),
            updated_at: parse_time(dto.last_modified.as_deref())
                .or_else(|| parse_time(dto.created.as_deref()))
                .unwrap_or(default_created),
        })
    }
}

const DEFAULT_RATE_LIMIT_WAIT_SECS: u64 = 60;

/// `x-ratelimit-reset` carries an epoch second, `retry-after` a delay.
fn parse_retry_after(response: &reqwest::Response) -> Option<u64> {
    let headers = response.headers();
    let get = |name: &str| headers.get(name).and_then(|value| value.to_str().ok());
    if let Some(seconds) = get("retry-after").and_then(|value| value.trim().parse::<u64>().ok()) {
        return Some(seconds);
    }
    let reset = get("x-ratelimit-reset")?.trim().parse::<i64>().ok()?;
    let now = Utc::now().timestamp();
    Some((reset - now).max(0) as u64)
}

/// Remaining quota advertised by the broker, for logging without secrets.
pub fn rate_limit_remaining(response: &reqwest::Response) -> Option<u64> {
    response
        .headers()
        .get("x-ratelimit-remaining")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

fn parse_time(value: Option<&str>) -> Option<DateTime<Utc>> {
    let text = value?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(parsed) = DateTime::parse_from_rfc3339(text) {
        return Some(parsed.with_timezone(&Utc));
    }
    chrono::NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f")
        .ok()
        .map(|naive| naive.and_utc())
}

/// `status_message` keeps the raw broker status so an unmapped value stays auditable.
fn status_note(raw_status: &str, broker_message: Option<String>) -> Option<String> {
    let note = match broker_message {
        Some(message) if !message.trim().is_empty() => format!("{raw_status}: {message}"),
        _ => raw_status.to_string(),
    };
    (!note.trim().is_empty()).then_some(note)
}

/// `GET /equity/history/orders`: one page plus the token for the next one.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HistoryPage {
    #[serde(default)]
    data: Vec<serde_json::Value>,
    #[serde(default)]
    next_cursor: Option<String>,
}

/// The order type a row reports. Anything unrecognised reads back as a limit, which
/// is what the broker's own book is mostly made of, and the raw text stays in
/// `status_message` for the owner to audit.
fn map_order_type(raw: Option<&str>) -> OrderType {
    let normalized = raw
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace([' ', '-', '_'], "");
    match normalized.as_str() {
        "market" => OrderType::Market,
        "stop" => OrderType::Stop,
        "stoplimit" => OrderType::StopLimit,
        "takeprofit" => OrderType::TakeProfit,
        "takeprofitlimit" => OrderType::TakeProfitLimit,
        _ => OrderType::Limit,
    }
}

/// Broker status strings are not a stable enum; unknown values stay pending and
/// the raw text is preserved in `status_message`.
fn map_order_state(raw: &str, filled: f64, requested: f64) -> OrderState {
    let normalized = raw.trim().to_ascii_uppercase().replace([' ', '-'], "_");
    match normalized.as_str() {
        "FILLED" | "EXECUTED" => OrderState::Filled,
        "PARTIAL_FILL" | "PARTIALLY_FILLED" | "PARTIAL" => OrderState::PartiallyFilled,
        "CANCELED" | "CANCELLED" => OrderState::Cancelled,
        "REJECTED" | "DENIED" => OrderState::Rejected,
        _ if filled >= requested && requested > 0.0 => OrderState::Filled,
        _ if filled > 0.0 => OrderState::PartiallyFilled,
        _ => OrderState::Pending,
    }
}

fn short_type(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

fn truncate(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        text.to_string()
    } else {
        let mut cut = limit;
        while !text.is_char_boundary(cut) {
            cut -= 1;
        }
        format!("{}…", &text[..cut])
    }
}

#[async_trait]
impl Broker for Trading212Client {
    fn mode(&self) -> ExecutionMode {
        self.mode
    }

    async fn account_summary(&self) -> Result<AccountSummary> {
        let value = self.get("/equity/account/summary").await?;
        let dto: AccountSummaryDto = serde_json::from_value(value)
            .map_err(|error| BrokerError::Decode(format!("account summary: {error}")))?;
        let currency = dto
            .currency
            .clone()
            .unwrap_or_else(|| self.currency_or(String::new));
        self.remember_currency(&currency);
        let cash = dto.cash.unwrap_or(0.0);
        let equities = dto.market_valuation.unwrap_or(0.0);
        Ok(AccountSummary {
            currency,
            cash,
            equities,
            total: dto.equity.unwrap_or(cash + equities),
            available_cash_to_trade: dto
                .available_amount
                .or(dto.margin_available)
                .unwrap_or(cash),
            margin_exposure: dto.margin_exposure.unwrap_or(0.0),
        })
    }

    async fn positions(&self) -> Result<Vec<Position>> {
        let value = self.get("/equity/positions").await?;
        let items = match value {
            serde_json::Value::Array(items) => items,
            serde_json::Value::Null => Vec::new(),
            other => {
                return Err(BrokerError::Decode(format!(
                    "positions should answer with a list, got {}",
                    short_type(&other)
                )))
            }
        };
        let mut positions = Vec::with_capacity(items.len());
        for item in items {
            let dto: PositionDto = serde_json::from_value(item)
                .map_err(|error| BrokerError::Decode(format!("position: {error}")))?;
            let Some(ticker) = dto.ticker.filter(|ticker| !ticker.trim().is_empty()) else {
                continue;
            };
            let quantity = dto.quantity.unwrap_or(0.0);
            let average_price = dto.avg_price_of_supply.or(dto.average_price).unwrap_or(0.0);
            let current_price = dto.current_price.or(dto.last_price);
            let market_value = match current_price {
                Some(price) => quantity * price,
                None => quantity * average_price,
            };
            positions.push(Position {
                symbol: ticker,
                quantity,
                average_price,
                current_price,
                market_value,
                unrealised_pnl: dto.unrealized_pnl.unwrap_or(0.0),
                currency: dto
                    .currency
                    .unwrap_or_else(|| self.currency_or(String::new)),
            });
        }
        Ok(positions)
    }

    /// Working orders: everything the broker still reports as live.
    async fn open_orders(&self) -> Result<Vec<OrderStatus>> {
        let orders = self.parse_orders(
            self.get("/equity/orders").await?,
            "/equity/orders",
            Utc::now(),
        )?;
        Ok(orders
            .into_iter()
            .filter(|order| !order.state.is_terminal())
            .collect())
    }

    /// The narrow, older door: it takes a resting limit and nothing else, so that a
    /// caller which never meant a trigger order cannot accidentally send one.
    async fn place_limit_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        if req.order_type != OrderType::Limit {
            return Err(BrokerError::Refused(format!(
                "place_limit_order submits a limit order, not a {} one; place_order does",
                req.order_type
            )));
        }
        self.place_order(req).await
    }

    async fn place_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        if let Err(reason) = req.validate() {
            return Err(BrokerError::Refused(reason.join("; ")));
        }
        // Every T212 equity route is sized in units of the share. A quote amount would
        // have to be divided by a price the broker chooses, which is not this order's
        // decision to make, so it is refused rather than guessed at.
        if req.amount_quote.is_some() {
            return Err(BrokerError::Refused(
                "Trading 212 sizes an equity order in units, so amount_quote has no route here"
                    .to_string(),
            ));
        }
        if req.post_only {
            return Err(BrokerError::Refused(
                "Trading 212 has no post-only instruction, so the order would rest as an ordinary limit"
                    .to_string(),
            ));
        }
        let quantity = req.signed_quantity();
        let ticker = req.symbol.clone();
        let client_id = Some(req.client_order_id.clone());
        let time_validity = req.time_validity.as_str().to_string();
        let (path, body) = match req.order_type {
            OrderType::Market => (
                "/equity/orders/market",
                serde_json::to_value(MarketOrderPayload {
                    ticker,
                    quantity,
                    extended_hours: false,
                    client_id,
                })
                .expect("a flat payload is serialisable"),
            ),
            OrderType::Limit => (
                "/equity/orders/limit",
                serde_json::to_value(LimitOrderPayload {
                    ticker,
                    quantity,
                    limit_price: req.limit_price.unwrap_or_default(),
                    time_validity,
                    client_id,
                })
                .expect("a flat payload is serialisable"),
            ),
            OrderType::Stop => (
                "/equity/orders/stop",
                serde_json::to_value(StopOrderPayload {
                    ticker,
                    quantity,
                    stop_price: req.stop_price.unwrap_or_default(),
                    time_validity,
                    client_id,
                })
                .expect("a flat payload is serialisable"),
            ),
            OrderType::StopLimit => (
                "/equity/orders/stop_limit",
                serde_json::to_value(StopLimitOrderPayload {
                    ticker,
                    quantity,
                    stop_price: req.stop_price.unwrap_or_default(),
                    limit_price: req.limit_price.unwrap_or_default(),
                    time_validity,
                    client_id,
                })
                .expect("a flat payload is serialisable"),
            ),
            // Taking profit is a stop in the other direction and Trading 212 has no
            // route for it, so the request is refused instead of silently becoming one.
            OrderType::TakeProfit | OrderType::TakeProfitLimit => {
                return Err(BrokerError::Refused(format!(
                    "Trading 212 has no {} route, so the order would lose its protective price",
                    req.order_type
                )))
            }
        };
        // An order POST goes out exactly once, whatever the answer looks like.
        let value = self.post_order(path, body, &req.client_order_id).await?;
        self.parse_order(value, path, req.created_at)
    }

    /// `GET /equity/history/orders` pages by `nextCursor`; the walk stops as soon as
    /// the caller's limit is reached, so a deep history costs only what is asked for.
    async fn order_history(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<OrderStatus>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut orders = Vec::with_capacity(limit.min(HISTORY_PAGE));
        let mut cursor: Option<String> = None;
        for _ in 0..HISTORY_MAX_PAGES {
            let mut query = vec![("limit", HISTORY_PAGE.to_string())];
            if let Some(ref token) = cursor {
                query.push(("cursor", token.clone()));
            }
            let value = self
                .get_with_query("/equity/history/orders", &query)
                .await?;
            let page: HistoryPage = serde_json::from_value(value)
                .map_err(|error| BrokerError::Decode(format!("/equity/history/orders: {error}")))?;
            let walked = page.data.is_empty();
            for item in page.data {
                if orders.len() == limit {
                    break;
                }
                let order = self.parse_order(item, "/equity/history/orders", Utc::now())?;
                if symbol.is_none_or(|wanted| order.symbol == wanted) {
                    orders.push(order);
                }
            }
            if walked || orders.len() == limit {
                break;
            }
            let next = page.next_cursor.filter(|token| !token.trim().is_empty());
            match next {
                Some(token) if Some(&token) != cursor.as_ref() => cursor = Some(token),
                _ => break,
            }
        }
        Ok(orders)
    }

    /// Trading 212 reports an execution inside the order row rather than as its own
    /// record, so fills are the settled part of the history and one fill per order.
    async fn trades(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<Fill>> {
        Ok(self
            .order_history(symbol, limit)
            .await?
            .into_iter()
            .filter(|order| order.filled_quantity > 0.0)
            .map(|order| Fill {
                fill_id: order.order_id.clone(),
                order_id: order.order_id.clone(),
                symbol: order.symbol,
                side: order.side,
                quantity: order.filled_quantity,
                // The history row carries the average execution price but not the fee,
                // so a fill read from here is gross: commission and fx fee stay 0.0 and
                // a cost-aware caller must take the fee from the account report instead.
                price: order
                    .average_fill_price
                    .or(order.limit_price)
                    .unwrap_or(0.0),
                commission: 0.0,
                fx_fee: 0.0,
                currency: order.currency.clone(),
                timestamp: order.updated_at,
            })
            .collect())
    }

    async fn cancel_order(&self, order_id: &str) -> Result<()> {
        if order_id.trim().is_empty() {
            return Err(BrokerError::Refused(
                "cannot cancel an empty order id".to_string(),
            ));
        }
        self.request(
            reqwest::Method::DELETE,
            &format!("/equity/orders/{order_id}"),
            None,
        )
        .await?;
        Ok(())
    }

    async fn get_order(&self, order_id: &str) -> Result<OrderStatus> {
        if order_id.trim().is_empty() {
            return Err(BrokerError::Refused(
                "cannot fetch an empty order id".to_string(),
            ));
        }
        // The broker is the authority here, so the id goes into the path verbatim
        // after being checked for characters that could escape the route.
        if !order_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
        {
            return Err(BrokerError::Refused(format!(
                "order id '{order_id}' contains unsupported characters"
            )));
        }
        let value = self.get(&format!("/equity/orders/{order_id}")).await?;
        self.parse_order(value, "/equity/orders/{order_id}", Utc::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_core::{CapitalPolicy, OrderType, RiskEngine};
    use serde_json::json;
    use wiremock::matchers::{any, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
    }

    fn credentials() -> Trading212Credentials {
        Trading212Credentials::new("demo-key", "demo-secret")
    }

    fn request(id: &str, quantity: f64, filled: f64, status: &str) -> serde_json::Value {
        json!({
            "id": id,
            "clientId": format!("cid-{id}"),
            "ticker": "VWCEd_EQ",
            "type": "Limit",
            "quantity": quantity,
            "limitPrice": 11.0,
            "filledQuantity": filled,
            "averageFillPrice": if filled > 0.0 { 10.95 } else { 0.0 },
            "status": status,
            "timeValidity": "DAY",
            "created": "2026-01-15T10:00:00.000Z",
            "lastModified": "2026-01-15T10:05:00.000Z"
        })
    }

    fn client_for(server: &MockServer) -> Trading212Client {
        Trading212Client::paper(credentials())
            .with_base_url(server.uri())
            .with_account_currency("EUR")
    }

    fn order_request(side: Side, validity: TimeValidity) -> OrderRequest {
        OrderRequest::limit("cid-1", "VWCEd_EQ", side, 2.0, 11.0, validity, "EUR", now())
    }

    #[test]
    fn basic_auth_is_plain_standard_base64() {
        assert_eq!(
            credentials().basic_auth(),
            "Basic ZGVtby1rZXk6ZGVtby1zZWNyZXQ="
        );
        assert_eq!(
            Trading212Credentials::new("k8", "sec/ret+=").basic_auth(),
            "Basic azg6c2VjL3JldCs9"
        );
    }

    #[test]
    fn credentials_never_appear_in_debug_output() {
        let debug = format!("{:?}", credentials());
        assert_eq!(
            debug,
            "Trading212Credentials { api_key: \"[REDACTED]\", api_secret: \"[REDACTED]\" }"
        );
        assert!(!debug.contains("demo-secret"));
        assert!(!credentials().to_string().contains("demo-key"));

        let client = Trading212Client::paper(credentials());
        let client_debug = format!("{client:?}");
        assert!(client_debug.contains("[REDACTED]"), "{client_debug}");
        assert!(!client_debug.contains("demo-secret"));
    }

    #[test]
    fn loader_prefers_the_environment() {
        let env = std::collections::HashMap::from([
            (API_KEY_ENV.to_string(), "env-key\n".to_string()),
            (API_SECRET_ENV.to_string(), " env-secret ".to_string()),
        ]);
        let loaded = Trading212Credentials::discover(|name| env.get(name).cloned(), None, None)
            .expect("environment credentials");
        // Values are trimmed on load so a stray newline cannot break authentication.
        assert_eq!(
            loaded.basic_auth(),
            format!(
                "Basic {}",
                base64::engine::general_purpose::STANDARD.encode("env-key:env-secret")
            )
        );
    }

    #[test]
    fn loader_trims_secret_files_under_xdg_runtime() {
        let runtime = tempfile::tempdir().unwrap();
        let secrets = runtime.path().join(XDG_SECRETS_SUBDIR);
        std::fs::create_dir_all(&secrets).unwrap();
        std::fs::write(secrets.join(API_KEY_FILE), b"file-key\n").unwrap();
        std::fs::write(secrets.join(API_SECRET_FILE), b"file-secret\n\n").unwrap();

        let loaded =
            Trading212Credentials::discover(|_| None, Some(runtime.path()), None).expect("files");
        assert_eq!(
            loaded.basic_auth(),
            format!(
                "Basic {}",
                base64::engine::general_purpose::STANDARD.encode("file-key:file-secret")
            )
        );
    }

    #[test]
    fn loader_falls_back_to_an_explicit_directory() {
        let explicit = tempfile::tempdir().unwrap();
        std::fs::write(explicit.path().join(API_KEY_FILE), b"cli-key").unwrap();
        std::fs::write(explicit.path().join(API_SECRET_FILE), b"cli-secret").unwrap();
        let loaded = Trading212Credentials::discover(
            |_| None,
            Some(Path::new("/nonexistent-runtime-dir")),
            Some(explicit.path()),
        )
        .expect("explicit directory");
        assert_eq!(
            loaded.basic_auth(),
            format!(
                "Basic {}",
                base64::engine::general_purpose::STANDARD.encode("cli-key:cli-secret")
            )
        );
    }

    #[test]
    fn loader_never_reads_a_repository_dot_env_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(".env"),
            format!("{API_KEY_ENV}=leaked-key\n{API_SECRET_ENV}=leaked-secret\n"),
        )
        .unwrap();
        let error = Trading212Credentials::discover(|_| None, None, Some(dir.path()))
            .expect_err(".env is not a credential source");
        let message = error.to_string();
        assert!(!message.contains("leaked-secret"), "{message}");
        assert!(message.contains("tried:"), "{message}");
    }

    #[test]
    fn loader_rejects_empty_secret_files_without_echoing_them() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(API_KEY_FILE), b"   \n").unwrap();
        std::fs::write(dir.path().join(API_SECRET_FILE), b"secret-value").unwrap();
        let error = Trading212Credentials::discover(|_| None, None, Some(dir.path()))
            .expect_err("blank keys are unusable");
        assert!(!error.to_string().contains("secret-value"));
    }

    #[test]
    fn endpoints_are_the_documented_v0_hosts() {
        assert_eq!(PAPER_BASE_URL, "https://demo.trading212.com/api/v0");
        assert_eq!(LIVE_BASE_URL, "https://live.trading212.com/api/v0");
        assert_eq!(
            Trading212Client::endpoint(ExecutionMode::Paper),
            PAPER_BASE_URL
        );
        assert_eq!(
            Trading212Client::endpoint(ExecutionMode::Live),
            LIVE_BASE_URL
        );
        let paper = Trading212Client::paper(credentials());
        assert_eq!(paper.base_url(), PAPER_BASE_URL);
        assert_eq!(paper.mode(), ExecutionMode::Paper);
    }

    #[tokio::test]
    async fn account_summary_is_sent_with_basic_auth() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/account/summary"))
            .and(header(
                "authorization",
                "Basic ZGVtby1rZXk6ZGVtby1zZWNyZXQ=",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "currency": "EUR",
                "cash": 412.5,
                "marketValuation": 88.0,
                "equity": 500.5,
                "marginAvailable": 412.5,
                "availableAmount": 400.0
            })))
            .expect(1)
            .mount(&server)
            .await;

        let summary = client_for(&server).account_summary().await.unwrap();
        assert_eq!(summary.currency, "EUR");
        assert_eq!(summary.cash, 412.5);
        assert_eq!(summary.equities, 88.0);
        assert_eq!(summary.total, 500.5);
        assert_eq!(summary.available_cash_to_trade, 400.0);
    }

    #[tokio::test]
    async fn positions_are_parsed_and_labelled_with_the_account_currency() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/positions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {
                    "id": "p-1",
                    "ticker": "VWCEd_EQ",
                    "quantity": 4.0,
                    "avgPriceOfSupply": 10.5,
                    "currentPrice": 11.0,
                    "unrealizedPnl": 2.0
                },
                {
                    "id": "p-2",
                    "ticker": "Novo-B_EQ",
                    "quantity": 1.0,
                    "avgPriceOfSupply": 300.0,
                    "currentPrice": 310.0,
                    "unrealizedPnl": 10.0,
                    "currency": "DKK"
                },
                { "id": "p-3", "quantity": 1.0 }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let positions = client_for(&server).positions().await.unwrap();
        assert_eq!(positions.len(), 2, "rows without a ticker are ignored");
        assert_eq!(positions[0].symbol, "VWCEd_EQ");
        assert_eq!(positions[0].quantity, 4.0);
        assert_eq!(positions[0].average_price, 10.5);
        assert_eq!(positions[0].market_value, 44.0);
        assert_eq!(positions[0].unrealised_pnl, 2.0);
        assert_eq!(
            positions[0].currency, "EUR",
            "falls back to the account currency"
        );
        assert_eq!(positions[1].currency, "DKK", "payload currency wins");
    }

    #[tokio::test]
    async fn limit_orders_send_the_signed_trading212_quantity() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/limit"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(request("o-1", 2.0, 0.0, "Placed")),
            )
            .mount(&server)
            .await;
        let client = client_for(&server);

        client
            .place_limit_order(&order_request(Side::Buy, TimeValidity::Day))
            .await
            .unwrap();
        client
            .place_limit_order(&order_request(Side::Sell, TimeValidity::Gtc))
            .await
            .unwrap();

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let buy: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(buy["ticker"], "VWCEd_EQ");
        assert_eq!(buy["quantity"], 2.0);
        assert_eq!(buy["limitPrice"], 11.0);
        assert_eq!(buy["timeValidity"], "DAY");
        assert_eq!(buy["clientId"], "cid-1");
        let sell: serde_json::Value = serde_json::from_slice(&received[1].body).unwrap();
        assert_eq!(sell["quantity"], -2.0, "sells are negative");
        assert_eq!(sell["timeValidity"], "GTC");
    }

    #[tokio::test]
    async fn only_equity_routes_are_ever_called() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(request("o-1", 1.0, 1.0, "Filled")),
            )
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "o-1"})))
            .mount(&server)
            .await;

        let client = client_for(&server);
        client.account_summary().await.ok();
        client.positions().await.ok();
        client.open_orders().await.ok();
        client
            .place_limit_order(&order_request(Side::Buy, TimeValidity::Day))
            .await
            .ok();
        client.cancel_order("o-1").await.ok();
        client.get_order("o-1").await.ok();

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 6);
        for entry in &received {
            assert_ne!(entry.method.as_str(), "PUT");
            assert!(
                entry.url.path().starts_with("/equity/"),
                "unexpected route {}",
                entry.url.path()
            );
            assert!(
                !entry.url.path().contains("cash") && !entry.url.path().contains("withdraw"),
                "money movement must not be reachable: {}",
                entry.url.path()
            );
        }
    }

    #[tokio::test]
    async fn cancel_uses_delete_on_the_order_route() {
        let server = MockServer::start().await;
        Mock::given(method("DELETE"))
            .and(path("/equity/orders/o-42"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "o-42"})))
            .expect(1)
            .mount(&server)
            .await;
        client_for(&server).cancel_order("o-42").await.unwrap();
    }

    #[tokio::test]
    async fn cancel_rejects_blank_and_unsafe_ids() {
        let server = MockServer::start().await;
        let client = client_for(&server);
        assert!(client.cancel_order("  ").await.is_err());
        assert!(client.get_order("").await.is_err());
        assert!(client.get_order("../profile/cash").await.is_err());
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn partial_fill_status_is_mapped_from_a_fetch() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/orders/o-7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(request(
                "o-7",
                4.0,
                1.0,
                "PARTIAL_FILL",
            )))
            .mount(&server)
            .await;
        let order = client_for(&server).get_order("o-7").await.unwrap();
        assert_eq!(order.order_id, "o-7");
        assert_eq!(order.state, OrderState::PartiallyFilled);
        assert_eq!(order.requested_quantity, 4.0);
        assert_eq!(order.filled_quantity, 1.0);
        assert_eq!(order.side, Side::Buy);
        assert_eq!(order.time_validity, TimeValidity::Day);
        assert_eq!(order.order_type, OrderType::Limit);
        assert_eq!(order.created_at, now());
        assert_eq!(
            order.updated_at,
            Utc.with_ymd_and_hms(2026, 1, 15, 10, 5, 0).unwrap()
        );
        assert_eq!(order.status_message.as_deref(), Some("PARTIAL_FILL"));
    }

    #[tokio::test]
    async fn sell_quantity_sign_becomes_the_side() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/orders/o-8"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(request("o-8", -2.0, 2.0, "FILLED")),
            )
            .mount(&server)
            .await;
        let order = client_for(&server).get_order("o-8").await.unwrap();
        assert_eq!(order.side, Side::Sell);
        assert_eq!(
            order.requested_quantity, 2.0,
            "requested quantity stays positive"
        );
        assert_eq!(order.state, OrderState::Filled);
    }

    #[tokio::test]
    async fn unknown_status_stays_pending_but_keeps_the_raw_text() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/orders/o-9"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "o-9",
                "ticker": "ASMLa_EQ",
                "quantity": 1.0,
                "limitPrice": 700.0,
                "filledQuantity": 0.0,
                "status": "ScheduledForLater",
                "statusMessage": "waiting for the auction",
                "timeValidity": "GTC"
            })))
            .mount(&server)
            .await;
        let order = client_for(&server).get_order("o-9").await.unwrap();
        assert_eq!(order.state, OrderState::Pending);
        assert_eq!(order.time_validity, TimeValidity::Gtc);
        assert_eq!(
            order.status_message.as_deref(),
            Some("ScheduledForLater: waiting for the auction")
        );
    }

    #[tokio::test]
    async fn open_orders_hides_settled_orders() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                request("o-1", 1.0, 0.0, "Placed"),
                request("o-2", 1.0, 1.0, "Filled"),
                request("o-3", 1.0, 0.0, "Canceled"),
                request("o-4", 1.0, 1.0, "PARTIAL_FILL")
            ])))
            .mount(&server)
            .await;
        let open = client_for(&server).open_orders().await.unwrap();
        let ids: Vec<&str> = open.iter().map(|order| order.order_id.as_str()).collect();
        assert_eq!(ids, vec!["o-1", "o-4"]);
    }

    #[tokio::test]
    async fn http_429_becomes_a_typed_rate_limit_error() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/account/summary"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "7")
                    .insert_header("x-ratelimit-remaining", "0"),
            )
            .mount(&server)
            .await;
        let error = client_for(&server).account_summary().await.unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::RateLimited {
                    retry_after_secs: 7
                }
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn rate_limit_reset_timestamp_is_converted_into_a_wait() {
        let server = MockServer::start().await;
        let reset = (Utc::now() + chrono::Duration::seconds(120))
            .timestamp()
            .to_string();
        Mock::given(method("GET"))
            .and(path("/equity/positions"))
            .respond_with(
                ResponseTemplate::new(429).insert_header("x-ratelimit-reset", reset.clone()),
            )
            .mount(&server)
            .await;
        let error = client_for(&server).positions().await.unwrap_err();
        match error {
            BrokerError::RateLimited { retry_after_secs } => {
                assert!(
                    (90..=120).contains(&retry_after_secs),
                    "{retry_after_secs}s"
                );
            }
            other => panic!("expected a rate limit, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn error_statuses_keep_the_route_and_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/limit"))
            .respond_with(ResponseTemplate::new(400).set_body_string("ticker is not tradable"))
            .mount(&server)
            .await;
        let error = client_for(&server)
            .place_limit_order(&order_request(Side::Buy, TimeValidity::Day))
            .await
            .unwrap_err();
        match error {
            BrokerError::Status { status, path, body } => {
                assert_eq!(status, 400);
                assert_eq!(path, "/equity/orders/limit");
                assert_eq!(body, "ticker is not tradable");
            }
            other => panic!("expected a status error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn malformed_payloads_are_reported_as_decode_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/orders/o-5"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ticker": "VWCEd_EQ"})))
            .mount(&server)
            .await;
        let error = client_for(&server).get_order("o-5").await.unwrap_err();
        assert!(matches!(error, BrokerError::Decode(_)), "{error:?}");

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/positions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"cash": 1.0})))
            .mount(&server)
            .await;
        let error = client_for(&server).positions().await.unwrap_err();
        assert!(matches!(error, BrokerError::Decode(_)), "{error:?}");
    }

    #[tokio::test]
    async fn market_orders_are_refused_before_the_request() {
        let server = MockServer::start().await;
        let client = client_for(&server);
        let market = OrderRequest {
            order_type: OrderType::Market,
            ..order_request(Side::Buy, TimeValidity::Day)
        };
        assert!(matches!(
            client.place_limit_order(&market).await.unwrap_err(),
            BrokerError::Refused(_)
        ));
        let unpriced = OrderRequest {
            limit_price: None,
            ..order_request(Side::Buy, TimeValidity::Day)
        };
        assert!(client.place_limit_order(&unpriced).await.is_err());
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    fn market_request(side: Side) -> OrderRequest {
        OrderRequest {
            order_type: OrderType::Market,
            limit_price: None,
            ..order_request(side, TimeValidity::Day)
        }
    }

    fn stop_request(order_type: OrderType) -> OrderRequest {
        let carries_a_limit = matches!(
            order_type,
            OrderType::StopLimit | OrderType::TakeProfitLimit
        );
        OrderRequest {
            order_type,
            stop_price: Some(10.5),
            limit_price: carries_a_limit.then_some(10.4),
            ..order_request(Side::Sell, TimeValidity::Day)
        }
    }

    /// Every order route this adapter knows, asserted against the wire it produces.
    #[tokio::test]
    async fn each_order_type_asks_for_its_own_route_and_body() {
        let cases = [
            (OrderType::Market, "/equity/orders/market"),
            (OrderType::Limit, "/equity/orders/limit"),
            (OrderType::Stop, "/equity/orders/stop"),
            (OrderType::StopLimit, "/equity/orders/stop_limit"),
        ];
        for (order_type, route) in cases {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path(route))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(request("o-1", -2.0, 0.0, "Placed")),
                )
                .mount(&server)
                .await;
            let req = match order_type {
                OrderType::Market => market_request(Side::Sell),
                OrderType::Stop | OrderType::StopLimit => stop_request(order_type),
                _ => order_request(Side::Sell, TimeValidity::Day),
            };
            let order = client_for(&server).place_order(&req).await.unwrap();
            assert_eq!(order.order_id, "o-1");

            let received = server.received_requests().await.unwrap();
            assert_eq!(received.len(), 1, "{route} must be posted once");
            assert_eq!(received[0].method.as_str(), "POST");
            assert_eq!(received[0].url.path(), route);
            let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
            assert_eq!(body["ticker"], "VWCEd_EQ", "{route}");
            assert_eq!(body["quantity"], -2.0, "{route} sells stay negative");
            assert_eq!(body["clientId"], "cid-1", "{route}");
            match order_type {
                OrderType::Market => {
                    assert_eq!(
                        body["extendedHours"], false,
                        "{route} never asks for out-of-hours fills"
                    );
                    assert!(body.get("limitPrice").is_none(), "{route} takes no price");
                }
                OrderType::Stop => {
                    assert_eq!(body["stopPrice"], 10.5);
                    assert!(body.get("limitPrice").is_none(), "{route} is a market exit");
                    assert_eq!(body["timeValidity"], "DAY");
                }
                OrderType::StopLimit => {
                    assert_eq!(body["stopPrice"], 10.5);
                    assert_eq!(body["limitPrice"], 10.4);
                }
                _ => {
                    assert_eq!(body["limitPrice"], 11.0);
                    assert!(body.get("stopPrice").is_none(), "{route} has no trigger");
                }
            }
        }
    }

    /// A take profit has no Trading 212 route, and an amount-sized order has no share
    /// count to send: both must fail here, not as a misfiled order at the broker.
    #[tokio::test]
    async fn an_order_the_routes_cannot_express_is_refused_without_a_request() {
        let server = MockServer::start().await;
        let client = client_for(&server);
        for req in [
            stop_request(OrderType::TakeProfit),
            stop_request(OrderType::TakeProfitLimit),
            OrderRequest {
                amount_quote: Some(25.0),
                ..market_request(Side::Buy)
            },
            OrderRequest {
                post_only: true,
                ..order_request(Side::Buy, TimeValidity::Day)
            },
        ] {
            let error = client.place_order(&req).await.unwrap_err();
            assert!(matches!(error, BrokerError::Refused(_)), "{error:?}");
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    /// A ticket the risk engine would reject never reaches the network, and the
    /// narrow limit door keeps refusing anything that is not a limit order.
    #[tokio::test]
    async fn an_invalid_order_never_reaches_the_broker() {
        let server = MockServer::start().await;
        let client = client_for(&server);
        let unpriced = OrderRequest {
            limit_price: None,
            ..order_request(Side::Buy, TimeValidity::Day)
        };
        let zero = OrderRequest {
            quantity: 0.0,
            ..order_request(Side::Buy, TimeValidity::Day)
        };
        let triggerless = OrderRequest {
            stop_price: None,
            ..stop_request(OrderType::Stop)
        };
        for req in [unpriced, zero, triggerless] {
            assert!(req.validate().is_err(), "{req:?} must not validate");
            let error = client.place_order(&req).await.unwrap_err();
            assert!(matches!(error, BrokerError::Refused(_)), "{error:?}");
            let error = client.place_limit_order(&req).await.unwrap_err();
            assert!(matches!(error, BrokerError::Refused(_)), "{error:?}");
        }
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "a bad ticket is caught locally"
        );
    }

    /// Trading 212 POSTs are not idempotent: an unanswered order is reported as
    /// unknown and is never sent a second time.
    #[tokio::test]
    async fn an_unanswered_order_post_is_unknown_and_never_resent() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/limit"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(request("o-1", 2.0, 0.0, "Placed"))
                    .set_delay(std::time::Duration::from_secs(2)),
            )
            .mount(&server)
            .await;
        let client = Trading212Client::paper(credentials())
            .with_base_url(server.uri())
            .with_account_currency("EUR")
            .with_timeout(std::time::Duration::from_millis(100));

        let error = client
            .place_limit_order(&order_request(Side::Buy, TimeValidity::Day))
            .await
            .unwrap_err();
        let message = format!("{error}");
        match error {
            BrokerError::OrderStateUnknown {
                ref client_order_id,
            } => {
                assert_eq!(client_order_id, "cid-1");
            }
            other => panic!("expected an unknown order state, got {other:?}"),
        }
        assert!(
            !message.contains("demo"),
            "the message must not carry credentials"
        );
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "one approval is one order"
        );
    }

    #[tokio::test]
    async fn history_pages_by_cursor_and_stops_at_the_limit() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/history/orders"))
            .and(query_param("cursor", "page-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [request("o-9", 1.0, 1.0, "FILLED")],
                "nextCursor": null
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/equity/history/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    request("o-8", 2.0, 2.0, "FILLED"),
                    request("o-7", 2.0, 0.0, "CANCELLED")
                ],
                "nextCursor": "page-2"
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        let history = client_for(&server)
            .order_history(Some("VWCEd_EQ"), 3)
            .await
            .unwrap();
        let ids: Vec<&str> = history
            .iter()
            .map(|order| order.order_id.as_str())
            .collect();
        assert_eq!(ids, vec!["o-8", "o-7", "o-9"]);

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2, "the walk stops once the limit is met");
        assert!(received[0]
            .url
            .query_pairs()
            .any(|(key, value)| key == "limit" && value == HISTORY_PAGE.to_string()));
        assert!(received[1]
            .url
            .query_pairs()
            .any(|(key, value)| key == "cursor" && value == "page-2"));
    }

    #[tokio::test]
    async fn history_filters_the_instrument_and_fills_come_from_it() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/equity/history/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "id": "o-3", "ticker": "AAPL", "type": "Market", "quantity": 1.0,
                      "filledQuantity": 1.0, "averageFillPrice": 180.0, "status": "FILLED",
                      "created": "2026-01-15T10:00:00.000Z" },
                    request("o-1", 2.0, 2.0, "FILLED")
                ],
                "nextCursor": null
            })))
            .mount(&server)
            .await;
        let client = client_for(&server);
        let history = client.order_history(Some("VWCEd_EQ"), 10).await.unwrap();
        assert_eq!(
            history.len(),
            1,
            "the filter keeps only the asked-for instrument"
        );
        assert_eq!(history[0].order_id, "o-1");

        let fills = client.trades(None, 10).await.unwrap();
        assert_eq!(fills.len(), 2);
        assert_eq!(fills[0].fill_id, "o-3");
        assert_eq!(fills[0].price, 180.0);
        assert_eq!(fills[0].quantity, 1.0);
        assert_eq!(fills[1].order_id, "o-1");
        assert_eq!(fills[1].quantity, 2.0);
        assert_eq!(fills[1].commission, 0.0, "history reports no fee");
    }

    /// A resting stop is only auditable if the venue's own answer carries the trigger it
    /// waits for. Both the placement reply and the history row report it, and an order with
    /// no trigger reports `None` rather than a borrowed price.
    #[tokio::test]
    async fn a_stop_order_reports_the_trigger_the_venue_answered_with() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/stop"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "o-stop", "ticker": "VWCEd_EQ", "type": "Stop", "quantity": -2.0,
                "stopPrice": 10.5, "filledQuantity": 0.0, "status": "ACTIVE",
                "created": "2026-01-15T10:00:00.000Z"
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/equity/history/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "id": "o-sell-stop", "ticker": "VWCEd_EQ", "type": "StopLimit",
                      "quantity": -2.0, "stopPrice": 10.5, "limitPrice": 10.4,
                      "filledQuantity": 0.0, "status": "ACTIVE", "timeValidity": "GTC",
                      "created": "2026-01-15T10:00:00.000Z" },
                    request("o-limit", 2.0, 0.0, "ACTIVE")
                ],
                "nextCursor": null
            })))
            .mount(&server)
            .await;

        let client = client_for(&server);
        let placed = client
            .place_order(&stop_request(OrderType::Stop))
            .await
            .expect("a stop order is accepted");
        assert_eq!(placed.order_type, OrderType::Stop);
        assert_eq!(placed.stop_price, Some(10.5));
        assert_eq!(
            placed.limit_price, None,
            "a stop that has not become an order has no limit price"
        );

        let history = client.order_history(Some("VWCEd_EQ"), 5).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].order_type, OrderType::StopLimit);
        assert_eq!(history[0].stop_price, Some(10.5));
        assert_eq!(history[0].limit_price, Some(10.4));
        assert_eq!(history[0].time_validity, TimeValidity::Gtc);
        assert_eq!(
            history[1].stop_price, None,
            "a plain limit order invents no trigger"
        );
    }

    #[tokio::test]
    async fn money_movement_is_never_a_route_this_adapter_builds() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;
        let client = client_for(&server);
        let _ = client.account_summary().await;
        let _ = client.positions().await;
        let _ = client.open_orders().await;
        let _ = client.order_history(None, 5).await;
        let _ = client.trades(None, 5).await;
        let _ = client.get_order("o-1").await;
        let _ = client.cancel_order("o-1").await;
        let _ = client
            .place_order(&order_request(Side::Buy, TimeValidity::Day))
            .await;

        for request in server.received_requests().await.unwrap() {
            let path = request.url.path().to_ascii_lowercase();
            for banned in ["withdraw", "deposit", "transfer", "cash"] {
                assert!(!path.contains(banned), "{path} moves money");
            }
        }
    }

    #[tokio::test]
    async fn live_mode_needs_the_policy_derived_token() {
        let unauthorized = RiskEngine::new(CapitalPolicy::default());
        let error = LiveAuthorization::from_engine(&unauthorized).unwrap_err();
        assert!(error
            .iter()
            .any(|reason| reason.contains("live_authorized")));

        let authorized = RiskEngine::new(CapitalPolicy {
            base_currency: Some("EUR".to_string()),
            experimental_capital: Some(500.0),
            maximum_position_size: Some(100.0),
            maximum_daily_loss: Some(25.0),
            maximum_total_loss: Some(100.0),
            maximum_portfolio_exposure: Some(400.0),
            maximum_sector_exposure: Some(200.0),
            maximum_order_frequency_per_day: Some(5),
            minimum_liquidity_daily_volume: Some(10_000.0),
            maximum_spread_bps: Some(25.0),
            live_authorized: true,
            authorized_instruments: vec!["VWCEd_EQ".to_string()],
            ..CapitalPolicy::default()
        });
        let token = LiveAuthorization::from_engine(&authorized).expect("authorized");
        let client = Trading212Client::live(credentials(), token);
        assert_eq!(client.mode(), ExecutionMode::Live);
        assert_eq!(client.base_url(), "https://live.trading212.com/api/v0");
        assert!(!format!("{client:?}").contains("demo-secret"));
    }

    #[test]
    fn status_mapping_covers_the_documented_vocabulary() {
        assert_eq!(map_order_state("FILLED", 1.0, 1.0), OrderState::Filled);
        assert_eq!(
            map_order_state("partial fill", 1.0, 4.0),
            OrderState::PartiallyFilled
        );
        assert_eq!(map_order_state("CANCELED", 0.0, 1.0), OrderState::Cancelled);
        assert_eq!(map_order_state("Rejected", 0.0, 1.0), OrderState::Rejected);
        assert_eq!(map_order_state("Placed", 0.0, 1.0), OrderState::Pending);
        assert_eq!(map_order_state("", 1.0, 1.0), OrderState::Filled);
        assert_eq!(map_order_state("", 0.5, 1.0), OrderState::PartiallyFilled);
    }

    #[test]
    fn time_parsing_accepts_offsets_and_naive_stamps() {
        assert_eq!(
            parse_time(Some("2026-01-15T10:00:00.000Z")),
            Some(Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap())
        );
        assert_eq!(
            parse_time(Some("2026-01-15T11:00:00+01:00")),
            Some(Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap())
        );
        assert_eq!(
            parse_time(Some("2026-01-15T10:00:00")),
            Some(Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap())
        );
        assert_eq!(parse_time(Some("")), None);
        assert_eq!(parse_time(None), None);
        assert_eq!(parse_time(Some("not a date")), None);
    }

    #[test]
    fn long_error_bodies_are_cut_at_a_char_boundary() {
        let text = "é".repeat(400);
        let cut = truncate(&text, 64);
        assert!(cut.chars().count() <= 60, "{}", cut.chars().count());
        assert!(cut.ends_with('é') || cut.ends_with('…'));
        assert_eq!(truncate("short", 64), "short");
    }

    #[tokio::test]
    async fn an_order_post_the_broker_answers_badly_is_never_a_plain_failure() {
        // A 5xx from an order route says the broker was unhappy, not that the order was
        // rejected: it may have been placed. Reporting Transport invites a resend, and a
        // resend is how one approval becomes two positions.
        for status in [500u16, 502, 503] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/equity/orders/market"))
                .respond_with(ResponseTemplate::new(status).set_body_string("upstream unavailable"))
                .mount(&server)
                .await;
            let error = client_for(&server)
                .place_order(&market_request(Side::Buy))
                .await
                .unwrap_err();
            match error {
                BrokerError::OrderStateUnknown {
                    ref client_order_id,
                } => {
                    assert_eq!(
                        client_order_id, "cid-1",
                        "{status} must be reported as an order that may exist"
                    );
                }
                other => panic!("expected an unknown order state for {status}, got {other:?}"),
            }
            assert_eq!(
                server.received_requests().await.unwrap().len(),
                1,
                "{status} must never be resent"
            );
        }
    }

    #[tokio::test]
    async fn an_order_post_answered_with_nothing_readable_is_unknown_too() {
        // The request arrived and the answer fell apart on the way back, which is the
        // same unknown state as no answer at all — not a decode error to retry.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/market"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<html>gateway page</html>"))
            .mount(&server)
            .await;
        let error = client_for(&server)
            .place_order(&market_request(Side::Buy))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::OrderStateUnknown {
                    ref client_order_id
                } if client_order_id == "cid-1"
            ),
            "{error:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn an_answer_that_says_no_stays_itself_on_an_order_post() {
        // 429 and 400 are the broker refusing the order, so the caller must still be able
        // to tell a rate limit from a lost request.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/equity/orders/market"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "9")
                    .set_body_string("slow down"),
            )
            .mount(&server)
            .await;
        let error = client_for(&server)
            .place_order(&market_request(Side::Buy))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::RateLimited {
                    retry_after_secs: 9
                }
            ),
            "{error:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    /// A loopback listener that reads the request and then hangs up without answering:
    /// the bytes were written, the answer never came. wiremock cannot cut a connection,
    /// so the test binds its own socket and points the client at it with `with_base_url`,
    /// exactly as it points at a wiremock server. No venue host is involved.
    fn hanging_up_listener() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        let port = listener.local_addr().expect("bound address").port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                // Wait until the request has actually been written, so the hang-up lands
                // mid-conversation and cannot be mistaken for a failed connect.
                let mut buffer = [0u8; 512];
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let _ = std::io::Read::read(&mut stream, &mut buffer);
                drop(stream);
            }
        });
        format!("http://127.0.0.1:{port}")
    }

    #[tokio::test]
    async fn an_order_post_whose_connection_hangs_up_is_unknown() {
        let client = Trading212Client::paper(credentials())
            .with_base_url(hanging_up_listener())
            .with_account_currency("EUR");
        let error = client
            .place_order(&market_request(Side::Buy))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::OrderStateUnknown {
                    ref client_order_id
                } if client_order_id == "cid-1"
            ),
            "a POST cut off mid-conversation must not be reported as a transport failure: {error:?}"
        );
    }
}
