//! Bitvavo Public & Private REST v2 adapter for the EUR crypto markets.
//!
//! Bitvavo is a EUR exchange: `BTC-EUR`, `ETH-EUR` and `SOL-EUR` settle in euros,
//! so an account reading is already denominated in the policy base currency and no
//! FX conversion is guessed anywhere. Two properties of the venue shape this module:
//!
//! 1. **There is no demo server.** Bitvavo runs one environment and it holds real
//!    money, so [`BitvavoClient::paper`] builds a *read-only* client: it answers
//!    market data and account reads, and refuses every order mutation before it
//!    builds a request. Paper order flow belongs in [`crate::paper_book`], which this
//!    adapter feeds with live quotes. Only [`BitvavoClient::live`], which needs the
//!    policy-derived [`LiveAuthorization`], can reach `POST /order` or `DELETE /order`.
//! 2. **Amounts are strings.** Prices, quantities and balances are quoted as decimal
//!    strings to preserve precision, so the readers here accept a JSON value that is
//!    either a string or a number rather than assuming one shape.
//!
//! Private requests carry an HMAC-SHA256 signature over the concatenation, with no
//! separators, of `{timestamp_ms}{METHOD}/v2{path}{query}{body}`. The `/v2` prefix is
//! part of the signed string even when the base URL points at a mirror, and the body
//! that is signed is the exact body that is sent. Credentials come from the
//! environment or from a runtime secrets directory, never from a repository `.env`,
//! and never reach `Debug`, `Display` or a log line.
//!
//! No deposit, withdrawal or transfer route exists in this module: the
//! money-movement endpoints of the v2 API are absent from the code, not merely gated.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Sha256;

use lucina_trading_core::types::is_currency_code;
use lucina_trading_core::{
    AccountSummary, Bar, ExecutionMode, Fill, MarketObservation, OrderRequest, OrderState,
    OrderStatus, OrderType, Position, Side, TimeValidity,
};

use crate::{order_fate_unknown, Broker, BrokerError, LiveAuthorization, Result};

/// The v2 REST root. Public market data needs no key; private reads and order
/// mutations need the signed headers below.
pub const BITVAVO_BASE_URL: &str = "https://api.bitvavo.com/v2";

/// Environment variable holding the API key.
pub const API_KEY_ENV: &str = "BITVAVO_API_KEY";
/// Environment variable holding the API secret.
pub const API_SECRET_ENV: &str = "BITVAVO_API_SECRET";
/// Directory name inside `$XDG_RUNTIME_DIR` that holds the secret files.
pub const XDG_SECRETS_SUBDIR: &str = "lucina-secrets";
/// Key file name, so an operator can script `install -m 600`.
pub const API_KEY_FILE: &str = "bitvavo-api-key";
/// Secret file name.
pub const API_SECRET_FILE: &str = "bitvavo-api-secret";

/// Authentication header names, exactly as Bitvavo spells them.
pub const HEADER_KEY: &str = "Bitvavo-Access-Key";
pub const HEADER_SIGNATURE: &str = "Bitvavo-Access-Signature";
pub const HEADER_TIMESTAMP: &str = "Bitvavo-Access-Timestamp";
pub const HEADER_WINDOW: &str = "Bitvavo-Access-Window";

/// Execution timeout in milliseconds after the request timestamp, as documented.
pub const DEFAULT_ACCESS_WINDOW_MS: &str = "10000";
/// Widest window the exchange accepts; a larger request is clamped, not sent.
pub const MAX_ACCESS_WINDOW_MS: u64 = 60_000;

/// What every mutation attempt on a paper client answers. Written once, so the
/// refusal an operator reads is the refusal the code implements.
pub const PAPER_ORDER_REFUSAL: &str =
    "Bitvavo has no demo server; live orders require LiveAuthorization";

/// Candle intervals Bitvavo serves. Anything else is refused before a request,
/// because the exchange answers a bad interval with an unhelpful 400.
pub const CANDLE_INTERVALS: [&str; 13] = [
    "1m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w", "1M",
];

/// Most candles one request may ask for.
pub const MAX_CANDLE_LIMIT: usize = 1000;
/// Largest history page the exchange answers in one call.
const HISTORY_PAGE_MAX: usize = 1000;

const DEFAULT_RATE_LIMIT_WAIT_SECS: u64 = 60;
const TICKER_PRICE_PATH: &str = "/ticker/price";
/// `cancel_order` and `get_order` carry only an order id, while Bitvavo requires the
/// market as well. Markets of orders this client has seen are remembered here.
const MARKET_MEMORY_LIMIT: usize = 512;

/// API key and secret. The values are private and never displayed.
#[derive(Clone)]
pub struct BitvavoCredentials {
    api_key: String,
    api_secret: String,
}

impl BitvavoCredentials {
    pub fn new(api_key: impl Into<String>, api_secret: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            api_secret: api_secret.into(),
        }
    }

    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    /// The signing key, reachable inside this module only, so it can never be
    /// formatted into a message.
    fn secret(&self) -> &str {
        &self.api_secret
    }

    fn is_usable(&self) -> bool {
        !self.api_key.trim().is_empty() && !self.api_secret.trim().is_empty()
    }

    /// Read both values from an environment-like lookup, trimmed.
    pub fn from_env_with(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let credentials = Self::new(lookup(API_KEY_ENV)?.trim(), lookup(API_SECRET_ENV)?.trim());
        credentials.is_usable().then_some(credentials)
    }

    /// Read `<dir>/bitvavo-api-key` and `<dir>/bitvavo-api-secret`, trimming the
    /// newline a text editor leaves at the end.
    pub fn from_directory(dir: &Path) -> Result<Self> {
        let read = |name: &str| -> Result<String> {
            let path = dir.join(name);
            std::fs::read_to_string(&path)
                .map_err(|error| BrokerError::Credentials(format!("{}: {error}", path.display())))
                .map(|text| text.trim().to_string())
        };
        let credentials = Self::new(read(API_KEY_FILE)?, read(API_SECRET_FILE)?);
        if credentials.is_usable() {
            Ok(credentials)
        } else {
            Err(BrokerError::Credentials(format!(
                "the secret files in {} are empty",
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
        let mut tried = Vec::new();
        if let Some(credentials) = Self::from_env_with(|name| env_lookup(name)) {
            return Ok(credentials);
        }
        tried.push(format!("{API_KEY_ENV} and {API_SECRET_ENV}"));

        match xdg_runtime_dir {
            Some(runtime) => {
                let dir = runtime.join(XDG_SECRETS_SUBDIR);
                match Self::from_directory(&dir) {
                    Ok(credentials) => return Ok(credentials),
                    Err(error) => tried.push(format!("{} ({error})", dir.display())),
                }
            }
            None => tried.push("$XDG_RUNTIME_DIR (not set)".to_string()),
        }

        if let Some(dir) = explicit_dir {
            match Self::from_directory(dir) {
                Ok(credentials) => return Ok(credentials),
                Err(error) => tried.push(format!("{} ({error})", dir.display())),
            }
        }

        Err(BrokerError::Credentials(format!(
            "no Bitvavo credentials found; tried {}",
            tried.join(", ")
        )))
    }

    /// `discover` against the real process environment.
    pub fn load(explicit_dir: Option<&Path>) -> Result<Self> {
        let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
        Self::discover(
            |name| std::env::var(name).ok(),
            xdg.as_deref(),
            explicit_dir,
        )
    }
}

impl fmt::Debug for BitvavoCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BitvavoCredentials")
            .field("api_key", &"[REDACTED]")
            .field("api_secret", &"[REDACTED]")
            .finish()
    }
}

impl fmt::Display for BitvavoCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BitvavoCredentials([REDACTED])")
    }
}

/// The best bid and offer of one market at one instant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookQuote {
    pub market: String,
    pub bid: f64,
    pub ask: f64,
    pub bid_size: f64,
    pub ask_size: f64,
    /// Quoted spread in basis points of the mid. `None` for a crossed or empty
    /// book, which is the honest answer rather than a flattering zero.
    pub spread_bps: Option<f64>,
    pub as_of: DateTime<Utc>,
}

impl BookQuote {
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) / 2.0
    }
}

/// Lowercase hex of `HMAC-SHA256(secret, message)`, in pure Rust.
fn hmac_sha256_hex(secret: &str, message: &str) -> Result<String> {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).map_err(|_| {
        BrokerError::Credentials("the API secret cannot be used as an HMAC key".to_string())
    })?;
    mac.update(message.as_bytes());
    Ok(to_lower_hex(&mac.finalize().into_bytes()))
}

fn to_lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[usize::from(byte >> 4)] as char);
        out.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    out
}

/// The value Bitvavo expects in `Bitvavo-Access-Signature`: lowercase hex of
/// HMAC-SHA256 over `{timestamp_ms}{METHOD}/v2{path_with_query}{body}`.
///
/// `path_with_query` starts with `/` and carries the query exactly as it will be
/// sent; `body` is the exact request body, empty when there is none.
pub fn signature(
    secret: &str,
    timestamp_ms: i64,
    method: &str,
    path_with_query: &str,
    body: &str,
) -> Result<String> {
    hmac_sha256_hex(
        secret,
        &format!("{timestamp_ms}{method}/v2{path_with_query}{body}"),
    )
}

/// Percent-encode everything outside the unreserved set, so a value that lands in a
/// signed path can never change the string that was signed.
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(*byte))
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

fn join_query(path: &str, query: &[(&str, String)]) -> String {
    if query.is_empty() {
        return path.to_string();
    }
    let pairs: Vec<String> = query
        .iter()
        .map(|(key, value)| format!("{}={}", percent_encode(key), percent_encode(value)))
        .collect();
    format!("{}?{}", path, pairs.join("&"))
}

/// `^[A-Z0-9]+-[A-Z0-9]+$`, upper-cased. Validating before a string reaches a URL
/// path is what stops a symbol from a config file redirecting the request.
pub fn normalize_market(market: &str) -> Result<String> {
    let candidate = market.trim().to_ascii_uppercase();
    let valid = match candidate.split_once('-') {
        Some((base, quote)) => {
            !base.is_empty()
                && !quote.is_empty()
                && !quote.contains('-')
                && base.chars().all(|ch| ch.is_ascii_alphanumeric())
                && quote.chars().all(|ch| ch.is_ascii_alphanumeric())
        }
        None => false,
    };
    if valid {
        Ok(candidate)
    } else {
        Err(BrokerError::Refused(format!(
            "'{market}' is not a Bitvavo market; expected a pair like BTC-EUR"
        )))
    }
}

/// The quote currency of a market, `EUR` for `BTC-EUR`. Expects a market in the
/// uppercase shape [`normalize_market`] produces.
pub fn market_quote_currency(market: &str) -> Option<&str> {
    market
        .rsplit_once('-')
        .map(|(_, quote)| quote)
        .filter(|quote| !quote.is_empty())
}

/// True for `<ASSET>-EUR` markets, the only ones this venue prices and trades.
pub fn is_eur_market(market: &str) -> bool {
    match normalize_market(market) {
        Ok(normalized) => normalized.ends_with("-EUR"),
        Err(_) => false,
    }
}

/// Tolerant readers for a payload documented as decimal strings.
fn decimal_at(value: &Value) -> Option<f64> {
    match value {
        Value::String(text) => text.trim().parse::<f64>().ok(),
        Value::Number(number) => number.as_f64(),
        _ => None,
    }
}

fn whole_at(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_f64().map(|number| number as i64))
        .or_else(|| {
            value
                .as_str()
                .and_then(|text| text.trim().parse::<i64>().ok())
        })
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn decimal_of(value: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .filter_map(|key| value.get(*key))
        .find_map(decimal_at)
        .and_then(finite)
}

fn whole_of(value: &Value, keys: &[&str]) -> Option<i64> {
    keys.iter()
        .filter_map(|key| value.get(*key))
        .find_map(whole_at)
}

fn string_of(value: &Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .filter_map(|key| value.get(*key))
        .find_map(|found| {
            found
                .as_str()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
                .or_else(|| found.as_i64().map(|number| number.to_string()))
        })
}

fn first_entry(value: &Value) -> Option<&Value> {
    match value {
        Value::Object(_) => Some(value),
        Value::Array(items) => items.first(),
        _ => None,
    }
}

/// The list a read-only route answered with, or a decode error naming the route.
fn list_rows(value: &Value, path: &str) -> Result<Vec<Value>> {
    match value {
        Value::Array(items) => Ok(items.clone()),
        Value::Null => Ok(Vec::new()),
        other => Err(BrokerError::Decode(format!(
            "{path} should answer with a list, got {}",
            short_type(other)
        ))),
    }
}

fn millis_to_datetime(millis: Option<i64>) -> Option<DateTime<Utc>> {
    millis.and_then(DateTime::from_timestamp_millis)
}

fn truncate(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let mut cut = limit;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}…", &text[..cut])
}

fn short_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Bitvavo order statuses are `new`, `awaitingTrigger`, `partiallyFilled`, `filled`,
/// `canceled` and `expired`. `expired` is terminal with nothing filled, so it reads
/// as `Cancelled`; anything unrecognised is judged on quantity alone and keeps its
/// raw text in `status_message`.
fn map_order_state(raw: &str, filled: f64, requested: f64) -> OrderState {
    let normalized = raw.trim().to_ascii_lowercase().replace([' ', '-', '_'], "");
    match normalized.as_str() {
        "filled" | "completed" => OrderState::Filled,
        "partiallyfilled" | "partial" => OrderState::PartiallyFilled,
        "canceled" | "cancelled" | "expired" | "deleted" => OrderState::Cancelled,
        "rejected" | "denied" => OrderState::Rejected,
        "new" | "awaitingtrigger" | "open" | "pending" | "placed" => OrderState::Pending,
        _ if requested > 0.0 && filled >= requested => OrderState::Filled,
        _ if filled > 0.0 => OrderState::PartiallyFilled,
        _ => OrderState::Pending,
    }
}

/// Decimal text for Bitvavo's string-typed amounts: fixed notation, at most twelve
/// decimals where the exchange needs eight, no trailing zeros.
fn decimal_text(value: f64) -> String {
    trim_decimals(format!("{value:.12}"))
}

/// Drop the padding of a fixed-notation decimal string. This is how a price or an amount
/// loses the zeros its precision added, and it works on the text rather than re-printing
/// the parsed number because a value like 43562.4 is not exactly representable and would
/// come back with the float's own noise in the twelfth decimal.
fn trim_decimals(text: String) -> String {
    let mut text = text;
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    if text == "-0" {
        return "0".to_string();
    }
    text
}

/// How Bitvavo publishes one market's rounding.
///
/// Since v2.12.0 `pricePrecision` is always `null` and prices are validated against
/// `tickSize` instead, so a price is snapped to that step rather than to a decimal count,
/// while an amount and a quote amount keep their own decimal counts.
#[derive(Clone, Copy, Debug)]
struct MarketPrecision {
    /// `tickSize`: the multiple a price has to land on, if the market states one at all.
    tick: Option<Tick>,
    /// `quantityDecimals`: how finely an amount of the base currency may be cut.
    quantity: u32,
    /// `notionalDecimals`: how finely an amount of the price currency may be cut.
    notional: u32,
}

/// A documented price step: the multiple itself, and the decimals it is written with.
#[derive(Clone, Copy, Debug)]
struct Tick {
    step: f64,
    decimals: u32,
}

impl Tick {
    /// Read a `tickSize` decimal string. The decimals come from the step itself rather
    /// than from the text, so `"0.00010000"` is the four-decimal step it means.
    fn parse(text: &str) -> Option<Self> {
        let step: f64 = text.trim().parse().ok()?;
        if !step.is_finite() || step <= 0.0 {
            return None;
        }
        let decimals = decimal_text(step)
            .split('.')
            .nth(1)
            .map_or(0, |tail| tail.chars().count());
        Some(Self {
            step,
            decimals: decimals as u32,
        })
    }
}

impl MarketPrecision {
    /// A price on this market's tick. A market that states no `tickSize` is a refusal
    /// rather than a guess: without the step there is no way to know what price the
    /// exchange would take, and an order placed at an invented rounding is not the order
    /// the strategy asked for.
    fn price(&self, value: f64, what: &str, market: &str) -> Result<String> {
        match self.tick {
            Some(tick) => priced(value, tick, what, market),
            None => Err(BrokerError::Refused(format!(
                "{market}: Bitvavo lists no tickSize for it, so a {what} cannot be rounded to a \
                 price the exchange would accept ({market} was not sent)"
            ))),
        }
    }
}

/// Precision assumed for a market that lists itself without saying. Eight decimals is
/// the widest Bitvavo ever allows, so nothing a market accepts is refused for it.
const FALLBACK_PRECISION: u32 = 8;

/// Rounding an amount or a price to the market's precision may not move it further than
/// this fraction of itself. Past that the order on the exchange is not the order the
/// strategy asked for, so it is refused instead.
const MAX_ROUNDING_DRIFT: f64 = 0.005;

/// Amounts and prices are sent at the market's own precision, as fixed decimal strings.
///
/// Exponent form is never produced: the value is printed positionally at the market's
/// decimal count and read back, so `1.2e-7` on a market that takes five decimals is a
/// refusal rather than a silent `0`.
fn sized(value: f64, decimals: u32, what: &str, market: &str) -> Result<String> {
    positive(value, what, market)?;
    fit(value, value, decimals, what, market)
}

/// A price on the market's tick: the nearest multiple of `tickSize`, printed with the
/// tick's own decimals. The drift limit is measured from the price the strategy asked for,
/// not from the tick it was snapped to, because a step coarse enough to move the order is a
/// refusal and not a rounding.
fn priced(value: f64, tick: Tick, what: &str, market: &str) -> Result<String> {
    positive(value, what, market)?;
    let snapped = (value / tick.step).round() * tick.step;
    fit(value, snapped, tick.decimals, what, market)
}

/// Refuse a value the exchange could never take: an amount or price must be positive.
fn positive(value: f64, what: &str, market: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(BrokerError::Refused(format!(
            "{market}: a {what} of '{}' is not a positive amount",
            decimal_text(value)
        )));
    }
    Ok(())
}

/// Print `snapped` at `decimals` and refuse it if that moved `value` too far.
fn fit(value: f64, snapped: f64, decimals: u32, what: &str, market: &str) -> Result<String> {
    let decimals = decimals.min(FALLBACK_PRECISION) as usize;
    let rounded_text = format!("{:.1$}", snapped, decimals);
    let rounded: f64 = rounded_text
        .parse()
        .map_err(|error: std::num::ParseFloatError| {
            BrokerError::Decode(format!(
                "{market}: {what} '{rounded_text}' does not read back: {error}"
            ))
        })?;
    let drift = (rounded - value).abs();
    if rounded <= 0.0 || drift > value * MAX_ROUNDING_DRIFT {
        return Err(BrokerError::Refused(format!(
            "{market}: a {what} of {} would have to be sent as {rounded_text}, which moves it \
             by {}% — past the {}% this client will round",
            decimal_text(value),
            decimal_text(drift / value * 100.0),
            decimal_text(MAX_ROUNDING_DRIFT * 100.0)
        )));
    }
    Ok(trim_decimals(rounded_text))
}

/// The `orderType` Bitvavo answers to, per order type this crate speaks.
fn order_type_route(order_type: OrderType) -> &'static str {
    match order_type {
        OrderType::Limit => "limit",
        OrderType::Market => "market",
        OrderType::Stop => "stopLoss",
        OrderType::StopLimit => "stopLossLimit",
        OrderType::TakeProfit => "takeProfit",
        OrderType::TakeProfitLimit => "takeProfitLimit",
    }
}

/// `GET /markets` as a lookup table. A market that is absent from the reply stays
/// absent: an unlisted market has no precision to honour, and inventing one would put an
/// order on an instrument nobody checked.
///
/// `pricePrecision` is not read at all. Bitvavo v2.12.0 answers with `null` there and
/// validates prices against `tickSize`, so a client that rounded by the old field would
/// send prices the exchange rejects.
fn market_precisions(value: &Value) -> BTreeMap<String, MarketPrecision> {
    let mut table = BTreeMap::new();
    let Some(rows) = value.as_array() else {
        return table;
    };
    for row in rows {
        let Some(symbol) = string_of(row, &["symbol", "market"]) else {
            continue;
        };
        let digits = |keys: &[&str]| {
            whole_of(row, keys)
                .filter(|value| (0..=FALLBACK_PRECISION as i64).contains(value))
                .map(|value| value as u32)
                .unwrap_or(FALLBACK_PRECISION)
        };
        table.insert(
            symbol.to_ascii_uppercase(),
            MarketPrecision {
                tick: string_of(row, &["tickSize"]).and_then(|text| Tick::parse(&text)),
                quantity: digits(&["quantityDecimals", "quantityPrecision"]),
                notional: digits(&["notionalDecimals", "notionalPrecision"]),
            },
        );
    }
    table
}

/// How long to wait after a 429. A `retry-after` wins, then the documented
/// `bitvavo-ratelimit-resetat` epoch in milliseconds; an exhausted quota with no
/// reset header means the window is closing, so one second is enough.
fn retry_after_secs(response: &reqwest::Response) -> u64 {
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    if let Some(seconds) = header("retry-after").and_then(|value| value.parse::<u64>().ok()) {
        return seconds;
    }
    if let Some(reset_at) =
        header("bitvavo-ratelimit-resetat").and_then(|value| value.parse::<i64>().ok())
    {
        return ((reset_at - Utc::now().timestamp_millis()) / 1000).clamp(0, 3600) as u64;
    }
    if rate_limit_remaining(response) == Some(0) {
        return 1;
    }
    DEFAULT_RATE_LIMIT_WAIT_SECS
}

/// Remaining quota advertised by Bitvavo, for notes that carry no secret.
pub fn rate_limit_remaining(response: &reqwest::Response) -> Option<u64> {
    response
        .headers()
        .get("bitvavo-ratelimit-remaining")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

/// Which market each order id belongs to, in insertion order and bounded, so the
/// id-only trait methods can build the route Bitvavo wants without guessing.
#[derive(Default)]
struct MarketMemory {
    seen: VecDeque<(String, String)>,
}

impl MarketMemory {
    fn remember(&mut self, order_id: &str, market: &str) {
        self.seen.retain(|(id, _)| id != order_id);
        self.seen
            .push_back((order_id.to_string(), market.to_string()));
        while self.seen.len() > MARKET_MEMORY_LIMIT {
            self.seen.pop_front();
        }
    }

    fn market_of(&self, order_id: &str) -> Option<String> {
        self.seen
            .iter()
            .rev()
            .find(|(id, _)| id == order_id)
            .map(|(_, market)| market.clone())
    }
}

/// Order ids that reach a URL: nothing that could change the route.
fn is_safe_order_id(order_id: &str) -> bool {
    !order_id.trim().is_empty()
        && order_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
}

/// One row of a candle response, in either documented shape.
struct CandleRow {
    timestamp: Option<i64>,
    open: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
    close: Option<f64>,
    volume: Option<f64>,
}

fn row_from_object(item: &Value) -> CandleRow {
    CandleRow {
        timestamp: whole_of(item, &["timestamp", "time"]),
        open: decimal_of(item, &["open"]),
        high: decimal_of(item, &["high"]),
        low: decimal_of(item, &["low"]),
        close: decimal_of(item, &["close"]),
        volume: decimal_of(item, &["volume"]),
    }
}

/// `[timestamp, open, high, low, close, volume]`, the tuple form v2 answers with.
fn row_from_tuple(item: &Value) -> Option<CandleRow> {
    let parts = item.as_array()?;
    if parts.len() != 6 {
        return None;
    }
    Some(CandleRow {
        timestamp: parts.first().and_then(whole_at),
        open: parts.get(1).and_then(decimal_at),
        high: parts.get(2).and_then(decimal_at),
        low: parts.get(3).and_then(decimal_at),
        close: parts.get(4).and_then(decimal_at),
        volume: parts.get(5).and_then(decimal_at),
    })
}

/// REST adapter for Bitvavo v2.
pub struct BitvavoClient {
    http: reqwest::Client,
    base_url: String,
    mode: ExecutionMode,
    credentials: Option<BitvavoCredentials>,
    access_window: String,
    markets: Mutex<MarketMemory>,
    operator_id: Option<i64>,
    precisions: Mutex<Option<BTreeMap<String, MarketPrecision>>>,
}

impl fmt::Debug for BitvavoClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BitvavoClient")
            .field("base_url", &self.base_url)
            .field("mode", &self.mode)
            .field("credentials", &"[REDACTED]")
            .field("access_window", &self.access_window)
            .finish()
    }
}

impl BitvavoClient {
    /// Public market data only: no key, no signing, no order mutation.
    pub fn public() -> Self {
        Self::build(BITVAVO_BASE_URL, ExecutionMode::Backtest, None)
    }

    /// Read-only client for `PAPER`. Market data and account reads work; placing and
    /// cancelling are refused before a request is built, because Bitvavo has no demo
    /// environment to send an order to.
    pub fn paper(credentials: BitvavoCredentials) -> Self {
        Self::build(BITVAVO_BASE_URL, ExecutionMode::Paper, Some(credentials))
    }

    /// The only constructor that can submit or cancel a real order. The token comes
    /// from a policy that passed `validate_for_mode(Live)`, so this path cannot be
    /// reached by editing a flag in a config file.
    pub fn live(credentials: BitvavoCredentials, authorization: LiveAuthorization) -> Self {
        let _ = authorization.endpoint();
        Self::build(BITVAVO_BASE_URL, ExecutionMode::Live, Some(credentials))
    }

    fn build(base_url: &str, mode: ExecutionMode, credentials: Option<BitvavoCredentials>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("a client configured with only a timeout always builds"),
            base_url: base_url.trim_end_matches('/').to_string(),
            mode,
            credentials,
            access_window: DEFAULT_ACCESS_WINDOW_MS.to_string(),
            markets: Mutex::new(MarketMemory::default()),
            operator_id: None,
            precisions: Mutex::new(None),
        }
    }

    /// Point the client at another host, for tests and reverse proxies. The signed
    /// string keeps its `/v2` prefix, which is what Bitvavo signs.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn mode(&self) -> ExecutionMode {
        self.mode
    }

    /// Set the allowed clock skew, clamped to the documented maximum.
    pub fn with_access_window_ms(mut self, window_ms: u64) -> Self {
        self.access_window = window_ms.min(MAX_ACCESS_WINDOW_MS).to_string();
        self
    }

    /// Name the account that owns an order. Bitvavo requires an integer `operatorId`
    /// on `POST /order`, so a client built without one refuses every placement locally
    /// rather than sending a body the exchange rejects: the operator, not the venue,
    /// decides which account the strategy trades.
    pub fn with_operator_id(mut self, operator_id: i64) -> Self {
        self.operator_id = Some(operator_id);
        self
    }

    /// Build one request. `signed` routes get the four `Bitvavo-Access-*` headers over
    /// the exact method, path, query and body bytes that are about to go out; public
    /// market data deliberately goes out bare, so a skewed local clock can never turn
    /// a quote read into an authentication failure.
    fn builder(
        &self,
        method: &reqwest::Method,
        path_with_query: &str,
        body: Option<&str>,
        signed: bool,
    ) -> Result<reqwest::RequestBuilder> {
        let url = format!("{}{path_with_query}", self.base_url);
        let mut request = self
            .http
            .request(method.clone(), &url)
            .header(reqwest::header::ACCEPT, "application/json");

        if signed {
            let credentials = self.credentials.as_ref().ok_or_else(|| {
                BrokerError::Credentials(format!("{path_with_query} needs Bitvavo credentials"))
            })?;
            let timestamp = Utc::now().timestamp_millis();
            let signature = signature(
                credentials.secret(),
                timestamp,
                method.as_str(),
                path_with_query,
                body.unwrap_or_default(),
            )?;
            request = request
                .header(HEADER_KEY, credentials.api_key())
                .header(HEADER_SIGNATURE, signature)
                .header(HEADER_TIMESTAMP, timestamp.to_string())
                .header(HEADER_WINDOW, self.access_window.as_str());
        }
        if let Some(body) = body {
            request = request
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_string());
        }
        Ok(request)
    }

    /// Status, rate limit and payload, the same way for every route.
    async fn read(response: reqwest::Response, path_with_query: &str) -> Result<Value> {
        let status = response.status();
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Err(BrokerError::RateLimited {
                retry_after_secs: retry_after_secs(&response),
            });
        }
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(BrokerError::Status {
                status: status.as_u16(),
                path: path_with_query.to_string(),
                body: truncate(&text, 512),
            });
        }
        let text = response.text().await.map_err(BrokerError::Transport)?;
        if text.trim().is_empty() {
            return Ok(Value::Null);
        }
        serde_json::from_str(&text).map_err(|error| {
            BrokerError::Decode(format!("cannot decode {path_with_query}: {error}"))
        })
    }

    /// One request.
    async fn send(
        &self,
        method: reqwest::Method,
        path_with_query: &str,
        body: Option<String>,
        signed: bool,
    ) -> Result<Value> {
        let response = self
            .builder(&method, path_with_query, body.as_deref(), signed)?
            .send()
            .await
            .map_err(BrokerError::Transport)?;
        Self::read(response, path_with_query).await
    }

    /// `POST /order`, sent exactly once. Bitvavo accepts the same `clientOrderId`
    /// twice and has no dedupe that survives a lost answer, so a request whose reply
    /// never arrived is reported as unknown instead of retried: a retry would be a
    /// second order the owner never approved.
    async fn post_order(&self, body: String, client_order_id: &str) -> Result<Value> {
        let response = match self
            .builder(&reqwest::Method::POST, "/order", Some(&body), true)?
            .send()
            .await
        {
            Ok(response) => response,
            // Nothing reached the exchange, so nothing can have been placed.
            Err(error) if error.is_connect() => return Err(BrokerError::Transport(error)),
            // A timeout, a reset after the request was written, anything else: Bitvavo has
            // no dedupe that survives a lost answer, so the order may exist and a resend
            // would place a second one nobody approved.
            Err(_) => return Err(order_fate_unknown(client_order_id)),
        };
        if response.status().is_server_error() {
            // The exchange was unhappy after the request arrived; it may still have taken it.
            return Err(order_fate_unknown(client_order_id));
        }
        // A refusal (4xx) or a rate limit is an answer that says no, so it stays itself.
        // Anything `read` reports beyond that — a truncated body, an undecodable payload —
        // happened after the POST was sent, so the fate is unknown.
        Self::read(response, "/order")
            .await
            .map_err(|error| match error {
                BrokerError::Status { .. } | BrokerError::RateLimited { .. } => error,
                _ => order_fate_unknown(client_order_id),
            })
    }

    /// Unsigned GET: public routes need no key, and sending one would only add a
    /// signature to a request that must not depend on it.
    async fn get_public(&self, path_with_query: &str) -> Result<Value> {
        self.send(reqwest::Method::GET, path_with_query, None, false)
            .await
    }

    /// GET on a signed route. Bitvavo signs the query as part of the path, so both
    /// are assembled here and never re-encoded apart afterwards.
    async fn get_signed(&self, path: &str, query: &[(&str, String)]) -> Result<Value> {
        self.send(reqwest::Method::GET, &join_query(path, query), None, true)
            .await
    }

    fn remember(&self, order_id: &str, market: &str) {
        if order_id.trim().is_empty() || market.is_empty() {
            return;
        }
        let mut markets = self
            .markets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        markets.remember(order_id, market);
    }

    /// The market of an order: from this client's own submissions first, then from
    /// the exchange's open order list. Never guessed.
    async fn market_for_order(&self, order_id: &str) -> Option<String> {
        let remembered = self
            .markets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .market_of(order_id);
        if remembered.is_some() {
            return remembered;
        }
        let value = self.get_signed("/ordersOpen", &[]).await.ok()?;
        let found = list_rows(&value, "/ordersOpen")
            .ok()?
            .iter()
            .find(|item| string_of(item, &["orderId", "id"]).is_some_and(|id| id == order_id))
            .and_then(|item| string_of(item, &["market", "term"]))?;
        self.remember(order_id, &found);
        Some(found)
    }

    fn parse_order(
        &self,
        value: Value,
        path: &str,
        default_at: DateTime<Utc>,
    ) -> Result<OrderStatus> {
        let object = match value {
            Value::Object(map) => Value::Object(map),
            Value::Array(mut items) => items
                .pop()
                .ok_or_else(|| BrokerError::Decode(format!("{path} returned no order")))?,
            Value::Null => return Err(BrokerError::Decode(format!("{path} returned no order"))),
            other => {
                return Err(BrokerError::Decode(format!(
                    "{path} should answer with an order, got {}",
                    short_type(&other)
                )));
            }
        };

        let order_id = string_of(&object, &["orderId", "id"]).ok_or_else(|| {
            BrokerError::Decode(format!("{path} returned an order without an id"))
        })?;
        let symbol = string_of(&object, &["market", "term"]).unwrap_or_default();
        if normalize_market(&symbol).is_ok() {
            self.remember(&order_id, &symbol);
        }
        let side = match string_of(&object, &["side"])
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("buy") => Side::Buy,
            Some("sell") => Side::Sell,
            _ => {
                return Err(BrokerError::Decode(format!(
                    "{path} returned order {order_id} without a side"
                )));
            }
        };
        let requested = decimal_of(&object, &["amount", "amountOriginal", "quantity"])
            .filter(|quantity| *quantity > 0.0)
            .unwrap_or(0.0);
        let remaining = decimal_of(&object, &["amountRemaining", "remaining"])
            .filter(|value| *value >= 0.0)
            .unwrap_or(0.0);
        let filled = match decimal_of(&object, &["filledAmount", "filledQuantity"]) {
            Some(filled) if requested > 0.0 => filled.clamp(0.0, requested),
            Some(filled) => filled.max(0.0),
            None if requested > 0.0 => (requested - remaining).clamp(0.0, requested),
            None => 0.0,
        };
        let raw_status = string_of(&object, &["status", "state"]).unwrap_or_default();
        let created_at = millis_to_datetime(whole_of(
            &object,
            &["created", "timestampCreated", "timestamp"],
        ));
        let updated_at =
            millis_to_datetime(whole_of(&object, &["updated", "timestampUpdated"])).or(created_at);
        let order_type = match string_of(&object, &["orderType", "type"])
            .as_deref()
            .map(|raw| raw.to_ascii_lowercase().replace([' ', '-', '_'], ""))
            .as_deref()
        {
            Some("market") => OrderType::Market,
            Some("stoploss") => OrderType::Stop,
            Some("stoplosslimit") => OrderType::StopLimit,
            Some("takeprofit") => OrderType::TakeProfit,
            Some("takeprofitlimit") => OrderType::TakeProfitLimit,
            _ => OrderType::Limit,
        };

        Ok(OrderStatus {
            order_id,
            client_order_id: string_of(&object, &["clientOrderId", "clientId"]),
            time_validity: match string_of(&object, &["timeInForce", "timeValidity"])
                .as_deref()
                .map(str::to_ascii_uppercase)
                .as_deref()
            {
                Some("GTC") => TimeValidity::Gtc,
                _ => TimeValidity::Day,
            },
            // A Bitvavo market settles in its own quote currency, EUR here.
            currency: market_quote_currency(&symbol).unwrap_or("EUR").to_string(),
            symbol,
            side,
            order_type,
            requested_quantity: requested,
            filled_quantity: filled,
            limit_price: decimal_of(&object, &["price", "limitPrice"]),
            // Bitvavo calls a stop or take-profit trigger `triggerAmount`; a plain limit
            // or market order has none and reports `None` rather than a borrowed price.
            stop_price: decimal_of(&object, &["triggerAmount", "stopPrice"]),
            average_fill_price: decimal_of(&object, &["avgPrice", "averageFillPrice"]),
            state: map_order_state(&raw_status, filled, requested),
            status_message: (!raw_status.trim().is_empty()).then_some(raw_status),
            created_at: created_at.unwrap_or(default_at),
            updated_at: updated_at.unwrap_or(default_at),
        })
    }

    /// `GET /balance` verbatim: a list of `{symbol, available, inOrder}` rows.
    /// Read-only, and the account `bitvavo-balance` prints.
    pub async fn balances(&self) -> Result<Vec<Value>> {
        list_rows(&self.get_signed("/balance", &[]).await?, "/balance")
    }

    /// `GET /ordersOpen` in full, including terminal rows the exchange still reports.
    async fn open_order_list(&self) -> Result<Vec<OrderStatus>> {
        list_rows(&self.get_signed("/ordersOpen", &[]).await?, "/ordersOpen")?
            .into_iter()
            .map(|row| self.parse_order(row, "/ordersOpen", Utc::now()))
            .collect()
    }

    /// EUR price of every asset held, from the public ticker. An asset that cannot
    /// be priced contributes nothing to a total rather than a guessed number.
    pub async fn euro_prices(&self) -> Vec<(String, f64)> {
        let Ok(value) = self.get_public(TICKER_PRICE_PATH).await else {
            return Vec::new();
        };
        let Ok(rows) = list_rows(&value, TICKER_PRICE_PATH) else {
            return Vec::new();
        };
        rows.iter()
            .filter_map(|row| {
                let market = string_of(row, &["market", "term"])?;
                let asset = market.strip_suffix("-EUR")?;
                let price = decimal_of(row, &["price"])?;
                (price > 0.0).then(|| (asset.to_ascii_uppercase(), price))
            })
            .collect()
    }

    /// Gate for the two routes that move money. Runs before any request is built.
    fn require_live(&self, action: &str) -> Result<()> {
        match self.mode {
            ExecutionMode::Live => Ok(()),
            ExecutionMode::Paper | ExecutionMode::Backtest => Err(BrokerError::Refused(format!(
                "{PAPER_ORDER_REFUSAL} ({action} was not sent)"
            ))),
        }
    }

    /// `GET /markets`, once per client and then cached: no order may be rounded by a
    /// precision this client has not read from the venue, and asking on every order
    /// would spend the rate limit that trading needs.
    ///
    /// A market missing from the cached table is refused. The lookup never re-fetches,
    /// so a client that has already asked knows the market is not listed.
    async fn market_precision(&self, market: &str) -> Result<MarketPrecision> {
        let cached = self
            .precisions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|table| table.get(market).copied());
        if let Some(precision) = cached {
            return Ok(precision);
        }
        if self.table_is_cached() {
            return Err(BrokerError::Refused(format!(
                "{market} is not a market Bitvavo lists, so it has no precision to honour"
            )));
        }
        let value = self.get_public("/markets").await?;
        if !value.is_array() {
            return Err(BrokerError::Decode(format!(
                "expected /markets to answer with an array, got {}",
                short_type(&value)
            )));
        }
        let table = market_precisions(&value);
        let precision = table.get(market).copied();
        *self
            .precisions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(table);
        precision.ok_or_else(|| {
            BrokerError::Refused(format!(
                "{market} is not a market Bitvavo lists, so it has no precision to honour"
            ))
        })
    }

    fn table_is_cached(&self) -> bool {
        self.precisions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// `GET /time`: the exchange clock in epoch milliseconds.
    pub async fn server_time_ms(&self) -> Result<i64> {
        let value = self.get_public("/time").await?;
        whole_of(&value, &["time", "serverTime"]).ok_or_else(|| {
            BrokerError::Decode("expected /time to answer with a numeric 'time'".to_string())
        })
    }

    /// `GET /ticker/book?market=...`: best bid and offer with sizes and spread.
    pub async fn ticker_book(&self, market: &str) -> Result<BookQuote> {
        let market = normalize_market(market)?;
        let value = self
            .get_public(&join_query("/ticker/book", &[("market", market.clone())]))
            .await?;
        let entry = first_entry(&value).ok_or_else(|| {
            BrokerError::Decode(format!("/ticker/book returned no book for {market}"))
        })?;
        let bid = decimal_of(entry, &["bid"]).ok_or_else(|| {
            BrokerError::Decode(format!("/ticker/book bid for {market} is not a price"))
        })?;
        let ask = decimal_of(entry, &["ask"]).ok_or_else(|| {
            BrokerError::Decode(format!("/ticker/book ask for {market} is not a price"))
        })?;
        if bid <= 0.0 || ask <= 0.0 {
            return Err(BrokerError::Decode(format!(
                "/ticker/book for {market} quotes a non-positive price (bid {bid}, ask {ask})"
            )));
        }
        Ok(BookQuote {
            market: string_of(entry, &["market", "term"]).unwrap_or(market),
            bid,
            ask,
            bid_size: decimal_of(entry, &["bidSize", "bid_size"]).unwrap_or(0.0),
            ask_size: decimal_of(entry, &["askSize", "ask_size"]).unwrap_or(0.0),
            spread_bps: MarketObservation::spread_bps_from_quote(bid, ask).and_then(finite),
            as_of: millis_to_datetime(whole_of(entry, &["timestamp"])).unwrap_or_else(Utc::now),
        })
    }

    /// `GET /{market}/candles?interval=...&limit=...`, oldest bar first.
    ///
    /// Bitvavo answers newest-first, and a candle it cannot price is skipped rather
    /// than archived, which is the same gate `yahoo` applies to chart bars.
    pub async fn candles(&self, market: &str, interval: &str, limit: usize) -> Result<Vec<Bar>> {
        let market = normalize_market(market)?;
        if !CANDLE_INTERVALS.contains(&interval) {
            return Err(BrokerError::Refused(format!(
                "'{interval}' is not a Bitvavo candle interval; expected one of {}",
                CANDLE_INTERVALS.join(", ")
            )));
        }
        if limit == 0 || limit > MAX_CANDLE_LIMIT {
            return Err(BrokerError::Refused(format!(
                "a candle limit must be between 1 and {MAX_CANDLE_LIMIT}, got {limit}"
            )));
        }
        // `BTC-EUR` prices in euro; a quote asset that is not a currency code (USDT)
        // is left off rather than written into a field that rejects it.
        let currency = market_quote_currency(&market)
            .filter(|quote| is_currency_code(quote))
            .map(str::to_string);

        let value = self
            .get_public(&join_query(
                &format!("/{market}/candles"),
                &[
                    ("interval", interval.to_string()),
                    ("limit", limit.to_string()),
                ],
            ))
            .await?;
        let rows = match &value {
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::Object(_) => Some(row_from_object(item)),
                    other => row_from_tuple(other),
                })
                .collect::<Vec<_>>(),
            Value::Null => Vec::new(),
            other => {
                return Err(BrokerError::Decode(format!(
                    "candles should answer with a list, got {}",
                    short_type(other)
                )))
            }
        };

        let mut bars = Vec::with_capacity(rows.len());
        for row in rows.into_iter().flatten() {
            let (Some(open), Some(high), Some(low), Some(close)) =
                (row.open, row.high, row.low, row.close)
            else {
                continue;
            };
            let Some(at) = millis_to_datetime(row.timestamp) else {
                continue;
            };
            let bar = Bar::new(
                market.clone(),
                at,
                open,
                high,
                low,
                close,
                row.volume.unwrap_or(0.0),
                currency.clone(),
            );
            if bar.validate().is_ok() {
                bars.push(bar);
            }
        }
        bars.sort_by_key(|bar| bar.timestamp);
        Ok(bars)
    }
}

#[async_trait]
impl Broker for BitvavoClient {
    fn mode(&self) -> ExecutionMode {
        self.mode
    }

    /// `GET /balance` read through the broker contract.
    ///
    /// EUR cash is `available + inOrder`, and every other holding is valued through
    /// the public ticker. Because a balance row carries no acquisition price, no
    /// unrealised profit and loss is claimed here.
    async fn account_summary(&self) -> Result<AccountSummary> {
        let rows = self.balances().await?;
        let mut cash = 0.0;
        let mut available = 0.0;
        let mut holdings: Vec<(String, f64)> = Vec::new();
        for row in &rows {
            let asset = string_of(row, &["symbol", "currency", "asset"])
                .unwrap_or_default()
                .to_ascii_uppercase();
            let held = (decimal_of(row, &["available", "amount"]).unwrap_or(0.0)
                + decimal_of(row, &["inOrder"]).unwrap_or(0.0))
            .max(0.0);
            if asset == "EUR" {
                cash += held;
                available += decimal_of(row, &["available"]).unwrap_or(0.0).max(0.0);
            } else if held > 0.0 && !asset.is_empty() {
                holdings.push((asset, held));
            }
        }

        let mut equities = 0.0;
        if !holdings.is_empty() {
            let prices = self.euro_prices().await;
            equities = holdings
                .iter()
                .filter_map(|(asset, held)| {
                    prices
                        .iter()
                        .find(|(priced, _)| priced == asset)
                        .map(|(_, price)| held * price)
                })
                .sum();
        }
        Ok(AccountSummary {
            currency: "EUR".to_string(),
            cash,
            equities,
            total: cash + equities,
            available_cash_to_trade: available.min(cash),
            margin_exposure: 0.0,
        })
    }

    /// Non-EUR holdings, each named by the EUR market that would trade it.
    async fn positions(&self) -> Result<Vec<Position>> {
        let rows = self.balances().await?;
        let mut holdings: Vec<(String, f64)> = Vec::new();
        for row in &rows {
            let asset = string_of(row, &["symbol", "currency", "asset"])
                .unwrap_or_default()
                .to_ascii_uppercase();
            if asset.is_empty() || asset == "EUR" {
                continue;
            }
            let held = (decimal_of(row, &["available", "amount"]).unwrap_or(0.0)
                + decimal_of(row, &["inOrder"]).unwrap_or(0.0))
            .max(0.0);
            if held > 0.0 {
                holdings.push((asset, held));
            }
        }
        let prices = if holdings.is_empty() {
            Vec::new()
        } else {
            self.euro_prices().await
        };
        Ok(holdings
            .into_iter()
            .map(|(asset, held)| {
                let price = prices
                    .iter()
                    .find(|(priced, _)| *priced == asset)
                    .map(|(_, price)| *price);
                Position {
                    symbol: format!("{asset}-EUR"),
                    quantity: held,
                    // `/balance` reports no cost basis, so none is invented here.
                    average_price: 0.0,
                    current_price: price,
                    market_value: price.map(|price| held * price).unwrap_or(0.0),
                    unrealised_pnl: 0.0,
                    currency: "EUR".to_string(),
                }
            })
            .collect())
    }

    /// `GET /ordersOpen`, filtered to orders that can still fill.
    async fn open_orders(&self) -> Result<Vec<OrderStatus>> {
        Ok(self
            .open_order_list()
            .await?
            .into_iter()
            .filter(|order| !order.state.is_terminal())
            .collect())
    }

    /// `POST /order` with `orderType: limit`: the narrow door the risk engine has always
    /// known. Anything else is refused by name, and a limit order goes through
    /// [`Broker::place_order`] so that both doors put the same body on the wire.
    async fn place_limit_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        if req.order_type != OrderType::Limit {
            return Err(BrokerError::Refused(format!(
                "place_limit_order submits a limit order, not a {}",
                req.order_type
            )));
        }
        // Checked here rather than inherited from place_order: whoever knocks on this door
        // is told that this door was the one they were refused at.
        self.require_live("place_limit_order")?;
        self.place_order(req).await
    }

    /// `POST /order`, for every order type Bitvavo speaks. The request is validated, the
    /// live seal checked, the operator named and the market's own precision read before a
    /// single byte leaves the process, so a refusal can never be a half-submitted order.
    ///
    /// The body is sent exactly once: Bitvavo does not deduplicate a lost answer, so a
    /// timeout is reported as unknown rather than retried into a second order.
    async fn place_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        if let Err(reason) = req.validate() {
            return Err(BrokerError::Refused(reason.join("; ")));
        }
        let market = normalize_market(&req.symbol)?;
        self.require_live("place_order")?;
        let Some(operator_id) = self.operator_id else {
            return Err(BrokerError::Refused(format!(
                "Bitvavo requires an integer operatorId on every order and this client has \
                 none; build it with `with_operator_id` ({market} was not sent)"
            )));
        };
        let precision = self.market_precision(&market).await?;

        let mut payload = serde_json::Map::new();
        payload.insert("market".into(), Value::String(market.clone()));
        payload.insert("side".into(), Value::String(req.side.as_str().to_string()));
        payload.insert(
            "orderType".into(),
            Value::String(order_type_route(req.order_type).to_string()),
        );
        payload.insert("operatorId".into(), Value::from(operator_id));
        if req.order_type == OrderType::Market {
            if let Some(amount_quote) = req.amount_quote {
                // A quote-sized market order spends the market's price currency, so it
                // takes `notionalDecimals` rather than the base currency's count.
                payload.insert(
                    "amountQuote".into(),
                    Value::String(sized(
                        amount_quote,
                        precision.notional,
                        "amountQuote",
                        &market,
                    )?),
                );
            } else {
                payload.insert(
                    "amount".into(),
                    Value::String(sized(req.quantity, precision.quantity, "amount", &market)?),
                );
            }
        } else {
            payload.insert(
                "amount".into(),
                Value::String(sized(req.quantity, precision.quantity, "amount", &market)?),
            );
        }
        if let Some(limit_price) = req.limit_price {
            payload.insert(
                "price".into(),
                Value::String(precision.price(limit_price, "limit price", &market)?),
            );
        }
        if let Some(trigger) = req.stop_price {
            payload.insert(
                "triggerAmount".into(),
                Value::String(precision.price(trigger, "triggerAmount", &market)?),
            );
            payload.insert("triggerType".into(), Value::String("price".to_string()));
            payload.insert(
                "triggerReference".into(),
                Value::String("lastTrade".to_string()),
            );
        }
        if req.order_type == OrderType::Limit {
            // Bitvavo has no day validity: a `Day` request becomes a resting GTC order,
            // which is why the live path is gated by policy rather than by a flag.
            payload.insert("timeInForce".into(), Value::String("GTC".to_string()));
            if req.post_only {
                payload.insert("postOnly".into(), Value::Bool(true));
            }
        }
        if uuid_shape(&req.client_order_id) {
            payload.insert(
                "clientOrderId".into(),
                Value::String(req.client_order_id.clone()),
            );
        }
        let body = serde_json::to_string(&Value::Object(payload))
            .map_err(|error| BrokerError::Decode(format!("order payload: {error}")))?;
        let value = self.post_order(body, &req.client_order_id).await?;
        self.parse_order(value, "/order", req.created_at)
    }

    /// `DELETE /order?market=...&orderId=...`. Refused outright unless this client was
    /// built with a [`LiveAuthorization`].
    async fn cancel_order(&self, order_id: &str) -> Result<()> {
        self.require_live("cancel_order")?;
        if !is_safe_order_id(order_id) {
            return Err(BrokerError::Refused(format!(
                "order id '{order_id}' cannot be used in a route"
            )));
        }
        let market = self.market_for_order(order_id).await.ok_or_else(|| {
            BrokerError::Refused(format!(
                "cannot cancel {order_id}: its market is unknown, and Bitvavo requires one"
            ))
        })?;
        self.send(
            reqwest::Method::DELETE,
            &join_query(
                "/order",
                &[("market", market), ("orderId", order_id.to_string())],
            ),
            None,
            true,
        )
        .await?;
        Ok(())
    }

    /// `GET /order?market=...&orderId=...`, a read on every mode.
    async fn get_order(&self, order_id: &str) -> Result<OrderStatus> {
        if !is_safe_order_id(order_id) {
            return Err(BrokerError::Refused(format!(
                "order id '{order_id}' cannot be used in a route"
            )));
        }
        let market = self.market_for_order(order_id).await.ok_or_else(|| {
            BrokerError::Refused(format!(
                "cannot read {order_id}: its market is unknown, and Bitvavo requires one"
            ))
        })?;
        let value = self
            .get_signed(
                "/order",
                &[("market", market), ("orderId", order_id.to_string())],
            )
            .await?;
        self.parse_order(value, "/order", Utc::now())
    }

    /// `GET /orders?market=...&limit=...`: orders the exchange still remembers,
    /// newest first. A read, so `PAPER` may call it too.
    async fn order_history(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<OrderStatus>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let value = self
            .get_signed("/orders", &history_query(symbol, limit)?)
            .await?;
        let mut orders = list_rows(&value, "/orders")?
            .into_iter()
            .map(|row| self.parse_order(row, "/orders", Utc::now()))
            .collect::<Result<Vec<OrderStatus>>>()?;
        // The exchange pages by time, but a `market` filter can leave the answer
        // unordered, so recency is established here rather than trusted.
        orders.sort_by_key(|order| std::cmp::Reverse(order.created_at));
        orders.truncate(limit);
        Ok(orders)
    }

    /// `GET /trades?market=...&limit=...`: executions with the fee actually charged,
    /// newest first.
    async fn trades(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<Fill>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let value = self
            .get_signed("/trades", &history_query(symbol, limit)?)
            .await?;
        let mut fills = list_rows(&value, "/trades")?
            .into_iter()
            .filter_map(|row| {
                let market = string_of(&row, &["market", "term"]).unwrap_or_default();
                let quantity = decimal_of(&row, &["amount"]).filter(|amount| *amount > 0.0)?;
                let price = decimal_of(&row, &["price"]).filter(|price| *price > 0.0)?;
                let side = match string_of(&row, &["side"])
                    .as_deref()
                    .map(str::to_ascii_lowercase)
                    .as_deref()
                {
                    Some("buy") => Side::Buy,
                    Some("sell") => Side::Sell,
                    _ => return None,
                };
                Some(Fill {
                    fill_id: string_of(&row, &["tradeId", "id"])?,
                    order_id: string_of(&row, &["orderId"]).unwrap_or_default(),
                    symbol: market.clone(),
                    side,
                    quantity,
                    price,
                    commission: decimal_of(&row, &["feeCost"]).unwrap_or(0.0).max(0.0),
                    // Bitvavo charges the fee in the market's quote asset, so there is
                    // no conversion to price separately here.
                    fx_fee: 0.0,
                    currency: market_quote_currency(&market).unwrap_or("EUR").to_string(),
                    timestamp: millis_to_datetime(whole_of(&row, &["timestamp"]))
                        .unwrap_or_else(Utc::now),
                })
            })
            .collect::<Vec<Fill>>();
        fills.sort_by_key(|fill| std::cmp::Reverse(fill.timestamp));
        fills.truncate(limit);
        Ok(fills)
    }
}

/// Query for the two history routes: the market the caller named, when it named one,
/// and the page size. A bad market is refused before any request.
fn history_query(symbol: Option<&str>, limit: usize) -> Result<Vec<(&'static str, String)>> {
    let mut query = Vec::new();
    if let Some(symbol) = symbol {
        query.push(("market", normalize_market(symbol)?));
    }
    query.push(("limit", limit.min(HISTORY_PAGE_MAX).to_string()));
    Ok(query)
}

/// Bitvavo documents `clientOrderId` as a UUID, so anything else is left out rather
/// than sent and rejected.
fn uuid_shape(value: &str) -> bool {
    let groups: Vec<&str> = value.trim().split('-').collect();
    let sizes = [8usize, 4, 4, 4, 12];
    groups.len() == sizes.len()
        && groups.iter().zip(sizes).all(|(group, size)| {
            group.len() == size && group.chars().all(|ch| ch.is_ascii_hexdigit())
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use lucina_trading_core::{CapitalPolicy, RiskEngine};
    use serde_json::json;
    use wiremock::matchers::{any, method, path, query_param};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    const KEY: &str = "test-key";
    const SECRET: &str = "test-secret";

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 7, 11, 0, 0).unwrap()
    }

    fn credentials() -> BitvavoCredentials {
        BitvavoCredentials::new(KEY, SECRET)
    }

    /// A paper client pointed at a mock: reads work, mutations must not.
    fn paper(server: &MockServer) -> BitvavoClient {
        BitvavoClient::paper(credentials()).with_base_url(server.uri())
    }

    fn public(server: &MockServer) -> BitvavoClient {
        BitvavoClient::public().with_base_url(server.uri())
    }

    fn live(server: &MockServer) -> BitvavoClient {
        BitvavoClient::live(credentials(), authorization())
            .with_base_url(server.uri())
            .with_operator_id(1)
    }

    fn authorization() -> LiveAuthorization {
        LiveAuthorization::from_engine(&RiskEngine::new(CapitalPolicy {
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
            authorized_instruments: vec!["BTC-EUR".to_string()],
            ..CapitalPolicy::default()
        }))
        .expect("a complete owner policy authorizes live trading")
    }

    fn limit_order(side: Side) -> OrderRequest {
        OrderRequest::limit(
            "lucina-BTC-EUR-buy-20261207-1100",
            "BTC-EUR",
            side,
            0.5,
            90_000.0,
            TimeValidity::Day,
            "EUR",
            now(),
        )
    }

    fn header_of(request: &Request, name: &str) -> String {
        request
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string()
    }

    fn timestamp_of(request: &Request) -> i64 {
        header_of(request, HEADER_TIMESTAMP)
            .parse()
            .expect("a numeric Bitvavo-Access-Timestamp")
    }

    #[test]
    fn signature_reproduces_the_documented_vector() {
        // Bitvavo's own worked example: the string-to-sign is
        // 1548172481125POST/v2/order{body} with the secret "bitvavo".
        let body = r#"{"market":"BTC-EUR","side":"buy","price":"5000","amount":"1.23","orderType":"limit"}"#;
        assert_eq!(
            signature("bitvavo", 1_548_172_481_125, "POST", "/order", body).unwrap(),
            "44d022723a20973a18f7ee97398b9fdd405d2d019c8d39e24b8cc0dcb39ca016"
        );
        // The query string is part of the signed path, and a body is not optional to
        // the signature: changing either must change the result.
        assert_ne!(
            signature("bitvavo", 1, "GET", "/order?market=BTC-EUR", "").unwrap(),
            signature("bitvavo", 1, "GET", "/order", "").unwrap()
        );
        assert_ne!(
            signature("bitvavo", 1, "POST", "/order", "{\"a\":1}").unwrap(),
            signature("bitvavo", 1, "POST", "/order", "").unwrap()
        );
        assert_ne!(
            signature("bitvavo", 1, "POST", "/order", "").unwrap(),
            signature("other", 1, "POST", "/order", "").unwrap()
        );
    }

    #[test]
    fn hmac_and_hex_are_the_public_textbook_values() {
        assert_eq!(
            hmac_sha256_hex("key", "The quick brown fox jumps over the lazy dog").unwrap(),
            "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
        );
        assert_eq!(to_lower_hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
    }

    #[test]
    fn credentials_are_redacted_everywhere() {
        let credentials = credentials();
        assert_eq!(
            format!("{credentials:?}"),
            "BitvavoCredentials { api_key: \"[REDACTED]\", api_secret: \"[REDACTED]\" }"
        );
        assert_eq!(format!("{credentials}"), "BitvavoCredentials([REDACTED])");
        assert!(!format!("{credentials:?}").contains(SECRET));

        let client = BitvavoClient::paper(credentials);
        let rendered = format!("{client:?}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(
            !rendered.contains(SECRET) && !rendered.contains(KEY),
            "{rendered}"
        );
        assert_eq!(client.mode(), ExecutionMode::Paper);
        assert_eq!(client.base_url(), BITVAVO_BASE_URL);
    }

    #[test]
    fn discovery_never_reads_a_repository_dot_env_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "BITVAVO_API_KEY=from-dot-env\nBITVAVO_API_SECRET=also-from-dot-env\n",
        )
        .expect("write .env");

        let error = BitvavoCredentials::discover(|_| None, None, Some(dir.path()))
            .expect_err("a .env file is not a credential source");
        let note = error.to_string();
        assert!(note.contains("no Bitvavo credentials found"), "{note}");
        assert!(!note.contains("from-dot-env"), "the value leaked: {note}");

        std::fs::write(dir.path().join(API_KEY_FILE), "file-key\n").expect("write key");
        std::fs::write(dir.path().join(API_SECRET_FILE), "file-secret\n").expect("write secret");
        let credentials =
            BitvavoCredentials::discover(|_| None, None, Some(dir.path())).expect("files");
        assert_eq!(credentials.api_key(), "file-key");
        assert!(!format!("{credentials:?}").contains("file-secret"));
    }

    #[test]
    fn discovery_prefers_the_environment_then_the_runtime_directory() {
        let credentials = BitvavoCredentials::discover(
            |name| match name {
                API_KEY_ENV => Some(" env-key ".to_string()),
                API_SECRET_ENV => Some(" env-secret ".to_string()),
                _ => None,
            },
            None,
            None,
        )
        .expect("environment credentials");
        assert_eq!(credentials.api_key(), "env-key");
        assert!(!credentials.api_key().contains(' '));

        // Half a key pair is not credentials, and a missing XDG dir is named.
        let half = BitvavoCredentials::discover(
            |name| (name == API_KEY_ENV).then(|| "k".to_string()),
            None,
            None,
        )
        .expect_err("both values are needed");
        assert!(half.to_string().contains("$XDG_RUNTIME_DIR"), "{half}");

        let runtime = tempfile::tempdir().expect("tempdir");
        let secrets = runtime.path().join(XDG_SECRETS_SUBDIR);
        std::fs::create_dir(&secrets).expect("create secrets dir");
        std::fs::write(secrets.join(API_KEY_FILE), "xdg-key").expect("write key");
        std::fs::write(secrets.join(API_SECRET_FILE), "xdg-secret").expect("write secret");
        let found =
            BitvavoCredentials::discover(|_| None, Some(runtime.path()), None).expect("xdg files");
        assert_eq!(found.api_key(), "xdg-key");
    }

    #[tokio::test]
    async fn public_reads_never_carry_a_key() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/time"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"time": 1_765_100_400_000i64})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "bid": "90000.5", "bidSize": "0.25", "ask": "90010.5", "askSize": "0.4"}
            ])))
            .mount(&server)
            .await;

        // Even a client that holds keys sends market data bare: a skewed clock must
        // not turn a quote into an authentication failure.
        let client = paper(&server);
        assert_eq!(client.server_time_ms().await.unwrap(), 1_765_100_400_000);
        let quote = client.ticker_book("btc-eur").await.unwrap();
        assert_eq!(quote.market, "BTC-EUR");

        for request in server.received_requests().await.expect("requests") {
            assert!(
                request.headers.get(HEADER_KEY).is_none(),
                "a public route carried {}",
                header_of(&request, HEADER_KEY)
            );
        }
    }

    #[tokio::test]
    async fn ticker_book_reads_sizes_and_derives_the_spread() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .and(query_param("market", "BTC-EUR"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "bid": "90000.5", "bidSize": "0.25", "ask": "90010.5", "askSize": "0.4"}
            ])))
            .mount(&server)
            .await;

        let quote = public(&server).ticker_book("BTC-EUR").await.unwrap();
        assert_eq!((quote.bid, quote.ask), (90_000.5, 90_010.5));
        assert_eq!((quote.bid_size, quote.ask_size), (0.25, 0.4));
        assert!((quote.mid() - 90_005.5).abs() < 1e-9);
        let spread = quote.spread_bps.expect("a two-sided book has a spread");
        assert!((spread - 1.111).abs() < 0.01, "{spread}");

        // A crossed book has no honest spread, and no invented zero either.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "bid": "90010.5", "bidSize": "1", "ask": "90000.5", "askSize": "1"}
            ])))
            .mount(&server)
            .await;
        let quote = public(&server).ticker_book("BTC-EUR").await.unwrap();
        assert_eq!(quote.spread_bps, None);
    }

    #[tokio::test]
    async fn candles_accept_both_shapes_and_sort_oldest_first() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/BTC-EUR/candles"))
            .and(query_param("interval", "1d"))
            .and(query_param("limit", "4"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"timestamp": 2_000, "open": "2", "high": "3", "low": "1", "close": "2.5", "volume": "5"},
                ["1000", "10", "11", "9", "10.5", "1"],
                ["3000", "1", "1", "0", "1", "0"],
                {"timestamp": "4000", "open": "1", "high": "1", "close": "1", "volume": "0"}
            ])))
            .mount(&server)
            .await;

        let bars = public(&server).candles("BTC-EUR", "1d", 4).await.unwrap();
        assert_eq!(
            bars.len(),
            2,
            "unpriceable candles are skipped, not archived"
        );
        assert_eq!(
            bars[0].timestamp,
            DateTime::from_timestamp_millis(1_000).unwrap()
        );
        assert_eq!(
            bars[1].timestamp,
            DateTime::from_timestamp_millis(2_000).unwrap()
        );
        assert_eq!(bars[0].symbol, "BTC-EUR");
        assert_eq!(bars[0].currency.as_deref(), Some("EUR"));
        assert_eq!(bars[1].volume, 5.0);
        assert!(
            bars.windows(2)
                .all(|pair| pair[0].timestamp <= pair[1].timestamp),
            "ascending"
        );
        assert!(bars.iter().all(|bar| bar.validate().is_ok()));
    }

    #[tokio::test]
    async fn a_non_currency_quote_asset_is_left_unlabelled() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/BTC-USDT/candles"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([["1000", "10", "11", "9", "10.5", "1"]])),
            )
            .mount(&server)
            .await;

        let bars = public(&server).candles("BTC-USDT", "1h", 1).await.unwrap();
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].currency, None, "USDT is not a currency code");
    }

    #[tokio::test]
    async fn candles_refuse_a_bad_interval_or_limit_before_the_request() {
        let server = MockServer::start().await;
        let client = public(&server);
        for interval in ["7m", "1D", "", "75s"] {
            let error = client.candles("BTC-EUR", interval, 10).await.unwrap_err();
            assert!(
                matches!(error, BrokerError::Refused(_)),
                "{interval}: {error}"
            );
        }
        for limit in [0, MAX_CANDLE_LIMIT + 1] {
            assert!(matches!(
                client.candles("BTC-EUR", "1d", limit).await.unwrap_err(),
                BrokerError::Refused(_)
            ));
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn signed_reads_carry_the_four_documented_headers() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;

        let client = paper(&server).with_access_window_ms(5_000);
        client.account_summary().await.unwrap();
        // A private route without credentials fails rather than going out anonymous.
        assert!(matches!(
            public(&server).account_summary().await.unwrap_err(),
            BrokerError::Credentials(_)
        ));

        let received = server.received_requests().await.unwrap();
        let request = &received[0];
        assert_eq!(header_of(request, HEADER_KEY), KEY);
        assert_eq!(header_of(request, HEADER_WINDOW), "5000");
        let expected = signature(SECRET, timestamp_of(request), "GET", "/balance", "").unwrap();
        assert_eq!(header_of(request, HEADER_SIGNATURE), expected);
        // The default window is the documented one.
        assert_eq!(
            BitvavoClient::paper(credentials()).access_window,
            DEFAULT_ACCESS_WINDOW_MS
        );
        assert_eq!(
            BitvavoClient::paper(credentials())
                .with_access_window_ms(10_000_000)
                .access_window,
            MAX_ACCESS_WINDOW_MS.to_string()
        );
    }

    #[tokio::test]
    async fn balance_becomes_a_summary_and_positions() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "EUR", "available": "1000.25", "inOrder": "99.75"},
                {"symbol": "BTC", "available": "0.5", "inOrder": "0.5"},
                {"symbol": "ADA", "available": "0", "inOrder": "0"}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/ticker/price"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "price": "50000"},
                {"market": "ETH-EUR", "price": "3000"}
            ])))
            .mount(&server)
            .await;

        let client = paper(&server);
        let summary = client.account_summary().await.unwrap();
        assert_eq!(summary.currency, "EUR");
        assert!((summary.cash - 1_100.0).abs() < 1e-9, "{}", summary.cash);
        assert!((summary.equities - 50_000.0).abs() < 1e-6);
        assert!((summary.total - 51_100.0).abs() < 1e-6);
        assert!((summary.available_cash_to_trade - 1_000.25).abs() < 1e-9);
        assert_eq!(summary.margin_exposure, 0.0);

        let positions = client.positions().await.unwrap();
        assert_eq!(positions.len(), 1, "only the non-empty non-EUR holding");
        assert_eq!(positions[0].symbol, "BTC-EUR");
        assert_eq!(positions[0].quantity, 1.0);
        assert_eq!(positions[0].current_price, Some(50_000.0));
        assert_eq!(positions[0].market_value, 50_000.0);
        // /balance reports no cost basis, so none is invented.
        assert_eq!(positions[0].average_price, 0.0);
        assert_eq!(positions[0].unrealised_pnl, 0.0);
    }

    #[tokio::test]
    async fn an_unpriced_holding_adds_nothing_to_the_total() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"currency": "EUR", "available": "10"},
                {"currency": "DOGE", "available": "1000", "inOrder": "0"}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/ticker/price"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "price": "50000"}
            ])))
            .mount(&server)
            .await;

        let client = paper(&server);
        let summary = client.account_summary().await.unwrap();
        assert!(
            (summary.cash - 10.0).abs() < 1e-9,
            "'currency' is read as an alias"
        );
        assert_eq!(summary.equities, 0.0);
        assert_eq!(summary.total, 10.0);
        let positions = client.positions().await.unwrap();
        assert_eq!(positions[0].symbol, "DOGE-EUR");
        assert_eq!(positions[0].current_price, None);
        assert_eq!(positions[0].market_value, 0.0);
    }

    fn assert_refusal(error: BrokerError, action: &str) {
        match error {
            BrokerError::Refused(reason) => {
                assert!(reason.contains(PAPER_ORDER_REFUSAL), "{reason}");
                assert!(
                    reason.contains(action) && reason.contains("was not sent"),
                    "{reason}"
                );
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_paper_client_never_sends_an_order() {
        let server = MockServer::start().await;
        let client = paper(&server);

        assert_refusal(
            client
                .place_limit_order(&limit_order(Side::Buy))
                .await
                .unwrap_err(),
            "place_limit_order",
        );
        assert_refusal(
            client
                .place_limit_order(&limit_order(Side::Sell))
                .await
                .unwrap_err(),
            "place_limit_order",
        );
        assert_refusal(
            client.cancel_order("o-1").await.unwrap_err(),
            "cancel_order",
        );

        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "a paper mutation reached the network"
        );
    }

    #[tokio::test]
    async fn live_mode_posts_the_signed_order_payload() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "pricePrecision": null, "tickSize": "0.0001", "quantityDecimals": 8, "notionalDecimals": 8}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-9", "market": "BTC-EUR", "side": "buy", "orderType": "limit",
                "amount": "0.5", "amountRemaining": "0", "price": "90000", "status": "filled",
                "created": now().timestamp_millis().to_string()
            })))
            .mount(&server)
            .await;

        let order = live(&server)
            .place_limit_order(&limit_order(Side::Buy))
            .await
            .unwrap();
        assert_eq!(order.order_id, "o-9");
        assert_eq!(order.state, OrderState::Filled);
        assert_eq!(order.filled_quantity, 0.5);
        assert_eq!(order.symbol, "BTC-EUR");
        assert_eq!(order.currency, "EUR");
        assert_eq!(order.created_at, now());

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2, "the market table is read once");
        assert_eq!(received[0].url.path(), "/markets");
        let request = &received[1];
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["market"], json!("BTC-EUR"));
        assert_eq!(body["side"], json!("buy"));
        assert_eq!(body["orderType"], json!("limit"));
        assert_eq!(body["amount"], json!("0.5"));
        assert_eq!(body["price"], json!("90000"));
        assert_eq!(body["timeInForce"], json!("GTC"));
        assert!(body.get("clientOrderId").is_none(), "not a UUID: {body}");
        // What was signed is byte-for-byte what was sent.
        let raw = String::from_utf8(request.body.clone()).expect("utf-8 body");
        assert_eq!(
            header_of(request, HEADER_SIGNATURE),
            signature(SECRET, timestamp_of(request), "POST", "/order", &raw).unwrap()
        );
    }

    #[tokio::test]
    async fn a_uuid_client_order_id_is_echoed_and_remembered_for_the_cancel() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "pricePrecision": null, "tickSize": "0.0001", "quantityDecimals": 8, "notionalDecimals": 8}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-10", "market": "BTC-EUR", "side": "sell", "orderType": "limit",
                "amount": "0.25", "amountRemaining": "0.25", "status": "new",
                "clientOrderId": "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
            })))
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/order"))
            .and(query_param("market", "BTC-EUR"))
            .and(query_param("orderId", "o-10"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"status": "canceled"})))
            .mount(&server)
            .await;

        let client = live(&server);
        let request = OrderRequest {
            client_order_id: "3f2504e0-4f89-11d3-9a0c-0305e82c3301".to_string(),
            ..limit_order(Side::Sell)
        };
        let order = client.place_limit_order(&request).await.unwrap();
        assert_eq!(
            order.client_order_id.as_deref(),
            Some("3f2504e0-4f89-11d3-9a0c-0305e82c3301")
        );
        client.cancel_order("o-10").await.unwrap();

        let received = server.received_requests().await.unwrap();
        assert_eq!(
            received.len(),
            3,
            "the market was remembered, not re-queried"
        );
        assert_eq!(received[0].url.path(), "/markets");
        assert_eq!(received[2].method.as_str(), "DELETE");
        let raw = String::from_utf8(received[1].body.clone()).unwrap();
        assert!(
            raw.contains("3f2504e0-4f89-11d3-9a0c-0305e82c3301"),
            "{raw}"
        );
        let delete = &received[2];
        assert_eq!(
            header_of(delete, HEADER_SIGNATURE),
            signature(
                SECRET,
                timestamp_of(delete),
                "DELETE",
                "/order?market=BTC-EUR&orderId=o-10",
                ""
            )
            .unwrap()
        );
    }

    #[tokio::test]
    async fn an_unknown_market_is_found_in_the_open_orders_rather_than_guessed() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ordersOpen"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"orderId": "o-7", "market": "ETH-EUR", "side": "sell", "amount": "1", "amountRemaining": "1", "status": "new"}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/order"))
            .and(query_param("market", "ETH-EUR"))
            .and(query_param("orderId", "o-7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-7", "market": "ETH-EUR", "side": "sell", "amount": "1",
                "amountRemaining": "0.5", "filledAmount": "0.5", "price": "3000", "status": "partiallyFilled"
            })))
            .mount(&server)
            .await;

        // Reading is allowed in paper mode: it moves no money.
        let order = paper(&server).get_order("o-7").await.unwrap();
        assert_eq!(order.symbol, "ETH-EUR");
        assert_eq!(order.state, OrderState::PartiallyFilled);
        assert_eq!(order.filled_quantity, 0.5);
        assert_eq!(order.time_validity, TimeValidity::Day);
        assert_eq!(order.status_message.as_deref(), Some("partiallyFilled"));

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ordersOpen"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;
        let error = live(&server).cancel_order("o-404").await.unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(error.to_string().contains("market is unknown"), "{error}");
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1, "only the read, never a DELETE");
        assert_eq!(received[0].method.as_str(), "GET");
    }

    #[tokio::test]
    async fn open_orders_drop_what_cannot_fill_anymore() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ordersOpen"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"orderId": "o-1", "market": "BTC-EUR", "side": "buy", "amount": "1", "status": "new"},
                {"orderId": "o-2", "market": "BTC-EUR", "side": "buy", "amount": "1", "status": "awaitingTrigger"},
                {"orderId": "o-3", "market": "BTC-EUR", "side": "sell", "amount": "1", "status": "expired"}
            ])))
            .mount(&server)
            .await;

        let orders = paper(&server).open_orders().await.unwrap();
        assert_eq!(orders.len(), 2, "the expired order is terminal");
        assert_eq!(orders[0].state, OrderState::Pending);
        assert_eq!(orders[0].currency, "EUR");
        assert_eq!(orders[1].order_id, "o-2");
    }

    #[tokio::test]
    async fn order_ids_that_could_change_the_route_are_refused() {
        let server = MockServer::start().await;
        let client = live(&server);
        for order_id in ["", "   ", "../profile/cash", "o-1?market=BTC-EUR", "o 1"] {
            assert!(
                matches!(
                    client.cancel_order(order_id).await.unwrap_err(),
                    BrokerError::Refused(_)
                ),
                "{order_id:?}"
            );
            assert!(
                matches!(
                    client.get_order(order_id).await.unwrap_err(),
                    BrokerError::Refused(_)
                ),
                "{order_id:?}"
            );
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_malformed_market_never_reaches_a_url() {
        let server = MockServer::start().await;
        let client = public(&server);
        for market in [
            "",
            "../../orders",
            "BTC",
            "BTC_EUR",
            "BTC-EUR-X",
            "btc eur",
            "BTC-",
        ] {
            assert!(
                matches!(
                    client.ticker_book(market).await.unwrap_err(),
                    BrokerError::Refused(_)
                ),
                "{market:?}"
            );
            assert!(
                matches!(
                    client.candles(market, "1d", 10).await.unwrap_err(),
                    BrokerError::Refused(_)
                ),
                "{market:?}"
            );
        }
        assert_eq!(normalize_market(" btc-eur ").unwrap(), "BTC-EUR");
        assert!(is_eur_market("btc-eur"));
        assert!(!is_eur_market("BTC-USDT"));
        assert!(!is_eur_market("../etc/passwd"));
        assert_eq!(market_quote_currency("ETH-EUR"), Some("EUR"));
        assert_eq!(market_quote_currency("BTC-USDT"), Some("USDT"));
        assert_eq!(market_quote_currency("BTC"), None);
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_429_becomes_a_typed_rate_limit_error() {
        let server = MockServer::start().await;
        let reset_at = Utc::now().timestamp_millis() + 30_000;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("bitvavo-ratelimit-remaining", "0")
                    .insert_header("bitvavo-ratelimit-resetat", reset_at.to_string())
                    .set_body_string("too many requests"),
            )
            .mount(&server)
            .await;
        match paper(&server).account_summary().await.unwrap_err() {
            BrokerError::RateLimited { retry_after_secs } => {
                assert!((1..=30).contains(&retry_after_secs), "{retry_after_secs}");
            }
            other => panic!("expected a rate limit, got {other:?}"),
        }

        // A reset instant in the past waits nothing, and a bare exhausted quota one.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(
                ResponseTemplate::new(429).insert_header("bitvavo-ratelimit-remaining", "0"),
            )
            .mount(&server)
            .await;
        match paper(&server).account_summary().await.unwrap_err() {
            BrokerError::RateLimited { retry_after_secs } => assert_eq!(retry_after_secs, 1),
            other => panic!("expected a rate limit, got {other:?}"),
        }

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "7")
                    .insert_header("bitvavo-ratelimit-resetat", "1"),
            )
            .mount(&server)
            .await;
        match paper(&server).account_summary().await.unwrap_err() {
            BrokerError::RateLimited { retry_after_secs } => assert_eq!(retry_after_secs, 7),
            other => panic!("expected a rate limit, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn error_statuses_and_malformed_payloads_are_typed() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(ResponseTemplate::new(401).set_body_string("invalid API-key signature"))
            .mount(&server)
            .await;
        match paper(&server).positions().await.unwrap_err() {
            BrokerError::Status { status, path, body } => {
                assert_eq!(status, 401);
                assert_eq!(path, "/balance");
                assert_eq!(body, "invalid API-key signature");
            }
            other => panic!("expected a status error, got {other:?}"),
        }

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/balance"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"cash": "10"})))
            .mount(&server)
            .await;
        assert!(matches!(
            paper(&server).account_summary().await.unwrap_err(),
            BrokerError::Decode(_)
        ));

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/time"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"clock": 1})))
            .mount(&server)
            .await;
        assert!(matches!(
            public(&server).server_time_ms().await.unwrap_err(),
            BrokerError::Decode(_)
        ));

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;
        assert!(matches!(
            public(&server).ticker_book("BTC-EUR").await.unwrap_err(),
            BrokerError::Decode(_)
        ));

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"price": "1"})))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/ordersOpen"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"orderId": "o-1", "market": "BTC-EUR"}
            ])))
            .mount(&server)
            .await;
        let error = paper(&server).get_order("o-1").await.unwrap_err();
        assert!(matches!(error, BrokerError::Decode(_)), "{error}");
    }

    #[tokio::test]
    async fn only_market_data_and_read_only_routes_are_reachable() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(|request: &Request| match request.url.path() {
                "/time" => ResponseTemplate::new(200).set_body_json(json!({"time": 1})),
                "/ticker/book" => ResponseTemplate::new(200).set_body_json(json!([
                    {"market": "BTC-EUR", "bid": "1", "bidSize": "1", "ask": "1.1", "askSize": "1"}
                ])),
                "/ticker/price" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/balance" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/ordersOpen" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/BTC-EUR/candles" => ResponseTemplate::new(200).set_body_json(json!([])),
                other => ResponseTemplate::new(500).set_body_string(format!("unexpected {other}")),
            })
            .mount(&server)
            .await;

        let client = paper(&server);
        client.server_time_ms().await.unwrap();
        client.ticker_book("BTC-EUR").await.unwrap();
        client.candles("BTC-EUR", "1d", 5).await.unwrap();
        client.account_summary().await.unwrap();
        client.positions().await.unwrap();
        client.open_orders().await.unwrap();
        // These must not open a socket at all.
        assert!(client
            .place_limit_order(&limit_order(Side::Buy))
            .await
            .is_err());
        assert!(client.cancel_order("o-1").await.is_err());

        let allowed = [
            "/time",
            "/ticker/book",
            "/ticker/price",
            "/balance",
            "/ordersOpen",
            "/BTC-EUR/candles",
        ];
        for request in server.received_requests().await.unwrap() {
            assert!(
                allowed.contains(&request.url.path()),
                "unreachable-by-design route hit: {}",
                request.url.path()
            );
            assert!(
                matches!(request.method.as_str(), "GET"),
                "a paper client issued {} {}",
                request.method,
                request.url.path()
            );
        }
    }

    #[tokio::test]
    async fn history_and_fills_are_signed_reads_of_their_own_routes() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/orders"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"orderId": "o-2", "market": "BTC-EUR", "side": "buy", "orderType": "stopLossLimit",
                 "amount": "0.5", "amountRemaining": "0.5", "price": "88000", "status": "awaitingTrigger",
                 "created": (now() - chrono::Duration::hours(1)).timestamp_millis().to_string()},
                {"orderId": "o-1", "market": "BTC-EUR", "side": "sell", "orderType": "limit",
                 "amount": "0.25", "amountRemaining": "0", "price": "90000", "status": "filled",
                 "created": now().timestamp_millis().to_string()}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/trades"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"tradeId": "t-1", "orderId": "o-1", "market": "BTC-EUR", "side": "sell",
                 "amount": "0.25", "price": "89000", "feeCost": "0.09",
                 "timestamp": (now() - chrono::Duration::hours(2)).timestamp_millis()},
                {"tradeId": "t-2", "orderId": "o-1", "market": "BTC-EUR", "side": "sell",
                 "amount": "0.25", "price": "90000", "feeCost": "0.1",
                 "timestamp": now().timestamp_millis()}
            ])))
            .mount(&server)
            .await;

        let client = paper(&server);
        let history = client.order_history(Some("BTC-EUR"), 2).await.unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].order_id, "o-1", "the newest order comes first");
        assert_eq!(history[0].state, OrderState::Filled);
        assert_eq!(history[1].order_type, OrderType::StopLimit);
        assert_eq!(history[1].state, OrderState::Pending);
        assert_eq!(history[1].limit_price, Some(88_000.0));

        let fills = client.trades(Some("BTC-EUR"), 1).await.unwrap();
        assert_eq!(fills.len(), 1, "the caller asked for one");
        assert_eq!(fills[0].fill_id, "t-2");
        assert_eq!(fills[0].order_id, "o-1");
        assert_eq!(fills[0].quantity, 0.25);
        assert_eq!(fills[0].price, 90_000.0);
        assert_eq!(fills[0].commission, 0.1);
        assert_eq!(fills[0].currency, "EUR");
        assert_eq!(fills[0].timestamp, now());

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].url.path(), "/orders");
        assert_eq!(received[1].url.path(), "/trades");
        for request in &received {
            let market = request
                .url
                .query_pairs()
                .find(|(key, _)| key == "market")
                .expect("the named market is part of the query");
            assert_eq!(&*market.1, "BTC-EUR");
            assert!(
                !header_of(request, HEADER_SIGNATURE).is_empty(),
                "an account history is not public data"
            );
        }
    }

    #[tokio::test]
    async fn a_history_read_refuses_a_market_it_cannot_name_before_any_request() {
        let server = MockServer::start().await;
        let client = paper(&server);
        for symbol in ["BTC;EUR", "BTC EUR", "btc-eur-eur", ""] {
            let history = client.order_history(Some(symbol), 10).await.unwrap_err();
            assert!(matches!(history, BrokerError::Refused(_)), "{history}");
            let trades = client.trades(Some(symbol), 10).await.unwrap_err();
            assert!(matches!(trades, BrokerError::Refused(_)), "{trades}");
        }
        assert!(client.order_history(None, 0).await.unwrap().is_empty());
        assert!(client.trades(None, 0).await.unwrap().is_empty());
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "a read that cannot be named must not open a socket"
        );
    }

    #[tokio::test]
    async fn an_order_this_client_cannot_place_is_refused_without_a_request() {
        let server = MockServer::start().await;
        let req = OrderRequest {
            order_type: OrderType::Market,
            ..limit_order(Side::Buy)
        };
        let client = paper(&server);
        let error = client.place_order(&req).await.unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        let error = client.place_limit_order(&req).await.unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    /// Every order type this crate speaks, on the wire: one route, one body each, signed
    /// over the exact bytes that went out, and the market table read once for all of them.
    #[tokio::test]
    async fn each_order_type_posts_the_payload_bitvavo_documents() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "pricePrecision": null, "tickSize": "0.1", "quantityDecimals": 5, "notionalDecimals": 2},
                {"symbol": "ETH-EUR", "pricePrecision": null, "tickSize": "0.01", "quantityDecimals": 4, "notionalDecimals": 2}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-11", "market": "BTC-EUR", "side": "buy",
                "orderType": "stopLossLimit", "amount": "0.5", "amountRemaining": "0.5",
                "price": "89000", "triggerAmount": "88000", "status": "awaitingTrigger",
                "created": now().timestamp_millis().to_string()
            })))
            .mount(&server)
            .await;

        let market = OrderRequest {
            order_type: OrderType::Market,
            quantity: 0.5,
            limit_price: None,
            ..limit_order(Side::Buy)
        };
        let sized_in_euro = OrderRequest {
            quantity: 0.0,
            amount_quote: Some(500.0),
            ..market.clone()
        };
        let post_only = OrderRequest {
            post_only: true,
            ..limit_order(Side::Sell)
        };
        let stop = OrderRequest {
            order_type: OrderType::Stop,
            stop_price: Some(88_000.0),
            limit_price: None,
            ..limit_order(Side::Buy)
        };
        let stop_limit = OrderRequest {
            order_type: OrderType::StopLimit,
            stop_price: Some(88_000.0),
            ..limit_order(Side::Buy)
        };
        let take_profit = OrderRequest {
            order_type: OrderType::TakeProfit,
            stop_price: Some(95_000.0),
            limit_price: None,
            ..limit_order(Side::Sell)
        };
        let take_profit_limit = OrderRequest {
            order_type: OrderType::TakeProfitLimit,
            stop_price: Some(95_000.0),
            ..limit_order(Side::Sell)
        };

        let client = live(&server);
        let placed = client
            .place_order(&stop_limit)
            .await
            .expect("a live client with an operator places a stop limit");
        assert_eq!(placed.order_id, "o-11");
        assert_eq!(
            placed.state,
            OrderState::Pending,
            "awaitingTrigger is not filled"
        );
        assert_eq!(placed.order_type, OrderType::StopLimit);
        assert_eq!(placed.limit_price, Some(89_000.0));
        assert_eq!(placed.stop_price, Some(88_000.0), "the trigger reads back");
        assert_eq!(placed.requested_quantity, 0.5);
        assert_eq!(placed.filled_quantity, 0.0);
        assert_eq!(placed.currency, "EUR");

        for req in [
            &market,
            &sized_in_euro,
            &post_only,
            &stop,
            &stop_limit,
            &take_profit,
            &take_profit_limit,
        ] {
            client.place_order(req).await.expect("a validated order");
        }

        let received = server.received_requests().await.unwrap();
        let posts: Vec<&Request> = received
            .iter()
            .filter(|request| request.url.path() == "/order")
            .collect();
        assert_eq!(
            posts.len(),
            8,
            "one POST per placement, including the probe"
        );
        let expected = [
            json!({"market": "BTC-EUR", "side": "buy", "orderType": "market",
                   "operatorId": 1, "amount": "0.5"}),
            json!({"market": "BTC-EUR", "side": "buy", "orderType": "market",
                   "operatorId": 1, "amountQuote": "500"}),
            json!({"market": "BTC-EUR", "side": "sell", "orderType": "limit",
                   "operatorId": 1, "amount": "0.5", "price": "90000",
                   "timeInForce": "GTC", "postOnly": true}),
            json!({"market": "BTC-EUR", "side": "buy", "orderType": "stopLoss",
                   "operatorId": 1, "amount": "0.5", "triggerAmount": "88000",
                   "triggerType": "price", "triggerReference": "lastTrade"}),
            json!({"market": "BTC-EUR", "side": "buy", "orderType": "stopLossLimit",
                   "operatorId": 1, "amount": "0.5", "price": "90000",
                   "triggerAmount": "88000", "triggerType": "price",
                   "triggerReference": "lastTrade"}),
            json!({"market": "BTC-EUR", "side": "sell", "orderType": "takeProfit",
                   "operatorId": 1, "amount": "0.5", "triggerAmount": "95000",
                   "triggerType": "price", "triggerReference": "lastTrade"}),
            json!({"market": "BTC-EUR", "side": "sell", "orderType": "takeProfitLimit",
                   "operatorId": 1, "amount": "0.5", "price": "90000",
                   "triggerAmount": "95000", "triggerType": "price",
                   "triggerReference": "lastTrade"}),
        ];
        for (request, expected) in posts[1..].iter().zip(expected) {
            assert_eq!(request.method.as_str(), "POST");
            assert_eq!(
                request.body_json::<Value>().unwrap(),
                expected,
                "{expected}"
            );
            let raw = String::from_utf8(request.body.clone()).expect("a utf-8 body");
            assert_eq!(
                header_of(request, HEADER_SIGNATURE),
                signature(SECRET, timestamp_of(request), "POST", "/order", &raw).unwrap(),
                "the signature covers the bytes that were sent"
            );
            assert!(!header_of(request, HEADER_KEY).is_empty());
        }
        assert_eq!(
            received
                .iter()
                .filter(|request| request.url.path() == "/markets")
                .count(),
            1,
            "the precision table is read once per client, not once per order"
        );
    }

    /// Bitvavo requires an integer operatorId on every order. A client that was never
    /// given one refuses locally: `POST /order` with a missing or invented operator would
    /// be an order nobody authorised, so the table is not even fetched.
    #[tokio::test]
    async fn a_client_without_an_operator_id_places_nothing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "pricePrecision": null, "tickSize": "0.0001", "quantityDecimals": 8, "notionalDecimals": 8}
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"orderId": "o-12"})))
            .mount(&server)
            .await;

        let client =
            BitvavoClient::live(credentials(), authorization()).with_base_url(server.uri());
        for req in [
            limit_order(Side::Buy),
            OrderRequest {
                order_type: OrderType::Stop,
                stop_price: Some(88_000.0),
                limit_price: None,
                ..limit_order(Side::Buy)
            },
        ] {
            let error = client.place_order(&req).await.unwrap_err();
            assert!(matches!(error, BrokerError::Refused(_)), "{error}");
            assert!(
                format!("{error}").contains("operatorId"),
                "the refusal must name the missing piece: {error}"
            );
        }
        let error = client
            .place_limit_order(&limit_order(Side::Buy))
            .await
            .unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(
            server.received_requests().await.unwrap().is_empty(),
            "an order this client cannot sign for must not reach the venue"
        );
    }

    /// Amounts and prices go out at the market's own precision, in fixed notation. A
    /// rounding that moves the order by more than half a percent is refused instead, and
    /// a market Bitvavo does not list has no precision to honour.
    #[tokio::test]
    async fn an_order_that_would_round_past_half_a_percent_is_not_sent() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "pricePrecision": null, "tickSize": "0.01", "quantityDecimals": 2, "notionalDecimals": 2}
            ])))
            .mount(&server)
            .await;

        let client = live(&server);
        let dust = OrderRequest {
            quantity: 0.001,
            ..limit_order(Side::Buy)
        };
        let error = client.place_order(&dust).await.unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(
            format!("{error}").contains("round"),
            "the refusal must say why: {error}"
        );

        // Two decimals are enough for 0.5 of BTC at 90000: the order goes out as sent.
        let unlisted = OrderRequest {
            symbol: "LTC-EUR".to_string(),
            ..limit_order(Side::Buy)
        };
        assert!(matches!(
            client.place_order(&unlisted).await.unwrap_err(),
            BrokerError::Refused(_)
        ));

        let received = server.received_requests().await.unwrap();
        assert_eq!(
            received.len(),
            1,
            "the table is fetched, then both orders are refused locally"
        );
        assert_eq!(received[0].url.path(), "/markets");
        assert_eq!(
            sized(0.5, 2, "amount", "BTC-EUR").unwrap(),
            "0.5",
            "a decimal string, never exponent form"
        );
        assert_eq!(sized(1.25, 2, "amount", "BTC-EUR").unwrap(), "1.25");
        assert_eq!(sized(90_000.4, 0, "price", "BTC-EUR").unwrap(), "90000");
        assert_eq!(sized(1.2e-7, 8, "amount", "BTC-EUR").unwrap(), "0.00000012");
        assert!(matches!(
            sized(1.2e-7, 5, "amount", "BTC-EUR"),
            Err(BrokerError::Refused(_))
        ));
        assert!(matches!(
            sized(0.0, 8, "amount", "BTC-EUR"),
            Err(BrokerError::Refused(_))
        ));
        assert!(matches!(
            sized(f64::NAN, 8, "amount", "BTC-EUR"),
            Err(BrokerError::Refused(_))
        ));
    }

    #[tokio::test]
    async fn money_movement_is_never_a_route_this_client_builds() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(|request: &Request| match request.url.path() {
                "/balance" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/ordersOpen" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/orders" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/trades" => ResponseTemplate::new(200).set_body_json(json!([])),
                "/ticker/price" => ResponseTemplate::new(200).set_body_json(json!([])),
                other => ResponseTemplate::new(500).set_body_string(format!("unexpected {other}")),
            })
            .mount(&server)
            .await;

        let client = paper(&server);
        let _ = client.account_summary().await;
        let _ = client.positions().await;
        let _ = client.open_orders().await;
        let _ = client.order_history(Some("BTC-EUR"), 5).await;
        let _ = client.trades(Some("BTC-EUR"), 5).await;
        let _ = client.balances().await;
        let _ = client.euro_prices().await;
        let live = live(&server);
        let _ = live.cancel_order("o-1").await;
        let _ = live.place_limit_order(&limit_order(Side::Buy)).await;

        for request in server.received_requests().await.unwrap() {
            let path = request.url.path().to_ascii_lowercase();
            for banned in ["withdraw", "deposit", "transfer", "cash"] {
                assert!(!path.contains(banned), "{path} moves money");
            }
        }
    }

    #[test]
    fn order_status_mapping_covers_the_documented_vocabulary() {
        assert_eq!(map_order_state("new", 0.0, 1.0), OrderState::Pending);
        assert_eq!(
            map_order_state("awaitingTrigger", 0.0, 1.0),
            OrderState::Pending
        );
        assert_eq!(
            map_order_state("partiallyFilled", 0.5, 1.0),
            OrderState::PartiallyFilled
        );
        assert_eq!(map_order_state("filled", 1.0, 1.0), OrderState::Filled);
        assert_eq!(map_order_state("canceled", 0.0, 1.0), OrderState::Cancelled);
        assert_eq!(map_order_state("expired", 0.0, 1.0), OrderState::Cancelled);
        assert_eq!(map_order_state("denied", 0.0, 1.0), OrderState::Rejected);
        assert_eq!(map_order_state("", 1.0, 1.0), OrderState::Filled);
        assert_eq!(
            map_order_state("mystery", 0.2, 1.0),
            OrderState::PartiallyFilled
        );
        assert_eq!(map_order_state("mystery", 0.0, 1.0), OrderState::Pending);
    }

    #[test]
    fn amounts_reach_the_wire_without_scientific_notation() {
        assert_eq!(decimal_text(90_000.0), "90000");
        assert_eq!(decimal_text(0.5), "0.5");
        assert_eq!(decimal_text(0.001_324_312), "0.001324312");
        assert_eq!(decimal_text(1.2e-7), "0.00000012");
        assert_eq!(decimal_text(-0.0), "0");
        assert_eq!(decimal_text(1e21), "1000000000000000000000");
    }

    #[test]
    fn query_encoding_is_the_string_that_gets_signed() {
        assert_eq!(join_query("/time", &[]), "/time");
        assert_eq!(
            join_query(
                "/order",
                &[
                    ("market", "BTC-EUR".to_string()),
                    ("orderId", "o 1".to_string())
                ]
            ),
            "/order?market=BTC-EUR&orderId=o%201"
        );
        assert_eq!(percent_encode("BTC-EUR,ETH-EUR"), "BTC-EUR%2CETH-EUR");
        assert!(uuid_shape("3f2504e0-4f89-11d3-9a0c-0305e82c3301"));
        assert!(!uuid_shape("lucina-BTC-EUR-buy-20261207-1100"));
        assert!(!uuid_shape(""));
        assert!(!is_safe_order_id("../order"));
        assert!(is_safe_order_id("o-1_2"));
    }

    #[test]
    fn tolerant_readers_accept_strings_and_numbers() {
        let row = json!({"bid": "1.5", "ask": 2, "timestamp": "1765100400000", "note": null});
        assert_eq!(decimal_of(&row, &["bid"]), Some(1.5));
        assert_eq!(decimal_of(&row, &["ask"]), Some(2.0));
        assert_eq!(decimal_of(&row, &["missing", "bid"]), Some(1.5));
        assert_eq!(decimal_of(&row, &["note"]), None);
        assert_eq!(whole_of(&row, &["timestamp"]), Some(1_765_100_400_000));
        assert_eq!(string_of(&row, &["bid"]), Some("1.5".to_string()));
        assert_eq!(string_of(&row, &["missing"]), None);
        assert_eq!(short_type(&json!([])), "array");
        assert_eq!(short_type(&Value::Null), "null");
        assert_eq!(
            millis_to_datetime(Some(now().timestamp_millis())),
            Some(now())
        );
        assert_eq!(
            millis_to_datetime(Some(1_765_100_400_000)),
            Some(Utc.with_ymd_and_hms(2025, 12, 7, 9, 40, 0).unwrap())
        );
        assert_eq!(millis_to_datetime(None), None);
        assert_eq!(truncate("ééé", 3), "é…");
    }

    /// A BTC-EUR market that places, so an order POST is really reached.
    async fn markets_for_btc(server: &MockServer, order: ResponseTemplate) {
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "BTC-EUR", "tickSize": "0.01", "quantityDecimals": 5, "notionalDecimals": 2}
            ])))
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(order)
            .mount(server)
            .await;
    }

    /// A market order for 0.5 BTC: it carries no price, so only the POST can fail here.
    fn market_order() -> OrderRequest {
        OrderRequest {
            order_type: OrderType::Market,
            limit_price: None,
            stop_price: None,
            ..limit_order(Side::Buy)
        }
    }

    #[tokio::test]
    async fn an_order_post_the_exchange_answers_badly_is_never_a_plain_failure() {
        // A 5xx from /order says the exchange was unhappy, not that the order was
        // rejected. Called a transport failure it would invite a resend, and Bitvavo has
        // no dedupe that survives a lost answer, so a resend places a second order.
        for status in [500u16, 502, 503] {
            let server = MockServer::start().await;
            markets_for_btc(
                &server,
                ResponseTemplate::new(status).set_body_string("service unavailable"),
            )
            .await;
            let error = live(&server)
                .place_order(&market_order())
                .await
                .unwrap_err();
            match error {
                BrokerError::OrderStateUnknown {
                    ref client_order_id,
                } => {
                    assert_eq!(
                        client_order_id, "lucina-BTC-EUR-buy-20261207-1100",
                        "{status} must be reported as an order that may exist"
                    );
                }
                other => panic!("expected an unknown order state for {status}, got {other:?}"),
            }
            let posts = server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|request| request.method == reqwest::Method::POST)
                .count();
            assert_eq!(posts, 1, "{status} must never be resent");
        }
    }

    #[tokio::test]
    async fn an_order_post_answered_with_nothing_readable_is_unknown_too() {
        // The request arrived and the answer fell apart on the way back: the order may
        // exist, so this is not a decode error the caller may act on as a refusal.
        let server = MockServer::start().await;
        markets_for_btc(
            &server,
            ResponseTemplate::new(200).set_body_string("<html>cloudflare</html>"),
        )
        .await;
        let error = live(&server)
            .place_order(&market_order())
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::OrderStateUnknown {
                    ref client_order_id
                } if client_order_id == "lucina-BTC-EUR-buy-20261207-1100"
            ),
            "{error:?}"
        );
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|request| request.method == reqwest::Method::POST)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn an_answer_that_says_no_stays_itself_on_an_order_post() {
        // A rate limit is the exchange answering, not a lost request: the caller has to be
        // able to tell the two apart, and 4xx refusals keep their status detail.
        let server = MockServer::start().await;
        markets_for_btc(
            &server,
            ResponseTemplate::new(429)
                .insert_header("Retry-After", "12")
                .set_body_string("too many requests"),
        )
        .await;
        let error = live(&server)
            .place_order(&market_order())
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::RateLimited {
                    retry_after_secs: 12
                }
            ),
            "{error:?}"
        );
    }

    /// Bitvavo v2.12.0 answers `pricePrecision: null` and validates a price against the
    /// market's `tickSize`, so the tick is what a price has to land on.
    #[test]
    fn a_price_is_rounded_to_the_tick_it_reports() {
        let tick = |text: &str| Tick::parse(text).expect("a documented tick");
        assert_eq!(
            priced(43_562.4, tick("1"), "price", "BTC-EUR").unwrap(),
            "43562",
            "a one-euro tick has no decimals to print"
        );
        assert_eq!(
            priced(43_562.4, tick("0.01"), "price", "BTC-EUR").unwrap(),
            "43562.4",
            "a tick that already fits leaves the price alone"
        );
        assert_eq!(
            priced(43_562.404, tick("0.1"), "price", "BTC-EUR").unwrap(),
            "43562.4"
        );
        assert_eq!(
            priced(1.0, tick("0.00010000"), "price", "DOGE-EUR").unwrap(),
            "1",
            "the trailing zeros of a tickSize are not decimals"
        );
        // A step coarse enough to move the order by more than half a percent is refused,
        // measured from the price that was asked for and not from the tick it snapped to.
        let error = priced(43_562.4, tick("1000"), "price", "BTC-EUR").unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(
            format!("{error}").contains("round"),
            "the refusal must say why: {error}"
        );
        // Text that is not a step at all is no tick, so prices get refused, not guessed.
        for text in ["", "0", "-1", "0.0", "not a number", "1e"] {
            assert!(Tick::parse(text).is_none(), "{text} is not a tickSize");
        }
        assert_eq!(
            Tick::parse("  0.010  ").map(|tick| tick.decimals),
            Some(2),
            "a tickSize may arrive with padding and trailing zeros"
        );
    }

    /// The three precisions Bitvavo documents today, applied to the three payload fields
    /// they govern — and `pricePrecision`, which it no longer fills in, ignored.
    #[tokio::test]
    async fn an_order_is_placed_at_the_precision_the_market_documents() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {
                    "symbol": "BTC-EUR",
                    "pricePrecision": null,
                    "tickSize": "1",
                    "quantityDecimals": 8,
                    "notionalDecimals": 2
                }
            ])))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-19", "market": "BTC-EUR", "side": "buy",
                "orderType": "limit", "status": "open", "amount": "0.12345679"
            })))
            .mount(&server)
            .await;

        let client = live(&server);
        client
            .place_order(&OrderRequest {
                limit_price: Some(43_562.4),
                quantity: 0.123456789,
                ..limit_order(Side::Buy)
            })
            .await
            .expect("a limit order inside the market's precision");
        client
            .place_order(&OrderRequest {
                order_type: OrderType::Market,
                quantity: 0.0,
                amount_quote: Some(25.123),
                limit_price: None,
                stop_price: None,
                ..limit_order(Side::Buy)
            })
            .await
            .expect("a market order sized in euro");

        let posts: Vec<Value> = server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|request| request.url.path() == "/order")
            .map(|request| request.body_json::<Value>().unwrap())
            .collect();
        assert_eq!(posts.len(), 2, "one POST per placement");
        assert_eq!(
            posts[0]["price"],
            json!("43562"),
            "the tick decides a price, not the null pricePrecision"
        );
        assert_eq!(
            posts[0]["amount"],
            json!("0.12345679"),
            "quantityDecimals still decides an amount"
        );
        assert_eq!(
            posts[1]["amountQuote"],
            json!("25.12"),
            "notionalDecimals decides a quote amount"
        );
    }

    /// A market row that states no `tickSize` still places what it can and refuses what it
    /// cannot price; decimal counts it omits fall back to the widest Bitvavo allows.
    #[tokio::test]
    async fn a_market_without_a_tick_places_nothing_that_carries_a_price() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/markets"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!([{"symbol": "BTC-EUR", "pricePrecision": null}])),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/order"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-20", "market": "BTC-EUR", "side": "buy",
                "orderType": "market", "status": "filled", "amount": "0.5"
            })))
            .mount(&server)
            .await;

        let client = live(&server);
        let error = client
            .place_order(&limit_order(Side::Buy))
            .await
            .unwrap_err();
        assert!(matches!(error, BrokerError::Refused(_)), "{error}");
        assert!(
            format!("{error}").contains("tickSize"),
            "the refusal must name the missing piece: {error}"
        );
        let error = client
            .place_order(&OrderRequest {
                order_type: OrderType::Stop,
                stop_price: Some(88_000.0),
                limit_price: None,
                ..limit_order(Side::Buy)
            })
            .await
            .unwrap_err();
        assert!(
            format!("{error}").contains("tickSize"),
            "a trigger is a price too: {error}"
        );

        // The same market takes a market order: it carries no price to round.
        client
            .place_order(&OrderRequest {
                order_type: OrderType::Market,
                limit_price: None,
                stop_price: None,
                ..limit_order(Side::Buy)
            })
            .await
            .expect("an amount needs no tick");
        let posts: Vec<Value> = server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|request| request.url.path() == "/order")
            .map(|request| request.body_json::<Value>().unwrap())
            .collect();
        assert_eq!(posts.len(), 1, "a refusal must not reach the exchange");
        assert_eq!(
            posts[0]["amount"],
            json!("0.5"),
            "a missing decimal count falls back to eight, and eight prints 0.5"
        );
    }

    /// A loopback listener that answers `GET /markets` and then hangs up on the order POST:
    /// the request bytes were written and the answer never came. wiremock cannot cut a
    /// connection it is serving, so this test serves the two itself and points the client at
    /// it with `with_base_url`, exactly as it points at a mock server. No host, URL or socket
    /// outside the adapter's own base URL is involved.
    fn markets_then_hangup_listener() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        let port = listener.local_addr().expect("bound address").port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buffer = [0u8; 1024];
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let Ok(read) = std::io::Read::read(&mut stream, &mut buffer) else {
                    continue;
                };
                if String::from_utf8_lossy(&buffer[..read]).starts_with("GET ") {
                    let table = r#"[{"symbol":"BTC-EUR","tickSize":"1","quantityDecimals":8}]"#;
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: \
                         {}\r\nconnection: close\r\n\r\n{table}",
                        table.len()
                    );
                    let _ = std::io::Write::write_all(&mut stream, answer.as_bytes());
                    let _ = std::io::Write::flush(&mut stream);
                }
                // The order POST — and anything after it — goes unanswered.
                drop(stream);
            }
        });
        format!("http://127.0.0.1:{port}")
    }

    #[tokio::test]
    async fn an_order_post_whose_connection_hangs_up_is_unknown() {
        let client = BitvavoClient::live(credentials(), authorization())
            .with_base_url(markets_then_hangup_listener())
            .with_operator_id(1);
        let error = client
            .place_order(&limit_order(Side::Buy))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                BrokerError::OrderStateUnknown {
                    ref client_order_id
                } if client_order_id == "lucina-BTC-EUR-buy-20261207-1100"
            ),
            "a POST cut off mid-conversation is not a transport failure: {error:?}"
        );
    }
}
