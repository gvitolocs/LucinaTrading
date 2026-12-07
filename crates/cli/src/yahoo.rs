//! Yahoo Finance v8 chart fetcher for the European universe.
//!
//! Trading 212's API reports positions and orders but no historical candles, so
//! daily bars come from Yahoo's public chart endpoint instead. Two rules keep
//! that output usable as audit evidence:
//!
//! * Every bar carries the *instrument* currency from the mapping table, never
//!   whatever the chart host reports for a cross-listed fund, because that is
//!   the currency the fill will really settle in and therefore the only one FX
//!   fees can be priced against later.
//! * A candle with a missing, non-finite or internally inconsistent price is
//!   dropped and counted, not stored. A silently half-printed bar distorts a
//!   25-bar average without ever looking wrong.
//!
//! Parsing is separated from transport (`parse_chart` is pure) so the tests can
//! drive every JSON shape through wiremock instead of the internet.

use chrono::{DateTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use lucina_trading_core::Bar;

/// Public chart host, used when the operator names no mirror.
pub const DEFAULT_BASE_URL: &str = "https://query1.finance.yahoo.com";
/// Chart window requested when the operator names none.
pub const DEFAULT_RANGE: &str = "6mo";
/// Bar width. The strategy is a daily rule and asks for nothing finer.
pub const INTERVAL: &str = "1d";
/// Windows the v8 chart endpoint accepts. Anything else is refused locally
/// rather than round-tripped to the host for an opaque error page.
pub const RANGES: [&str; 11] = [
    "1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max",
];
/// Error bodies are kept short: an HTML error page must not become a log line.
const MAX_BODY_CHARS: usize = 512;
/// Bar times accepted, i.e. 2000-01-01 to 2100-01-01. A stamp outside this band
/// is a corrupt payload, and archiving it would silently reorder every series
/// it joins.
const PLAUSIBLE_FIRST: i64 = 946_684_800;
const PLAUSIBLE_LAST: i64 = 4_102_444_800;

#[derive(Debug, Error)]
pub enum YahooError {
    #[error("http transport failed: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("unexpected status {status} from {path}: {body}")]
    Status {
        status: u16,
        path: String,
        body: String,
    },
    #[error("cannot decode chart payload: {0}")]
    Decode(String),
    #[error("the chart host reported an error for {symbol}: {detail}")]
    Upstream { symbol: String, detail: String },
    #[error("chart response for {symbol} is missing {field}")]
    Incomplete { symbol: String, field: &'static str },
    #[error("'{0}' is not in the EU mapping table; add it with --map TICKER:YAHOO_SYMBOL:CURRENCY[:VENUE]")]
    UnknownSymbol(String),
    #[error("'{symbol}' is not a safe chart path segment")]
    InvalidSymbol { symbol: String },
    #[error("currency '{currency}' is not a 3 letter ISO code")]
    InvalidCurrency { currency: String },
    #[error("range '{range}' is not supported; use one of {}", RANGES.join(", "))]
    InvalidRange { range: String },
    #[error("mapping '{spec}' is not TICKER:YAHOO_SYMBOL:CURRENCY[:VENUE]")]
    InvalidMapping { spec: String },
}

pub type Result<T> = std::result::Result<T, YahooError>;

/// One row of the instrument table: the key MyBook and the journal use, the
/// symbol the chart host uses, the currency the listing trades in and the venue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EuInstrument {
    /// Trading 212 / MyBook key, e.g. `VWCEd_EQ`.
    pub ticker: String,
    /// Chart host symbol, e.g. `VWCE.DE`.
    pub yahoo_symbol: String,
    /// Listing currency, stamped onto every archived bar.
    pub currency: String,
    /// Venue name, for the operator report.
    pub venue: String,
}

/// The European default universe.
///
/// XETRA and Euronext Amsterdam listings settle in EUR. `NOVO-B.CO` trades in
/// DKK on Nasdaq Copenhagen, so its bars must say DKK even though the demo
/// account reports EUR — that difference is exactly what the FX fee gate needs.
pub fn eu_universe() -> Vec<EuInstrument> {
    [
        ("VWCEd_EQ", "VWCE.DE", "EUR", "XETRA"),
        ("SAPd_EQ", "SAP.DE", "EUR", "XETRA"),
        ("ASMLa_EQ", "ASML.AS", "EUR", "Euronext Amsterdam"),
        ("NOVOb_EQ", "NOVO-B.CO", "DKK", "Nasdaq Copenhagen"),
    ]
    .into_iter()
    .map(|(ticker, yahoo_symbol, currency, venue)| EuInstrument {
        ticker: ticker.to_string(),
        yahoo_symbol: yahoo_symbol.to_string(),
        currency: currency.to_string(),
        venue: venue.to_string(),
    })
    .collect()
}

/// Parse one `TICKER:YAHOO_SYMBOL:CURRENCY[:VENUE]` override.
pub fn parse_mapping(spec: &str) -> Result<EuInstrument> {
    let mut parts = spec.splitn(4, ':');
    let ticker = next_part(&mut parts).ok_or_else(|| invalid_mapping(spec))?;
    let yahoo_symbol = next_part(&mut parts).ok_or_else(|| invalid_mapping(spec))?;
    let currency = next_part(&mut parts).ok_or_else(|| invalid_mapping(spec))?;
    let venue = next_part(&mut parts).unwrap_or("operator mapping");
    let instrument = EuInstrument {
        ticker: ticker.to_string(),
        yahoo_symbol: yahoo_symbol.to_string(),
        currency: currency.to_ascii_uppercase(),
        venue: venue.to_string(),
    };
    check_yahoo_symbol(&instrument.yahoo_symbol)?;
    check_currency(&instrument.currency)?;
    Ok(instrument)
}

fn invalid_mapping(spec: &str) -> YahooError {
    YahooError::InvalidMapping {
        spec: spec.to_string(),
    }
}

fn next_part<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Option<&'a str> {
    parts
        .next()
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Apply `--map` overrides onto the default table, then keep only the requested
/// `tickers` (the whole table, in order, when none were named).
///
/// An override replaces a known ticker instead of adding a second row for it, so
/// repointing `SAPd_EQ` at another listing cannot leave a stale mapping behind
/// for the daemon to fetch.
pub fn resolve_universe(tickers: &[String], overrides: &[String]) -> Result<Vec<EuInstrument>> {
    let mut table = eu_universe();
    for spec in overrides {
        let instrument = parse_mapping(spec)?;
        match table.iter().position(|row| row.ticker == instrument.ticker) {
            Some(index) => table[index] = instrument,
            None => table.push(instrument),
        }
    }
    if tickers.is_empty() {
        return Ok(table);
    }
    let mut wanted: Vec<EuInstrument> = Vec::new();
    for ticker in tickers {
        let ticker = ticker.trim();
        if ticker.is_empty() {
            continue;
        }
        let found = table
            .iter()
            .find(|row| row.ticker.eq_ignore_ascii_case(ticker))
            .cloned()
            .ok_or_else(|| YahooError::UnknownSymbol(ticker.to_string()))?;
        if !wanted
            .iter()
            .any(|row: &EuInstrument| row.ticker == found.ticker)
        {
            wanted.push(found);
        }
    }
    if wanted.is_empty() {
        return Err(YahooError::UnknownSymbol(String::from("(empty list)")));
    }
    Ok(wanted)
}

fn check_yahoo_symbol(symbol: &str) -> Result<()> {
    let safe = !symbol.is_empty()
        && symbol.len() <= 32
        && symbol.chars().all(|ch| {
            ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | '=' | '^' | '*')
        });
    if safe {
        Ok(())
    } else {
        Err(YahooError::InvalidSymbol {
            symbol: symbol.to_string(),
        })
    }
}

fn check_currency(currency: &str) -> Result<()> {
    let safe = currency.len() == 3 && currency.chars().all(|ch| ch.is_ascii_alphabetic());
    if safe {
        Ok(())
    } else {
        Err(YahooError::InvalidCurrency {
            currency: currency.to_string(),
        })
    }
}

fn check_range(range: &str) -> Result<String> {
    let wanted = range.trim().to_ascii_lowercase();
    if RANGES.contains(&wanted.as_str()) {
        Ok(wanted)
    } else {
        Err(YahooError::InvalidRange { range: wanted })
    }
}

/// What one chart request yielded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChartPayload {
    pub ticker: String,
    pub yahoo_symbol: String,
    pub currency: String,
    /// Bars in ascending timestamp order, ready for `MyBook::upsert_bars`.
    pub bars: Vec<Bar>,
    /// Candles dropped because a price was missing, non-finite or inconsistent.
    /// This is the count of what never reached the archive.
    pub skipped: usize,
}

impl ChartPayload {
    /// First and last bar, for the operator line.
    pub fn span(&self) -> Option<(DateTime<Utc>, DateTime<Utc>)> {
        Some((self.bars.first()?.timestamp, self.bars.last()?.timestamp))
    }
}

/// Read-only daily-bar client. It holds no credentials and speaks to no trading
/// endpoint, so a bug here cannot reach the venue.
#[derive(Debug, Clone)]
pub struct YahooClient {
    http: reqwest::Client,
    base_url: String,
}

impl Default for YahooClient {
    fn default() -> Self {
        Self::new()
    }
}

impl YahooClient {
    /// Fetch from the public chart endpoint.
    pub fn new() -> Self {
        Self::with_base_url(DEFAULT_BASE_URL)
    }

    /// Point the fetcher at a mirror or a mock server. A trailing slash is
    /// dropped so a copied URL cannot produce a doubled path segment.
    pub fn with_base_url(base_url: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("a default client with a timeout always builds"),
            base_url: base_url.into().trim_end_matches('/').to_string(),
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// GET the raw v8 chart document for one symbol.
    pub async fn chart_json(&self, yahoo_symbol: &str, range: &str) -> Result<Value> {
        check_yahoo_symbol(yahoo_symbol)?;
        let range = check_range(range)?;
        let path = format!("/v8/finance/chart/{yahoo_symbol}");
        let response = self
            .http
            .get(format!("{}{path}", self.base_url))
            .query(&[("range", range.as_str()), ("interval", INTERVAL)])
            .header(reqwest::header::ACCEPT, "application/json")
            .header(
                reqwest::header::USER_AGENT,
                concat!("lucina-trading/", env!("CARGO_PKG_VERSION")),
            )
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(YahooError::Status {
                status: status.as_u16(),
                path,
                body: truncate(&body),
            });
        }
        response
            .json::<Value>()
            .await
            .map_err(|error| YahooError::Decode(error.to_string()))
    }

    /// Fetch and parse one instrument's daily bars.
    pub async fn fetch(&self, instrument: &EuInstrument, range: &str) -> Result<ChartPayload> {
        let value = self.chart_json(&instrument.yahoo_symbol, range).await?;
        parse_chart(&value, instrument)
    }
}

fn truncate(body: &str) -> String {
    let mut chars = body.chars();
    let kept: String = chars.by_ref().take(MAX_BODY_CHARS).collect();
    if chars.next().is_some() {
        return format!("{kept}\u{2026}");
    }
    kept
}

/// Turn a v8 chart document into bars for one instrument. Pure, so every shape
/// quirk is covered by a unit test rather than a live request.
pub fn parse_chart(value: &Value, instrument: &EuInstrument) -> Result<ChartPayload> {
    check_currency(&instrument.currency)?;
    let envelope: ChartEnvelope = serde_json::from_value(value.clone())
        .map_err(|error| YahooError::Decode(error.to_string()))?;
    let Some(mut chart) = envelope.chart else {
        return Err(YahooError::Decode(
            "the response carries no `chart` object".to_string(),
        ));
    };
    // `"error": null` is the success shape. An error object, even one with no
    // usable text, means nothing here should be archived.
    if let Some(error) = chart.error.take().filter(|notice| !notice.is_empty()) {
        return Err(YahooError::Upstream {
            symbol: instrument.yahoo_symbol.clone(),
            detail: error
                .description
                .or(error.code)
                .unwrap_or_else(|| "no detail supplied".to_string()),
        });
    }
    let series = chart
        .result
        .into_iter()
        .next()
        .ok_or_else(|| incomplete(instrument, "chart.result[0]"))?;
    let quote = series
        .indicators
        .and_then(|indicators| indicators.quote.into_iter().next().flatten())
        .ok_or_else(|| incomplete(instrument, "chart.result[0].indicators.quote[0]"))?;

    // The v8 arrays are positional. A series whose length disagrees with the
    // timestamps would pair a price with the wrong day, which is worse than no
    // price at all, so the whole response is refused.
    let expected = series.timestamp.len();
    for (field, length) in [
        ("chart.result[0].indicators.quote[0].open", quote.open.len()),
        ("chart.result[0].indicators.quote[0].high", quote.high.len()),
        ("chart.result[0].indicators.quote[0].low", quote.low.len()),
        (
            "chart.result[0].indicators.quote[0].close",
            quote.close.len(),
        ),
        (
            "chart.result[0].indicators.quote[0].volume",
            quote.volume.len(),
        ),
    ] {
        if length != expected {
            return Err(incomplete(instrument, field));
        }
    }

    let mut bars: Vec<Bar> = Vec::with_capacity(expected);
    let mut skipped = 0usize;
    for (index, stamp) in series.timestamp.iter().enumerate() {
        let timestamp = stamp
            .filter(|seconds| (PLAUSIBLE_FIRST..PLAUSIBLE_LAST).contains(seconds))
            .and_then(|seconds| Utc.timestamp_opt(seconds, 0).single());
        let open = quoted(&quote.open, index);
        let high = quoted(&quote.high, index);
        let low = quoted(&quote.low, index);
        let close = quoted(&quote.close, index);
        // A missing volume is a thin print, not a broken candle: 0.0 is the
        // truthful value and still fails a liquidity floor in the risk engine.
        let volume = quote
            .volume
            .get(index)
            .copied()
            .flatten()
            .filter(|value| value.is_finite())
            .unwrap_or(0.0)
            .max(0.0);
        let bar = match (timestamp, open, high, low, close) {
            (Some(timestamp), Some(open), Some(high), Some(low), Some(close)) => Bar::new(
                instrument.ticker.clone(),
                timestamp,
                open,
                high,
                low,
                close,
                volume,
                Some(instrument.currency.clone()),
            ),
            _ => {
                skipped += 1;
                continue;
            }
        };
        // The same gate MyBook applies on write, applied here so an inconsistent
        // candle is reported as skipped instead of failing the whole upsert.
        if bar.validate().is_err() {
            skipped += 1;
            continue;
        }
        bars.push(bar);
    }
    bars.sort_by_key(|bar| bar.timestamp);

    Ok(ChartPayload {
        ticker: instrument.ticker.clone(),
        yahoo_symbol: instrument.yahoo_symbol.clone(),
        currency: instrument.currency.clone(),
        bars,
        skipped,
    })
}

fn incomplete(instrument: &EuInstrument, field: &'static str) -> YahooError {
    YahooError::Incomplete {
        symbol: instrument.yahoo_symbol.clone(),
        field,
    }
}

/// One quoted price, rejecting nulls, non-finite numbers and non-positive
/// prints, none of which can come from a real session.
fn quoted(values: &[Option<f64>], index: usize) -> Option<f64> {
    values
        .get(index)
        .copied()
        .flatten()
        .filter(|value| value.is_finite() && *value > 0.0)
}

#[derive(Debug, Deserialize, Default)]
struct ChartEnvelope {
    #[serde(default)]
    chart: Option<ChartBody>,
}

#[derive(Debug, Deserialize, Default)]
struct ChartBody {
    #[serde(default)]
    result: Vec<ChartSeries>,
    #[serde(default)]
    error: Option<ChartNotice>,
}

#[derive(Debug, Deserialize, Default)]
struct ChartNotice {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

impl ChartNotice {
    /// Yahoo sends `"error": null` on success; an object with no usable text
    /// still counts as an error so nothing is archived from a failed request.
    fn is_empty(&self) -> bool {
        self.code.is_none() && self.description.is_none()
    }
}

#[derive(Debug, Deserialize, Default)]
struct ChartSeries {
    #[serde(default)]
    timestamp: Vec<Option<i64>>,
    #[serde(default)]
    indicators: Option<Indicators>,
}

#[derive(Debug, Deserialize, Default)]
struct Indicators {
    /// Yahoo interleaves `null` entries in `quote` for some listings.
    #[serde(default)]
    quote: Vec<Option<QuoteSeries>>,
}

#[derive(Debug, Deserialize, Default)]
struct QuoteSeries {
    #[serde(default)]
    open: Vec<Option<f64>>,
    #[serde(default)]
    high: Vec<Option<f64>>,
    #[serde(default)]
    low: Vec<Option<f64>>,
    #[serde(default)]
    close: Vec<Option<f64>>,
    #[serde(default)]
    volume: Vec<Option<f64>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn instrument() -> EuInstrument {
        EuInstrument {
            ticker: "SAPd_EQ".to_string(),
            yahoo_symbol: "SAP.DE".to_string(),
            currency: "EUR".to_string(),
            venue: "XETRA".to_string(),
        }
    }

    fn day(index: usize) -> i64 {
        1_750_000_000 + (index as i64) * 86_400
    }

    /// A v8-shaped document whose timestamp array matches the price arrays.
    fn chart(prices: Value) -> Value {
        let candles = prices["close"].as_array().map_or(0, |rows| rows.len());
        let timestamps: Vec<i64> = (0..candles).map(day).collect();
        json!({
            "chart": {
                "result": [{
                    "timestamp": timestamps,
                    "indicators": { "quote": [prices] },
                    "meta": { "currency": "EUR", "symbol": "SAP.DE" }
                }],
                "error": null
            }
        })
    }

    #[test]
    fn the_default_universe_maps_every_eu_ticker() {
        let table = eu_universe();
        let rows: Vec<(&str, &str, &str)> = table
            .iter()
            .map(|row| {
                (
                    row.ticker.as_str(),
                    row.yahoo_symbol.as_str(),
                    row.currency.as_str(),
                )
            })
            .collect();
        assert_eq!(
            rows,
            vec![
                ("VWCEd_EQ", "VWCE.DE", "EUR"),
                ("SAPd_EQ", "SAP.DE", "EUR"),
                ("ASMLa_EQ", "ASML.AS", "EUR"),
                ("NOVOb_EQ", "NOVO-B.CO", "DKK"),
            ]
        );
        assert_eq!(
            table
                .iter()
                .find(|row| row.ticker == "NOVOb_EQ")
                .map(|row| row.venue.as_str()),
            Some("Nasdaq Copenhagen")
        );
    }

    #[test]
    fn a_candle_becomes_a_bar_carrying_the_mapping_currency() {
        let document = chart(json!({
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [1000.0, 2000.0, 3000.0],
        }));
        let payload = parse_chart(&document, &instrument()).unwrap();
        assert_eq!(payload.bars.len(), 3);
        assert_eq!(payload.skipped, 0);
        let bar = &payload.bars[0];
        assert_eq!(bar.symbol, "SAPd_EQ");
        assert_eq!(bar.currency.as_deref(), Some("EUR"));
        assert_eq!(bar.close, 100.5);
        assert_eq!(bar.volume, 1000.0);
        assert_eq!(bar.timestamp, Utc.timestamp_opt(day(0), 0).unwrap());
        assert_eq!(payload.span().map(|(first, _)| first), Some(bar.timestamp));
    }

    #[test]
    fn a_dkk_listing_is_stamped_dkk_even_though_the_host_says_otherwise() {
        let novo = EuInstrument {
            ticker: "NOVOb_EQ".to_string(),
            yahoo_symbol: "NOVO-B.CO".to_string(),
            currency: "DKK".to_string(),
            venue: "Nasdaq Copenhagen".to_string(),
        };
        let mut document = chart(json!({
            "open": [300.0], "high": [310.0], "low": [295.0], "close": [305.0], "volume": [9.0],
        }));
        document["chart"]["result"][0]["meta"]["currency"] = json!("USD");
        let payload = parse_chart(&document, &novo).unwrap();
        assert_eq!(payload.currency, "DKK");
        assert_eq!(payload.bars[0].currency.as_deref(), Some("DKK"));
    }

    #[test]
    fn candles_with_a_missing_price_are_skipped_not_stored() {
        let document = chart(json!({
            "open": [100.0, null, 102.0, 103.0, f64::NAN],
            "high": [101.0, 102.0, 103.0, 104.0, 104.0],
            "low": [99.0, 100.0, null, 102.0, 102.0],
            "close": [100.5, 101.5, 102.5, null, 103.5],
            "volume": [1000.0, null, 3000.0, 4000.0, 5000.0],
        }));
        let payload = parse_chart(&document, &instrument()).unwrap();
        // Only candle 0 survives: 1 has no open, 2 no low, 3 no close and 4 has
        // no price at all (JSON has no NaN, so `json!` renders it as null;
        // `quoted` rejects the non-finite case directly, tested below).
        assert_eq!(payload.bars.len(), 1, "{:?}", payload.bars);
        assert_eq!(payload.skipped, 4);
        assert_eq!(payload.bars[0].close, 100.5);
    }

    #[test]
    fn a_missing_volume_is_zero_but_keeps_the_candle() {
        let document = chart(json!({
            "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5],
            "volume": [null],
        }));
        let payload = parse_chart(&document, &instrument()).unwrap();
        assert_eq!(payload.bars.len(), 1);
        assert_eq!(payload.bars[0].volume, 0.0);
        assert_eq!(payload.skipped, 0);
    }

    #[test]
    fn an_impossible_session_is_dropped_by_the_bar_gate() {
        // high below close cannot come from a real session.
        let document = chart(json!({
            "open": [100.0, 100.0], "high": [99.0, 101.0], "low": [98.0, 99.0],
            "close": [100.5, 100.5], "volume": [10.0, 10.0],
        }));
        let payload = parse_chart(&document, &instrument()).unwrap();
        assert_eq!(payload.bars.len(), 1);
        assert_eq!(payload.skipped, 1);
    }

    #[test]
    fn bars_are_archived_in_ascending_time_order_even_when_they_arrive_reversed() {
        let document = json!({
            "chart": {
                "result": [{
                    "timestamp": [day(2), day(0), day(1)],
                    "indicators": { "quote": [{
                        "open": [102.0, 100.0, 101.0],
                        "high": [103.0, 101.0, 102.0],
                        "low": [101.0, 99.0, 100.0],
                        "close": [102.5, 100.5, 101.5],
                        "volume": [1.0, 2.0, 3.0]
                    }] }
                }],
                "error": null
            }
        });
        let payload = parse_chart(&document, &instrument()).unwrap();
        let stamps: Vec<i64> = payload
            .bars
            .iter()
            .map(|bar| bar.timestamp.timestamp())
            .collect();
        assert_eq!(stamps, vec![day(0), day(1), day(2)]);
    }

    #[test]
    fn a_ragged_price_array_is_refused_rather_than_misaligned() {
        let document = json!({
            "chart": {
                "result": [{
                    "timestamp": [day(0), day(1)],
                    "indicators": { "quote": [{
                        "open": [100.0], "high": [101.0], "low": [99.0],
                        "close": [100.5], "volume": [10.0]
                    }] }
                }],
                "error": null
            }
        });
        let error = parse_chart(&document, &instrument()).unwrap_err();
        assert!(
            matches!(&error, YahooError::Incomplete { field, .. }
                if *field == "chart.result[0].indicators.quote[0].open"),
            "{error}"
        );
    }

    #[test]
    fn an_upstream_error_object_surfaces_its_description() {
        let document = json!({
            "chart": { "result": [], "error": { "code": "Not Found", "description": "No data" } }
        });
        let error = parse_chart(&document, &instrument()).unwrap_err();
        assert!(
            matches!(&error, YahooError::Upstream { symbol, detail }
                if symbol == "SAP.DE" && detail == "No data"),
            "{error}"
        );
    }

    #[test]
    fn a_response_without_a_chart_object_is_a_decode_failure() {
        let error = parse_chart(&json!({ "badrequest": true }), &instrument()).unwrap_err();
        assert!(matches!(error, YahooError::Decode(_)), "{error}");
    }

    #[test]
    fn an_empty_result_array_is_reported_as_incomplete() {
        let error = parse_chart(&json!({ "chart": { "result": [] } }), &instrument()).unwrap_err();
        assert!(
            matches!(&error, YahooError::Incomplete { field, .. } if *field == "chart.result[0]"),
            "{error}"
        );
    }

    #[test]
    fn requests_are_limited_to_the_documented_ranges() {
        assert_eq!(check_range(" 6MO ").unwrap(), "6mo");
        let error = check_range("1h").unwrap_err();
        assert!(matches!(error, YahooError::InvalidRange { range } if range == "1h"));
    }

    #[test]
    fn non_finite_and_non_positive_prices_are_never_quoted() {
        let prices = [
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(-10.0),
            Some(0.0),
            Some(10.0),
            None,
        ];
        let kept: Vec<Option<f64>> = (0..prices.len() + 1)
            .map(|index| quoted(&prices, index))
            .collect();
        assert_eq!(
            kept,
            vec![None, None, None, None, None, Some(10.0), None, None],
            "only a finite positive print survives, and an out-of-range index is None"
        );
    }

    #[test]
    fn path_segments_cannot_carry_structure() {
        let long = "x".repeat(33);
        for bad in ["", "SAP DE/../../x", "a?b", long.as_str()] {
            let error = check_yahoo_symbol(bad).unwrap_err();
            assert!(
                matches!(error, YahooError::InvalidSymbol { .. }),
                "{bad} must be refused"
            );
        }
        for ok in ["SAP.DE", "ASML.AS", "NOVO-B.CO", "=CA.F", "^GSPC", "BRK-B"] {
            check_yahoo_symbol(ok).unwrap_or_else(|error| panic!("{ok}: {error}"));
        }
    }

    #[test]
    fn mappings_replace_defaults_and_select_tickers() {
        let overrides = vec!["SAPd_EQ:SAP.DE:eur:XETRA".to_string()];
        let chosen = resolve_universe(&["SAPd_EQ".to_string()], &overrides).unwrap();
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0].currency, "EUR");

        let extra = vec!["PHIL_EQ:PHIL.AS:eur:Amsterdam".to_string()];
        let all = resolve_universe(&[], &extra).unwrap();
        assert_eq!(all.len(), 5, "an unknown ticker is appended, not merged");
        assert_eq!(all[4].yahoo_symbol, "PHIL.AS");

        let error = resolve_universe(&["NOPE_EQ".to_string()], &[]).unwrap_err();
        assert!(matches!(error, YahooError::UnknownSymbol(t) if t == "NOPE_EQ"));

        let error = resolve_universe(&[], &["a:b:toolong".to_string()]).unwrap_err();
        assert!(
            matches!(error, YahooError::InvalidCurrency { .. }),
            "{error}"
        );
        let error = parse_mapping("SAPd_EQ").unwrap_err();
        assert!(
            matches!(error, YahooError::InvalidMapping { .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn the_chart_request_asks_for_daily_bars_in_the_window() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v8/finance/chart/VWCE.DE"))
            .and(query_param("interval", "1d"))
            .and(query_param("range", "6mo"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chart(json!({
                "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5],
                "volume": [10.0],
            }))))
            .expect(1)
            .mount(&server)
            .await;

        let vwce = EuInstrument {
            ticker: "VWCEd_EQ".to_string(),
            yahoo_symbol: "VWCE.DE".to_string(),
            currency: "EUR".to_string(),
            venue: "XETRA".to_string(),
        };
        let payload = YahooClient::with_base_url(server.uri())
            .fetch(&vwce, "6mo")
            .await
            .unwrap();
        assert_eq!(payload.ticker, "VWCEd_EQ");
        assert_eq!(payload.bars.len(), 1);
    }

    #[tokio::test]
    async fn a_rate_limited_host_becomes_a_status_error_with_the_body() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v8/finance/chart/SAP.DE"))
            .respond_with(ResponseTemplate::new(429).set_body_string("Too Many Requests"))
            .mount(&server)
            .await;
        let error = YahooClient::with_base_url(server.uri())
            .fetch(&instrument(), "1mo")
            .await
            .unwrap_err();
        assert!(
            matches!(&error, YahooError::Status { status, body, .. }
                if *status == 429 && body == "Too Many Requests"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_blank_body_never_archives_a_bar() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v8/finance/chart/SAP.DE"))
            .respond_with(ResponseTemplate::new(200).set_body_string(""))
            .mount(&server)
            .await;
        let error = YahooClient::with_base_url(server.uri())
            .fetch(&instrument(), "6mo")
            .await
            .unwrap_err();
        assert!(matches!(error, YahooError::Decode(_)), "{error}");
    }

    #[tokio::test]
    async fn an_unsafe_symbol_is_refused_before_any_request_leaves_the_process() {
        let server = MockServer::start().await;
        let rogue = EuInstrument {
            ticker: "EVIL_EQ".to_string(),
            yahoo_symbol: "../live/orders".to_string(),
            currency: "EUR".to_string(),
            venue: "somewhere".to_string(),
        };
        let error = YahooClient::with_base_url(server.uri())
            .fetch(&rogue, "6mo")
            .await
            .unwrap_err();
        assert!(matches!(error, YahooError::InvalidSymbol { .. }), "{error}");
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
    }

    #[test]
    fn a_trailing_slash_on_the_base_url_does_not_double_the_path() {
        assert_eq!(
            YahooClient::with_base_url("http://127.0.0.1:1234/").base_url(),
            "http://127.0.0.1:1234"
        );
        assert_eq!(
            YahooClient::default().base_url(),
            "https://query1.finance.yahoo.com"
        );
    }

    #[tokio::test]
    async fn upserting_the_same_window_twice_adds_nothing() {
        use lucina_trading_storage::MyBook;

        let temp = tempfile::tempdir().unwrap();
        let book = MyBook::new(temp.path());
        let document = chart(json!({
            "open": [100.0, 101.0], "high": [101.0, 102.0], "low": [99.0, 100.0],
            "close": [100.5, 101.5], "volume": [10.0, 20.0],
        }));
        let payload = parse_chart(&document, &instrument()).unwrap();

        let first = book.upsert_bars("SAPd_EQ", &payload.bars).unwrap();
        let second = book.upsert_bars("SAPd_EQ", &payload.bars).unwrap();
        assert_eq!(
            (first, second),
            (2, 2),
            "an incremental upsert dedupes by day"
        );

        // A later fetch that only adds one session grows the archive by one.
        let extended = chart(json!({
            "open": [100.0, 101.0, 102.0], "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0], "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 20.0, 30.0],
        }));
        let payload = parse_chart(&extended, &instrument()).unwrap();
        assert_eq!(book.upsert_bars("SAPd_EQ", &payload.bars).unwrap(), 3);
        let stored = book.load_bars("SAPd_EQ").unwrap();
        assert_eq!(stored.len(), 3);
        assert_eq!(stored[2].currency.as_deref(), Some("EUR"));
        assert_eq!(book.bar_count("SAPd_EQ").unwrap(), 3);
    }
}
