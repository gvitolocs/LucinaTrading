//! What the world outside the archive is saying: what the venue really charges, what the
//! crowd feels, what the perps are paying to be long, and what the wire is reporting.
//!
//! Four independent sources, and one rule that governs all of them: **a source that does
//! not answer degrades, it does not fail.** Each gets [`SOURCE_TIMEOUT`] to reply; a source
//! that times out, refuses or answers with something unparseable comes back as
//! `status: "unavailable"` carrying the reason, and the composite is built from whatever
//! did answer with its `confidence` lowered accordingly. A context that quietly invented a
//! spread or a sentiment reading would be worse than no context at all, because it would
//! be read as evidence.
//!
//! Parsing is separated from transport — every `parse_*` and `score_*` function here is
//! pure — so the whole surface can be driven through wiremock instead of the internet, and
//! so a lexicon can be read by an operator rather than only executed by one.
//!
//! Nothing here is a prediction. Fear and greed is a *contrarian* input, funding is a
//! *crowding* input, and news is a *direction* input; the composite says which of the
//! three the evidence points at, and the scenario engine turns that into a regime to
//! simulate rather than a trade to take.

use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::Value;

use lucina_trading_broker::bitvavo::{normalize_market, BitvavoClient, BookQuote};

/// How long any one source gets to answer. A context request is bounded by this per
/// source, not by the slowest feed on the internet.
pub const SOURCE_TIMEOUT: Duration = Duration::from_secs(5);

/// The venue's public API, used when the operator names no mirror.
pub const DEFAULT_BITVAVO_BASE_URL: &str = lucina_trading_broker::bitvavo::BITVAVO_BASE_URL;
/// Fear & Greed, seven days of it so the delta is a delta and not a guess.
pub const DEFAULT_FNG_URL: &str = "https://api.alternative.me/fng/?limit=7";
/// Binance's perp premium index: mark, index and the funding rate being paid right now.
pub const DEFAULT_FUNDING_URL: &str = "https://fapi.binance.com/fapi/v1/premiumIndex";
/// Two crypto wires that answer without a key.
pub const DEFAULT_NEWS_URLS: [&str; 2] = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
];
/// Google News RSS for the asset itself, appended to the two wires above.
pub const DEFAULT_NEWS_QUERY_URL: &str = "https://news.google.com/rss/search?q=";

/// Bitvavo's published retail maker tier, in basis points a side.
pub const BITVAVO_MAKER_FEE_BPS: f64 = 15.0;
/// The published retail taker tier, in basis points a side.
pub const BITVAVO_TAKER_FEE_BPS: f64 = 25.0;
/// What a market order gives up per side beyond the fee: half the spread, plus a five
/// basis point allowance for the book moving under the order.
pub const TAKER_SLIPPAGE_BPS_PER_SIDE: f64 = 5.0;
/// A day's move past which the venue is treated as having already moved.
pub const VOLATILE_CHANGE_24H_PCT: f64 = 6.0;
/// Headlines kept after filtering and ranking.
pub const MAX_KEPT_HEADLINES: usize = 10;

/// How far a funding rate is pushed before the crowding score saturates. Fifty basis
/// points per period is an extreme print, not a normal one.
pub const FULL_FUNDING_BPS: f64 = 50.0;
/// How far a basis is pushed before the crowding score saturates.
pub const FULL_BASIS_BPS: f64 = 100.0;

/// Weights of the three directional feeds in the composite. News carries the most because
/// it is the only one that describes an event; sentiment and positioning are both read
/// against the crowd, so together they carry the rest. These are a judgment about how to
/// weigh evidence, not a measurement, and they are stated here so an operator can disagree.
pub const NEWS_WEIGHT: f64 = 0.4;
pub const SENTIMENT_WEIGHT: f64 = 0.3;
pub const POSITIONING_WEIGHT: f64 = 0.3;

/// How many feeds have to answer before the context is called confident.
pub const FEED_COUNT: f64 = 4.0;

/// Whether a source answered. `Unavailable` is a result, not an error: the record still
/// exists, its live fields are placeholders, and `detail` says why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedStatus {
    Ok,
    Unavailable,
}

impl FeedStatus {
    pub fn answered(self) -> bool {
        self == FeedStatus::Ok
    }
}

/// How much high-impact event risk the wire is carrying.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventRisk {
    Low,
    Elevated,
    High,
}

impl EventRisk {
    /// Hits are counted, not guessed at: one term across the kept headlines is a whisper,
    /// two or more is a room full of people saying the same thing.
    pub fn from_hits(hits: usize) -> Self {
        match hits {
            0 => EventRisk::Low,
            1..=2 => EventRisk::Elevated,
            _ => EventRisk::High,
        }
    }
}

impl std::fmt::Display for EventRisk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            EventRisk::Low => "low",
            EventRisk::Elevated => "elevated",
            EventRisk::High => "high",
        };
        f.write_str(label)
    }
}

/// What the venue charges and what its book looks like this instant.
///
/// The fee schedule is published and always known; the spread-derived round trips are not,
/// because they depend on a book that may not have answered. When `status` is
/// `Unavailable`, every live field is a placeholder and must not be read as a price.
#[derive(Debug, Clone, Serialize)]
pub struct VenueContext {
    pub market: String,
    pub status: FeedStatus,
    pub detail: Option<String>,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub mid: Option<f64>,
    pub spread_bps: Option<f64>,
    /// `(bid_size - ask_size) / (bid_size + ask_size)`: positive when the bid side is the
    /// heavier book. `None` when the venue quoted no size at all.
    pub book_imbalance: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub volume_24h_quote: Option<f64>,
    pub maker_fee_bps: f64,
    pub taker_fee_bps: f64,
    /// `2 * maker_fee + spread`: what a resting order costs to get in and out.
    pub maker_round_trip_bps: Option<f64>,
    /// `2 * taker_fee + spread + 2 * slippage`: what crossing the book costs.
    pub taker_round_trip_bps: Option<f64>,
}

impl VenueContext {
    /// The record a venue that did not answer leaves behind. The fee schedule is published
    /// and always known; every live field is a placeholder, and `detail` says why.
    fn unavailable(market: &str, detail: String) -> VenueContext {
        VenueContext {
            market: market.to_string(),
            status: FeedStatus::Unavailable,
            detail: Some(detail),
            bid: None,
            ask: None,
            mid: None,
            spread_bps: None,
            book_imbalance: None,
            change_24h_pct: None,
            volume_24h_quote: None,
            maker_fee_bps: BITVAVO_MAKER_FEE_BPS,
            taker_fee_bps: BITVAVO_TAKER_FEE_BPS,
            maker_round_trip_bps: None,
            taker_round_trip_bps: None,
        }
    }

    fn from_book(quote: &BookQuote, ticker: Ticker24h) -> VenueContext {
        let mid = quote.mid();
        let spread_bps = if mid > 0.0 {
            Some((quote.ask - quote.bid) / mid * 10_000.0)
        } else {
            None
        };
        let total_size = quote.bid_size + quote.ask_size;
        let imbalance = if total_size > 0.0 {
            Some((quote.bid_size - quote.ask_size) / total_size)
        } else {
            None
        };
        let spread = spread_bps.unwrap_or(0.0);
        VenueContext {
            market: quote.market.clone(),
            status: FeedStatus::Ok,
            detail: ticker.detail.clone(),
            bid: Some(quote.bid),
            ask: Some(quote.ask),
            mid: Some(mid),
            spread_bps,
            book_imbalance: imbalance,
            change_24h_pct: ticker.change_24h_pct,
            volume_24h_quote: ticker.volume_24h_quote,
            maker_fee_bps: BITVAVO_MAKER_FEE_BPS,
            taker_fee_bps: BITVAVO_TAKER_FEE_BPS,
            maker_round_trip_bps: Some(2.0 * BITVAVO_MAKER_FEE_BPS + spread),
            taker_round_trip_bps: Some(
                2.0 * BITVAVO_TAKER_FEE_BPS + spread + 2.0 * TAKER_SLIPPAGE_BPS_PER_SIDE,
            ),
        }
    }

    /// Whether a book answered at all, which is the only condition under which its
    /// spread-derived costs may be quoted.
    pub fn live(&self) -> bool {
        self.status.answered()
    }
}

/// The venue's 24 hour tape, read tolerantly: its key names have moved before, and a
/// missing change is not a reason to call the book unavailable.
#[derive(Debug, Clone, Default)]
struct Ticker24h {
    change_24h_pct: Option<f64>,
    volume_24h_quote: Option<f64>,
    detail: Option<String>,
}

/// What the crowd feels, and the contrarian reading of it.
#[derive(Debug, Clone, Serialize)]
pub struct SentimentContext {
    pub status: FeedStatus,
    pub detail: Option<String>,
    /// The latest reading, 0 (extreme fear) to 100 (extreme greed).
    pub value: Option<f64>,
    pub classification: Option<String>,
    /// Today's reading minus the oldest of the seven, in index points.
    pub delta_7d: Option<f64>,
    pub samples: usize,
    /// `(value - 50) / 50`: positive when the crowd is greedy.
    pub sentiment_score: f64,
    /// The opposite of it: extreme fear reads bullish, extreme greed reads bearish.
    pub contrarian_score: f64,
}

impl SentimentContext {
    fn unavailable(detail: String) -> SentimentContext {
        SentimentContext {
            status: FeedStatus::Unavailable,
            detail: Some(detail),
            value: None,
            classification: None,
            delta_7d: None,
            samples: 0,
            sentiment_score: 0.0,
            contrarian_score: 0.0,
        }
    }
}

/// What leverage is paying to be long, and how crowded that makes the book.
#[derive(Debug, Clone, Serialize)]
pub struct FundingContext {
    /// The perp symbol the funding was read for, e.g. `BTCUSDT`.
    pub symbol: String,
    pub status: FeedStatus,
    pub detail: Option<String>,
    pub last_funding_rate: Option<f64>,
    /// `last_funding_rate * 10_000`, per settlement period.
    pub funding_rate_bps: f64,
    pub mark_price: Option<f64>,
    pub index_price: Option<f64>,
    /// `(mark - index) / index * 10_000`: the perp's premium to the spot index.
    pub basis_bps: Option<f64>,
    /// Positive when leveraged longs are paying up, negative when shorts are. Saturated at
    /// [`FULL_FUNDING_BPS`] and [`FULL_BASIS_BPS`], because a print beyond that is an
    /// outlier rather than a bigger number.
    pub positioning_score: f64,
}

impl FundingContext {
    fn unavailable(symbol: String, detail: String) -> FundingContext {
        FundingContext {
            symbol,
            status: FeedStatus::Unavailable,
            detail: Some(detail),
            last_funding_rate: None,
            funding_rate_bps: 0.0,
            mark_price: None,
            index_price: None,
            basis_bps: None,
            positioning_score: 0.0,
        }
    }
}

/// One headline, with the terms that were found in it and what they added up to.
#[derive(Debug, Clone, Serialize)]
pub struct ScoredHeadline {
    pub title: String,
    pub link: String,
    pub source: String,
    pub published_at: Option<DateTime<Utc>>,
    /// Asset words in the title score double a macro word: the wire is about this market.
    pub relevance: f64,
    pub bullish_hits: Vec<String>,
    pub bearish_hits: Vec<String>,
    pub risk_hits: Vec<String>,
    /// `(bullish - bearish) / max(bullish + bearish, 1)`, in `-1.0..=1.0`.
    pub score: f64,
}

/// What the wire is saying about this asset, scored by a lexicon an operator can read.
#[derive(Debug, Clone, Serialize)]
pub struct NewsContext {
    pub status: FeedStatus,
    pub detail: Option<String>,
    /// Relevance-weighted mean of the kept headlines, in `-1.0..=1.0`.
    pub news_score: f64,
    pub event_risk: EventRisk,
    /// How many high-impact terms were found across the kept headlines.
    pub event_risk_hits: usize,
    pub bullish_hits: usize,
    pub bearish_hits: usize,
    /// Headlines seen before filtering, across every feed.
    pub items_seen: usize,
    pub items_kept: usize,
    pub headlines: Vec<ScoredHeadline>,
}

impl NewsContext {
    fn unavailable(detail: String, items_seen: usize) -> NewsContext {
        NewsContext {
            status: FeedStatus::Unavailable,
            detail: Some(detail),
            news_score: 0.0,
            event_risk: EventRisk::Low,
            event_risk_hits: 0,
            bullish_hits: 0,
            bearish_hits: 0,
            items_seen,
            items_kept: 0,
            headlines: Vec::new(),
        }
    }
}

/// The composite: what the outside world says, how much of it answered, and what regime a
/// forward scenario should be drawn in because of it.
#[derive(Debug, Clone, Serialize)]
pub struct ExternalContext {
    pub market: String,
    /// The base asset the perp funding and the news keywords were read for, e.g. `BTC`.
    pub symbol: String,
    pub venue: VenueContext,
    pub sentiment: SentimentContext,
    pub funding: FundingContext,
    pub news: NewsContext,
    /// Directional reading in `-1.0..=1.0`, built only from the feeds that answered and
    /// renormalised over their weights.
    pub external_score: f64,
    /// Share of the four feeds that answered. Nothing is inferred for the rest.
    pub confidence: f64,
    /// The regime a scenario should be drawn in: `news_shock`, `vol_spike` or `neutral`.
    pub recommended_regime: &'static str,
    /// What was read, in the operator's language.
    pub reasons: Vec<String>,
    pub as_of: DateTime<Utc>,
}

/// The four sources, pointed wherever the operator (or a test) needs them.
pub struct SignalsClient {
    http: reqwest::Client,
    bitvavo: BitvavoClient,
    fng_url: String,
    funding_url: String,
    news_urls: Vec<String>,
    news_query_url: Option<String>,
}

impl Default for SignalsClient {
    fn default() -> Self {
        Self::new()
    }
}

impl SignalsClient {
    pub fn new() -> Self {
        let mut client = Self::with_sources(
            DEFAULT_BITVAVO_BASE_URL,
            DEFAULT_FNG_URL,
            DEFAULT_FUNDING_URL,
            DEFAULT_NEWS_URLS.iter().map(|url| url.to_string()).collect(),
        );
        client.news_query_url = Some(DEFAULT_NEWS_QUERY_URL.to_string());
        client
    }

    /// Point every source at a mirror or a mock. A trailing slash is dropped, so a copied
    /// URL cannot produce a doubled path segment.
    pub fn with_sources(
        bitvavo_base_url: impl Into<String>,
        fng_url: impl Into<String>,
        funding_url: impl Into<String>,
        news_urls: Vec<String>,
    ) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(SOURCE_TIMEOUT)
                .redirect(reqwest::redirect::Policy::limited(3))
                .user_agent("LucinaTrading/1.0")
                .build()
                .expect("a default client with a timeout always builds"),
            bitvavo: BitvavoClient::public().with_base_url(bitvavo_base_url),
            fng_url: fng_url.into(),
            funding_url: funding_url.into().trim_end_matches('/').to_string(),
            news_urls,
            news_query_url: None,
        }
    }

    /// Read all four sources in parallel and compose what answered.
    ///
    /// The only way this returns `Err` is a market the venue cannot quote at all; every
    /// feed failure is degraded into its record and carried in `confidence` and `reasons`.
    pub async fn fetch_context(&self, market: &str) -> Result<ExternalContext, String> {
        let market = normalize_market(market).map_err(|error| error.to_string())?;
        let symbol = base_asset(&market);
        let (venue, sentiment, funding, news) = tokio::join!(
            guarded(self.venue(&market)),
            guarded(self.sentiment()),
            guarded(self.funding(&symbol)),
            guarded(self.news(&symbol)),
        );
        Ok(compose(
            market,
            symbol,
            venue,
            sentiment,
            funding,
            news,
        ))
    }

    /// The venue's book and its published fee schedule. The 24 hour tape is read alongside
    /// it; a tape that refuses leaves the book usable and loses only the day's change.
    async fn venue(&self, market: &str) -> Result<VenueContext, String> {
        let quote = self
            .bitvavo
            .ticker_book(market)
            .await
            .map_err(|error| format!("the book for {market} could not be read: {error}"))?;
        let ticker = self.ticker_24h(market).await;
        Ok(VenueContext::from_book(&quote, ticker))
    }

    /// The venue's 24 hour tape. Its base already carries `/v2`, so only the remainder of
    /// the path is appended, and a failure here leaves the book usable.
    async fn ticker_24h(&self, market: &str) -> Ticker24h {
        let url = format!("{}/ticker/24h?market={market}", self.bitvavo.base_url());
        let body = match get_text(&self.http, &url).await {
            Ok(body) => body,
            Err(detail) => return Ticker24h { detail: Some(detail), ..Default::default() },
        };
        match serde_json::from_str::<Value>(&body) {
            Ok(value) => {
                let entry = first_entry(&value);
                Ticker24h {
                    change_24h_pct: entry.and_then(percent_change),
                    volume_24h_quote: entry.and_then(quote_volume),
                    detail: None,
                }
            }
            Err(error) => Ticker24h {
                detail: Some(format!("the 24h ticker is not json: {error}")),
                ..Default::default()
            },
        }
    }

    /// Fear & Greed, seven days of it.
    async fn sentiment(&self) -> Result<SentimentContext, String> {
        let body = get_text(&self.http, &self.fng_url).await?;
        let value: Value =
            serde_json::from_str(&body).map_err(|error| format!("fng is not json: {error}"))?;
        Ok(parse_fear_greed(&value))
    }

    /// The perp premium index for the base asset.
    async fn funding(&self, symbol: &str) -> Result<FundingContext, String> {
        let url = format!("{}?symbol={}USDT", self.funding_url, symbol);
        let body = get_text(&self.http, &url).await?;
        let value: Value = serde_json::from_str(&body)
            .map_err(|error| format!("premiumIndex is not json: {error}"))?;
        Ok(parse_funding(&value, symbol))
    }

    /// Every configured wire, in parallel, aggregated into one scored context.
    async fn news(&self, symbol: &str) -> Result<NewsContext, String> {
        let mut urls = self.news_urls.clone();
        if let Some(query_base) = &self.news_query_url {
            urls.push(format!("{query_base}{symbol}+when:2d&hl=en-US&gl=US&ceid=US:en"));
        }
        if urls.is_empty() {
            return Err("no news feeds configured".to_string());
        }
        let mut set = tokio::task::JoinSet::new();
        for url in urls {
            let http = self.http.clone();
            set.spawn(async move {
                let body = guarded(async { get_text(&http, &url).await }).await;
                (url, body)
            });
        }
        let mut raw = Vec::new();
        let mut failures = Vec::new();
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((_url, Ok(body))) => raw.extend(parse_rss_items(&body)),
                Ok((url, Err(detail))) => failures.push(format!("{}: {detail}", source_label(&url))),
                Err(error) => failures.push(format!("a feed worker stopped: {error}")),
            }
        }
        if raw.is_empty() {
            if !failures.is_empty() {
                return Err(failures.join("; "));
            }
            return Err("the wire returned no parseable RSS items".to_string());
        }
        // Feeds that answered alongside the ones that refused still get their reasons read.
        let detail = (!failures.is_empty()).then(|| failures.join("; "));
        Ok(score_news(symbol, raw, detail))
    }
}

/// Run one source under the shared budget: a source that overruns is a source that did not
/// answer, not a request that failed.
async fn guarded<T, F>(source: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    guarded_with(SOURCE_TIMEOUT, source).await
}

/// The same guard over an explicit budget, so the overrun itself can be tested without
/// making a test wait for the production timeout.
async fn guarded_with<T, F>(budget: Duration, source: F) -> Result<T, String>
where
    F: std::future::Future<Output = Result<T, String>>,
{
    match tokio::time::timeout(budget, source).await {
        Ok(inner) => inner,
        Err(_) => Err(format!("no answer within {budget:?}")),
    }
}

/// Maximum bytes buffered from any single external feed response (2 MiB).
const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

async fn get_text(http: &reqwest::Client, url: &str) -> Result<String, String> {
    let mut response = http
        .get(url)
        .send()
        .await
        .map_err(|error| format!("the request to {url} failed: {error}"))?;
    let status = response.status();
    if let Some(len) = response.content_length() {
        if len > MAX_RESPONSE_BYTES as u64 {
            return Err(format!(
                "{url} response exceeds the {MAX_RESPONSE_BYTES}-byte cap ({len} bytes)"
            ));
        }
    }
    let mut buf = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("the body of {url} could not be read: {error}"))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            return Err(format!(
                "{url} response exceeded the {MAX_RESPONSE_BYTES}-byte cap while reading"
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    let body = String::from_utf8_lossy(&buf).into_owned();
    if !status.is_success() {
        return Err(format!(
            "{url} answered {} with {}",
            status.as_u16(),
            truncate(&body, MAX_BODY_CHARS)
        ));
    }
    Ok(body)
}

/// Error bodies are kept short: an HTML error page must not become a log line.
const MAX_BODY_CHARS: usize = 512;

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let kept: String = text.chars().take(limit).collect();
    format!("{kept}...")
}

/// The base asset of a venue market: `BTC-EUR` is `BTC`.
pub fn base_asset(market: &str) -> String {
    market
        .split('-')
        .next()
        .unwrap_or(market)
        .trim()
        .to_ascii_uppercase()
}

/// The words a headline has to contain to be about this asset.
pub fn asset_keywords(symbol: &str) -> Vec<String> {
    let base = symbol.to_ascii_uppercase();
    let named = match base.as_str() {
        "BTC" => vec!["bitcoin", "btc"],
        "ETH" => vec!["ethereum", "ether", "eth"],
        "SOL" => vec!["solana", "sol"],
        "XRP" => vec!["ripple", "xrp"],
        "ADA" => vec!["cardano", "ada"],
        "DOGE" => vec!["dogecoin", "doge"],
        _ => Vec::new(),
    };
    let mut words: Vec<String> = named.into_iter().map(str::to_string).collect();
    let lower = base.to_ascii_lowercase();
    if !words.contains(&lower) {
        words.push(lower);
    }
    words
}

/// Macro words that move crypto without naming it.
pub const MACRO_KEYWORDS: [&str; 11] = [
    "fed", "fomc", "cpi", "ecb", "etf", "sec", "crypto", "rate", "rates", "inflation", "bank",
];

/// Terms that say the wire is carrying an event, whatever its direction. Inflections are
/// listed rather than stemmed: a lexicon an operator can read is worth more than a clever
/// matcher that silently widens what it counts.
pub const RISK_TERMS: [&str; 18] = [
    "hack",
    "hacked",
    "exploit",
    "exploited",
    "insolvency",
    "bankruptcy",
    "depeg",
    "depegs",
    "arrest",
    "arrested",
    "fomc",
    "cpi",
    "emergency",
    "war",
    "sanction",
    "sanctions",
    "freeze",
    "frozen",
];

/// What the wire says is good for a price.
pub const BULLISH_TERMS: [&str; 26] = [
    "etf inflow",
    "inflow",
    "inflows",
    "approval",
    "approved",
    "adoption",
    "adopt",
    "rally",
    "rallies",
    "rallying",
    "surge",
    "surges",
    "soar",
    "soars",
    "cut rates",
    "rate cut",
    "institutional",
    "accumulate",
    "breakout",
    "bullish",
    "upgrade",
    "upgraded",
    "rebound",
    "all-time high",
    "halving",
    "partnership",
];

/// What the wire says is bad for a price.
pub const BEARISH_TERMS: [&str; 24] = [
    "crash",
    "crashes",
    "plunge",
    "plunges",
    "selloff",
    "sell-off",
    "liquidation",
    "outflow",
    "outflows",
    "lawsuit",
    "sec sues",
    "sues",
    "ban",
    "banned",
    "tariff",
    "tariffs",
    "recession",
    "hawkish",
    "downgrade",
    "downgraded",
    "tumble",
    "fraud",
    "investigation",
    "delist",
];

/// One `<item>` of a feed, before anything is read into it.
#[derive(Debug, Clone, PartialEq)]
pub struct RawItem {
    pub title: String,
    pub link: String,
    pub published: Option<DateTime<Utc>>,
}

/// Pull every `<item>` body out of an RSS or Atom document.
///
/// No XML crate is used and none is needed: a feed's items are a flat list of known tags,
/// so the extractor scans for `<item` ... `</item>`, reads `title`, `link` and `pubDate`
/// out of each body, and returns nothing at all for a document that is not a feed. A
/// malformed or truncated document is a feed that did not answer, never a panic.
pub fn parse_rss_items(xml: &str) -> Vec<RawItem> {
    let mut items = Vec::new();
    let mut cursor = 0usize;
    while let Some(found) = xml[cursor..].find("<item") {
        let start = cursor + found;
        let after_name = start + "<item".len();
        // `<item>` or `<item attr=...>`, but not `<itemfoo>`.
        let boundary = xml[after_name..].chars().next();
        if !matches!(boundary, Some('>') | Some('/') | Some(' ') | Some('\t') | Some('\n')) {
            cursor = after_name;
            continue;
        }
        let Some(gap) = xml[after_name..].find('>') else {
            break;
        };
        let body_start = after_name + gap + 1;
        if xml[after_name..after_name + gap].trim_end().ends_with('/') {
            cursor = body_start;
            continue;
        }
        let Some(close) = xml[body_start..].find("</item>") else {
            break;
        };
        let body = &xml[body_start..body_start + close];
        cursor = body_start + close + "</item>".len();
        items.push(RawItem {
            title: tagged(body, "title").map(|raw| clean_text(&raw)).unwrap_or_default(),
            link: tagged(body, "link")
                .map(|raw| clean_text(&raw))
                .unwrap_or_default(),
            published: tagged(body, "pubDate")
                .and_then(|raw| parse_pub_date(&raw))
                .or_else(|| tagged(body, "updated").and_then(|raw| parse_pub_date(&raw))),
        });
    }
    items.retain(|item| !item.title.is_empty());
    items
}

/// The slice between `<name>` and `</name>`, tolerating attributes on the opening tag.
fn tagged<'a>(xml: &'a str, name: &str) -> Option<&'a str> {
    let open = format!("<{name}");
    let start = xml.find(&open)? + open.len();
    let gap = xml[start..].find('>')?;
    let from = start + gap + 1;
    let close = format!("</{name}>");
    let end = xml[from..].find(&close)?;
    Some(&xml[from..from + end])
}

/// Strip CDATA wrappers and XML entities, then collapse the whitespace a feed's pretty
/// printing leaves behind.
pub fn clean_text(raw: &str) -> String {
    let mut text = strip_cdata(raw);
    text = unescape_entities(&text);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_cdata(raw: &str) -> String {
    if !raw.contains("<![CDATA[") {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<![CDATA[") {
        out.push_str(&rest[..start]);
        let after = start + "<![CDATA[".len();
        match rest[after..].find("]]>") {
            Some(end) => {
                out.push_str(&rest[after..after + end]);
                rest = &rest[after + end + 3..];
            }
            // An unclosed wrapper is read as its own text rather than dropped.
            None => {
                out.push_str(&rest[after..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// The five entities a feed really uses, plus numeric references. `&amp;` is decoded in a
/// single pass, so `&amp;lt;` comes out as `&lt;` and never as markup.
pub fn unescape_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(position) = rest.find('&') {
        out.push_str(&rest[..position]);
        let tail = &rest[position..];
        // A `;` only terminates an entity when nothing else intervenes: `Tom & Jerry and
        // &amp; more` must still decode the second one.
        let Some(end) = tail.find(';').filter(|end| *end <= 10 && !tail[1..*end].contains('&'))
        else {
            out.push('&');
            rest = &tail[1..];
            continue;
        };
        match decode_entity(&tail[1..end]) {
            Some(decoded) => {
                out.push_str(&decoded);
                rest = &tail[end + 1..];
            }
            None => {
                out.push_str(&tail[..end + 1]);
                rest = &tail[end + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn decode_entity(name: &str) -> Option<String> {
    match name {
        "amp" => Some("&".to_string()),
        "quot" => Some("\"".to_string()),
        "apos" => Some("'".to_string()),
        "lt" => Some("<".to_string()),
        "gt" => Some(">".to_string()),
        "nbsp" => Some(" ".to_string()),
        other => {
            let digits = other.strip_prefix('#')?;
            let code = match digits.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => digits.parse::<u32>().ok()?,
            };
            char::from_u32(code).map(String::from)
        }
    }
}

/// RFC 2822, which is what every feed's `pubDate` is. An unparseable stamp is `None` and
/// ranks as the least recent, because a date that cannot be read cannot be trusted.
pub fn parse_pub_date(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    DateTime::parse_from_rfc2822(trimmed)
        .map(|stamp| stamp.with_timezone(&Utc))
        .ok()
}

/// Whether `term` appears in `text` as whole words. Without this, `ban` matches `bank` and
/// `war` matches `warm`, and a lexicon that fires on the wrong words is worse than none.
pub fn contains_term(text: &str, term: &str) -> bool {
    if term.is_empty() || text.len() < term.len() {
        return false;
    }
    let bytes = text.as_bytes();
    let mut start = 0usize;
    while let Some(found) = text[start..].find(term) {
        let from = start + found;
        let to = from + term.len();
        let before_ok = from == 0 || !bytes[from - 1].is_ascii_alphanumeric();
        let after_ok = to == text.len() || !bytes[to].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = to;
    }
    false
}

fn terms_found(text: &str, terms: &[&str]) -> Vec<String> {
    terms
        .iter()
        .filter(|term| contains_term(text, term))
        .map(|term| (*term).to_string())
        .collect()
}

/// The host a feed lives on, for a reason line an operator can read.
pub fn source_label(url: &str) -> String {
    let after_scheme = match url.split_once("://") {
        Some((_, rest)) => rest,
        None => url,
    };
    after_scheme
        .split(['/', '?'])
        .next()
        .unwrap_or(after_scheme)
        .to_string()
}

/// Filter, dedupe, rank and score a batch of feed items about one asset.
///
/// A headline is kept when it names the asset, names a macro word, or carries event risk —
/// a hack at an exchange is about this market even when no coin is named. Duplicates are
/// dropped by normalised title, the most relevant and most recent ten are kept, and each
/// is scored by the lexicon above. The score is a weighted mean over the kept headlines, so
/// a quiet wire reads near zero rather than as a coin flip.
pub fn score_news(symbol: &str, items: Vec<RawItem>, detail: Option<String>) -> NewsContext {
    let asset = asset_keywords(symbol);
    let mut seen = std::collections::HashSet::new();
    let mut scored = Vec::new();
    let mut items_seen = 0usize;
    for item in items {
        items_seen += 1;
        let key = item
            .title
            .to_ascii_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !seen.insert(key) {
            continue;
        }
        let title = item.title.to_ascii_lowercase();
        let relevance = if asset.iter().any(|word| contains_term(&title, word)) {
            2.0
        } else if MACRO_KEYWORDS.iter().any(|word| contains_term(&title, word))
            || RISK_TERMS.iter().any(|word| contains_term(&title, word))
        {
            1.0
        } else {
            0.0
        };
        // A story about neither this market nor the macro around it is dropped rather than
        // allowed to dilute the reading.
        if relevance < 1.0 {
            continue;
        }
        let bullish = terms_found(&title, &BULLISH_TERMS);
        let bearish = terms_found(&title, &BEARISH_TERMS);
        let risk = terms_found(&title, &RISK_TERMS);
        let directional = bullish.len() + bearish.len();
        scored.push(ScoredHeadline {
            title: item.title.clone(),
            link: item.link.clone(),
            source: source_label(&item.link),
            published_at: item.published,
            relevance,
            score: if directional == 0 {
                0.0
            } else {
                (bullish.len() as f64 - bearish.len() as f64) / directional as f64
            },
            bullish_hits: bullish,
            bearish_hits: bearish,
            risk_hits: risk,
        });
    }

    scored.sort_by(|left, right| {
        right
            .relevance
            .total_cmp(&left.relevance)
            // An unreadable date ranks last: `None` sorts below every instant, so a
            // headline with no stamp is never placed above one that has a date.
            .then(right.published_at.cmp(&left.published_at))
    });
    scored.truncate(MAX_KEPT_HEADLINES);

    let total_relevance: f64 = scored.iter().map(|headline| headline.relevance).sum();
    let news_score = if total_relevance > 0.0 {
        scored
            .iter()
            .map(|headline| headline.relevance * headline.score)
            .sum::<f64>()
            / total_relevance
    } else {
        0.0
    };
    let risk_hits = scored.iter().map(|headline| headline.risk_hits.len()).sum();
    NewsContext {
        status: FeedStatus::Ok,
        detail,
        news_score: news_score.clamp(-1.0, 1.0),
        event_risk: EventRisk::from_hits(risk_hits),
        event_risk_hits: risk_hits,
        bullish_hits: scored.iter().map(|headline| headline.bullish_hits.len()).sum(),
        bearish_hits: scored.iter().map(|headline| headline.bearish_hits.len()).sum(),
        items_seen,
        items_kept: scored.len(),
        headlines: scored,
    }
}

/// Fear & Greed's `data` array, newest first.
pub fn parse_fear_greed(value: &Value) -> SentimentContext {
    let rows: &[Value] = match value.get("data") {
        Some(Value::Array(rows)) if !rows.is_empty() => rows.as_slice(),
        Some(row @ Value::Object(_)) => std::slice::from_ref(row),
        _ => return SentimentContext::unavailable("fng answered no readings".to_string()),
    };
    let latest = rows.first().expect("checked above");
    let Some(current) = decimal_of(latest, &["value"]) else {
        return SentimentContext::unavailable("fng carried no numeric value".to_string());
    };
    let oldest = rows.last().and_then(|row| decimal_of(row, &["value"]));
    SentimentContext {
        status: FeedStatus::Ok,
        detail: None,
        value: Some(current),
        classification: string_of(latest, &["value_classification", "classification"]),
        delta_7d: oldest.map(|then| current - then),
        samples: rows.len(),
        sentiment_score: ((current - 50.0) / 50.0).clamp(-1.0, 1.0),
        contrarian_score: -((current - 50.0) / 50.0).clamp(-1.0, 1.0),
    }
}

/// Binance's premium index: one object, or a one-element array of them.
pub fn parse_funding(value: &Value, symbol: &str) -> FundingContext {
    let Some(entry) = first_entry(value) else {
        return FundingContext::unavailable(
            symbol.to_string(),
            "premiumIndex carried no entry".to_string(),
        );
    };
    let rate = decimal_of(entry, &["lastFundingRate", "fundingRate", "last_funding_rate"]);
    let mark = decimal_of(entry, &["markPrice", "mark_price"]);
    let index = decimal_of(entry, &["indexPrice", "index_price"]);
    let Some(rate) = rate else {
        return FundingContext::unavailable(
            symbol.to_string(),
            "premiumIndex carried no funding rate".to_string(),
        );
    };
    let funding_bps = rate * 10_000.0;
    let basis_bps = match (mark, index) {
        (Some(mark), Some(index)) if index > 0.0 => Some((mark - index) / index * 10_000.0),
        _ => None,
    };
    let crowding = (funding_bps / FULL_FUNDING_BPS).clamp(-1.0, 1.0);
    let premium = basis_bps.map(|bps| (bps / FULL_BASIS_BPS).clamp(-1.0, 1.0));
    let positioning_score = match premium {
        Some(premium) => ((crowding + premium) / 2.0).clamp(-1.0, 1.0),
        None => crowding,
    };
    FundingContext {
        symbol: symbol.to_string(),
        status: FeedStatus::Ok,
        detail: None,
        last_funding_rate: Some(rate),
        funding_rate_bps: funding_bps,
        mark_price: mark,
        index_price: index,
        basis_bps,
        positioning_score,
    }
}

/// `change` in whatever name the venue used, as a percentage. Bitvavo's own `change` is a
/// fraction of the last price, so it is scaled; a name that already says percent is not.
fn percent_change(entry: &Value) -> Option<f64> {
    for key in ["change24h", "change_24h_pct", "priceChangePercent", "change24Hour"] {
        if let Some(value) = decimal_of(entry, &[key]) {
            return Some(value);
        }
    }
    if let Some(fraction) = decimal_of(entry, &["change"]) {
        return Some(fraction * 100.0);
    }
    let last = decimal_of(entry, &["last", "close"])?;
    let open = decimal_of(entry, &["open24h", "dayOpen"])?;
    (open > 0.0).then(|| (last / open - 1.0) * 100.0)
}

/// The quote-currency volume of the day, under whichever name the venue used.
fn quote_volume(entry: &Value) -> Option<f64> {
    decimal_of(
        entry,
        &[
            "volumeQuote",
            "volume24hQuote",
            "quoteVolume",
            "volume_24h_quote",
            "volumeUsd",
        ],
    )
}

/// The payload's first entry: an object is itself, an array is its first object.
fn first_entry(value: &Value) -> Option<&Value> {
    match value {
        Value::Object(_) => Some(value),
        Value::Array(rows) => rows.first(),
        _ => None,
    }
}

/// A number under any of `keys`, whether the venue sent it as a number or as a string.
fn decimal_of(entry: &Value, keys: &[&str]) -> Option<f64> {
    for key in keys {
        if let Some(value) = entry.get(*key) {
            if let Some(number) = value.as_f64() {
                if number.is_finite() {
                    return Some(number);
                }
                continue;
            }
            if let Some(text) = value.as_str() {
                if let Ok(parsed) = text.trim().parse::<f64>() {
                    if parsed.is_finite() {
                        return Some(parsed);
                    }
                }
            }
        }
    }
    None
}

fn string_of(entry: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(text) = entry.get(*key).and_then(Value::as_str) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// The line a feed that did not answer contributes: the reason it gave, or the fact that
/// it gave none.
fn unavailable_line(feed: &str, detail: Option<String>) -> String {
    match detail {
        Some(detail) => format!("{feed} did not answer: {detail}"),
        None => format!("{feed} did not answer: no reason given"),
    }
}

/// Compose the four records into one reading.
fn compose(
    market: String,
    symbol: String,
    venue: Result<VenueContext, String>,
    sentiment: Result<SentimentContext, String>,
    funding: Result<FundingContext, String>,
    news: Result<NewsContext, String>,
) -> ExternalContext {
    let venue = venue.unwrap_or_else(|detail| VenueContext::unavailable(&market, detail));
    let sentiment = sentiment.unwrap_or_else(SentimentContext::unavailable);
    let funding = funding.unwrap_or_else(|detail| {
        FundingContext::unavailable(symbol.clone(), detail)
    });
    let news = news.unwrap_or_else(|detail| NewsContext::unavailable(detail, 0));

    let mut reasons = Vec::new();
    let mut weighted = 0.0f64;
    let mut weight_total = 0.0f64;
    let mut answered = 0usize;

    if venue.live() {
        answered += 1;
        reasons.push(format!(
            "venue answered: {} mid {:.2}, spread {:.1} bps, maker round trip {:.1} bps, \
             taker {:.1} bps",
            venue.market,
            venue.mid.unwrap_or(0.0),
            venue.spread_bps.unwrap_or(0.0),
            venue.maker_round_trip_bps.unwrap_or(0.0),
            venue.taker_round_trip_bps.unwrap_or(0.0),
        ));
        if let Some(change) = venue.change_24h_pct {
            reasons.push(format!("the day moved {change:+.2}%"));
        }
        if let Some(detail) = venue.detail.as_deref() {
            reasons.push(format!("venue warning: {detail}"));
        }
    } else {
        reasons.push(unavailable_line("venue", venue.detail.clone()));
    }

    if sentiment.status.answered() && sentiment.value.is_some() {
        answered += 1;
        weighted += SENTIMENT_WEIGHT * sentiment.contrarian_score;
        weight_total += SENTIMENT_WEIGHT;
        let label = sentiment
            .classification
            .as_deref()
            .map(|label| format!(" ({label})"))
            .unwrap_or_default();
        reasons.push(format!(
            "fear & greed {}{label} → contrarian {:+.2}",
            sentiment.value.map(|value| format!("{value:.0}")).unwrap_or_default(),
            sentiment.contrarian_score
        ));
    } else {
        reasons.push(unavailable_line("sentiment", sentiment.detail.clone()));
    }

    if funding.status.answered() {
        answered += 1;
        weighted += POSITIONING_WEIGHT * -funding.positioning_score;
        weight_total += POSITIONING_WEIGHT;
        let basis = funding
            .basis_bps
            .map(|bps| format!("{bps:+.1}"))
            .unwrap_or_else(|| "unknown".to_string());
        let crowd = if funding.positioning_score > 0.25 {
            "leveraged longs are paying up"
        } else if funding.positioning_score < -0.25 {
            "shorts are paying, the crowd is washed out"
        } else {
            "positioning is balanced"
        };
        reasons.push(format!(
            "funding {:.1} bps, basis {basis} bps → positioning {:+.2} ({crowd})",
            funding.funding_rate_bps, funding.positioning_score
        ));
    } else {
        reasons.push(unavailable_line("funding", funding.detail.clone()));
    }

    if news.status.answered() {
        answered += 1;
        weighted += NEWS_WEIGHT * news.news_score;
        weight_total += NEWS_WEIGHT;
        reasons.push(format!(
            "news: {} of {} headlines scored {:+.2} ({} bullish, {} bearish terms)",
            news.items_kept, news.items_seen, news.news_score, news.bullish_hits, news.bearish_hits
        ));
        if news.event_risk != EventRisk::Low {
            reasons.push(format!(
                "event risk {} on {} high-impact terms",
                news.event_risk, news.event_risk_hits
            ));
        }
        if let Some(detail) = news.detail.as_deref() {
            reasons.push(format!("news warning: {detail}"));
        }
    } else {
        reasons.push(unavailable_line("news", news.detail.clone()));
    }

    let external_score = if weight_total > 0.0 {
        (weighted / weight_total).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let moved = venue.change_24h_pct.unwrap_or(0.0).abs();
    let volatile = moved > VOLATILE_CHANGE_24H_PCT;
    let recommended_regime = if news.event_risk == EventRisk::High {
        "news_shock"
    } else if news.event_risk == EventRisk::Elevated || volatile {
        "vol_spike"
    } else {
        "neutral"
    };
    let spike_note = if volatile && news.event_risk != EventRisk::High {
        " (the day already moved more than the spike threshold)"
    } else {
        ""
    };
    reasons.push(format!("recommended regime: {recommended_regime}{spike_note}"));
    reasons.push(format!(
        "{answered} of {} feeds answered; confidence {:.2}",
        FEED_COUNT as usize,
        answered as f64 / FEED_COUNT
    ));

    ExternalContext {
        market,
        symbol,
        venue,
        sentiment,
        funding,
        news,
        external_score,
        confidence: answered as f64 / FEED_COUNT,
        recommended_regime,
        reasons,
        as_of: Utc::now(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn item(title: &str, link: &str, published: Option<&str>) -> RawItem {
        RawItem {
            title: title.to_string(),
            link: link.to_string(),
            published: published.and_then(parse_pub_date),
        }
    }

    // -- the rss extractor ---------------------------------------------------

    #[test]
    fn a_feed_is_read_without_an_xml_crate() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
            <rss version="2.0"><channel>
              <title>Coindesk</title>
              <link>https://www.coindesk.com</link>
              <item><title>Bitcoin rallies past $100,000 on ETF inflow</title>
                <link>https://www.coindesk.com/one</link>
                <pubDate>Mon, 06 Oct 2025 12:34:56 +0000</pubDate></item>
              <item><title><![CDATA[SEC sues a second exchange &amp; freezes assets]]></title>
                <link>https://www.coindesk.com/two</link>
                <pubDate>Tue, 07 Oct 2025 08:00:00 GMT</pubDate></item>
              <item><title>Unrelated golf story</title><link>https://x/3</link></item>
            </channel></rss>"#;
        let items = parse_rss_items(xml);
        assert_eq!(items.len(), 3, "{items:?}");
        assert_eq!(items[0].title, "Bitcoin rallies past $100,000 on ETF inflow");
        assert_eq!(items[0].link, "https://www.coindesk.com/one");
        assert_eq!(
            items[0].published,
            parse_pub_date("Mon, 06 Oct 2025 12:34:56 +0000")
        );
        // CDATA and entities are unwrapped before anything is read.
        assert_eq!(items[1].title, "SEC sues a second exchange & freezes assets");
        // A missing pubDate is absent rather than invented.
        assert_eq!(items[2].published, None);
    }

    #[test]
    fn a_broken_document_is_an_empty_feed_not_a_panic() {
        for xml in [
            "",
            "not xml at all",
            "<rss><channel>",
            "<item><title>unclosed",
            "<item/>",
            "<itemfoo><title>no</title></itemfoo>",
            "<rss><item><title>a & broken</title></item></rss>",
        ] {
            let items = parse_rss_items(xml);
            for item in &items {
                assert!(!item.title.is_empty());
            }
        }
        // A well formed item survives the broken-entity case.
        let items = parse_rss_items("<rss><item><title>a &amp; b</title></item></rss>");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "a & b");
    }

    #[test]
    fn entities_and_cdata_come_out_as_words() {
        assert_eq!(unescape_entities("a &amp; b"), "a & b");
        assert_eq!(unescape_entities("&quot;quoted&quot;"), "\"quoted\"");
        assert_eq!(unescape_entities("it&#39;s"), "it's");
        assert_eq!(unescape_entities("&lt;tag&gt;"), "<tag>");
        assert_eq!(unescape_entities("caf\u{e9} & coffee"), "caf\u{e9} & coffee");
        // A double escape cannot become markup, because entities are decoded in one pass.
        assert_eq!(unescape_entities("&amp;lt;"), "&lt;");
        // A stray ampersand with no entity stays as it is, and does not swallow the rest.
        assert_eq!(unescape_entities("Tom & Jerry"), "Tom & Jerry");
        assert_eq!(
            unescape_entities("Tom & Jerry and &amp; more"),
            "Tom & Jerry and & more"
        );
        assert_eq!(unescape_entities("&#65;&#x42;"), "AB");
        assert_eq!(clean_text("  <![CDATA[  spaced   title  ]]>  "), "spaced title");
    }

    #[test]
    fn terms_match_whole_words_only() {
        // A lexicon that fires on the wrong words is worse than none.
        assert!(!contains_term("a bank runs", "ban"));
        assert!(!contains_term("a banker is banned", "ban"));
        assert!(contains_term("a ban is coming", "ban"));
        assert!(!contains_term("warm weather", "war"));
        assert!(contains_term("war in the east", "war"));
        assert!(!contains_term("ethics committee", "eth"));
        assert!(contains_term("ethereum holders", "ethereum"));
        assert!(!contains_term("", "ban"));
        assert!(!contains_term("ban", ""));
        // A multi-word term keeps its own boundaries.
        assert!(contains_term("a rate cut is coming", "rate cut"));
        assert!(!contains_term("a rates cut is coming", "rate cut"));
        assert!(contains_term("ban ban ban", "ban"));
    }

    // -- the lexicon ---------------------------------------------------------

    #[test]
    fn a_bullish_wire_scores_positive_and_a_bearish_one_negative() {
        let items = vec![
            item(
                "Bitcoin ETF inflow approval sends BTC rallying",
                "https://coindesk.com/a",
                Some("Mon, 06 Oct 2025 12:00:00 +0000"),
            ),
            item(
                "Crypto selloff after a liquidation cascade and an SEC lawsuit",
                "https://coindesk.com/b",
                Some("Tue, 07 Oct 2025 12:00:00 +0000"),
            ),
            item(
                "A quiet Tuesday for the market",
                "https://coindesk.com/c",
                Some("Wed, 08 Oct 2025 12:00:00 +0000"),
            ),
        ];
        let news = score_news("BTC", items, None);
        assert_eq!(news.status, FeedStatus::Ok);
        assert_eq!(news.items_seen, 3);
        // The third headline names neither the asset nor a macro word, so it is dropped.
        assert_eq!(news.items_kept, 2);
        assert!(news.bullish_hits > 0);
        assert!(news.bearish_hits > 0);
        assert!(news.news_score.abs() < 1.0);
        assert_eq!(news.event_risk, EventRisk::Low);
        assert_eq!(news.event_risk_hits, 0);
        let headlines = &news.headlines;
        assert!(headlines[0].score > 0.0 || headlines[1].score > 0.0);
        assert!(headlines.iter().any(|headline| headline.score < 0.0));
    }

    #[test]
    fn high_impact_terms_raise_the_event_risk() {
        let two = vec![
            item("Exchange hack drains reserves", "https://coindesk.com/a", None),
            item("Depositors flee a depeg", "https://cointelegraph.com/b", None),
        ];
        let news = score_news("BTC", two, None);
        // One term a headline, two across the wire: a room full of people saying the same
        // thing, which is elevated rather than high.
        assert_eq!(news.items_kept, 2);
        assert_eq!(news.event_risk_hits, 2);
        assert_eq!(news.event_risk, EventRisk::Elevated);

        let many = vec![
            item("Hack and exploit at a second venue", "https://x/1", None),
            item("Bankruptcy filed, assets frozen", "https://x/2", None),
            item("Emergency sanction imposed", "https://x/3", None),
        ];
        let worse = score_news("BTC", many, None);
        assert!(worse.event_risk_hits > news.event_risk_hits);
        assert_eq!(worse.event_risk, EventRisk::High);

        assert_eq!(EventRisk::from_hits(0), EventRisk::Low);
        assert_eq!(EventRisk::from_hits(1), EventRisk::Elevated);
        assert_eq!(EventRisk::from_hits(3), EventRisk::High);
        // The wire says the word, not a code.
        assert_eq!(EventRisk::High.to_string(), "high");
    }

    #[test]
    fn duplicates_are_dropped_and_the_top_ten_survive() {
        let mut items = Vec::new();
        for index in 0..14 {
            let title = format!("Bitcoin rally number {index} on an ETF inflow");
            items.push(item(
                &title,
                &format!("https://coindesk.com/{index}"),
                Some("Mon, 06 Oct 2025 12:00:00 +0000"),
            ));
        }
        // The same story twice under two wires, differing only in case and spacing.
        items.push(item(
            "  bitcoin   RALLY number 0 on an etf inflow ",
            "https://cointelegraph.com/dup",
            None,
        ));
        let news = score_news("BTC", items, None);
        assert_eq!(news.items_seen, 15);
        assert_eq!(news.items_kept, MAX_KEPT_HEADLINES);
        assert_eq!(news.headlines.len(), MAX_KEPT_HEADLINES);
        let titles = news
            .headlines
            .iter()
            .map(|headline| headline.title.to_ascii_lowercase())
            .collect::<Vec<_>>();
        let unique = titles.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(titles.len(), unique.len(), "{titles:?}");
    }

    #[test]
    fn recency_breaks_a_tie_in_relevance() {
        let older = item(
            "Bitcoin adoption by a pension fund",
            "https://coindesk.com/old",
            Some("Mon, 06 Oct 2025 12:00:00 +0000"),
        );
        let newer = item(
            "Bitcoin adoption by a second pension fund",
            "https://coindesk.com/new",
            Some("Fri, 10 Oct 2025 12:00:00 +0000"),
        );
        let news = score_news("BTC", vec![older.clone(), newer], None);
        assert_eq!(news.headlines[0].link, "https://coindesk.com/new");
        // An unreadable date ranks last rather than being dropped.
        let undated = item("Bitcoin surge continues", "https://coindesk.com/none", None);
        let mixed = score_news("BTC", vec![undated.clone(), older], None);
        assert_eq!(mixed.headlines.len(), 2);
        assert_eq!(mixed.headlines[1].link, "https://coindesk.com/none");
    }

    #[test]
    fn the_asset_words_are_the_ones_that_market_trades_on() {
        assert_eq!(asset_keywords("BTC"), vec!["bitcoin", "btc"]);
        assert_eq!(asset_keywords("btc"), vec!["bitcoin", "btc"]);
        assert_eq!(asset_keywords("ETH"), vec!["ethereum", "ether", "eth"]);
        assert_eq!(asset_keywords("DOGE"), vec!["dogecoin", "doge"]);
        assert_eq!(asset_keywords("LINK"), vec!["link"]);
        assert_eq!(base_asset("BTC-EUR"), "BTC");
        assert_eq!(base_asset("eth-eur"), "ETH");
        assert_eq!(source_label("https://www.coindesk.com/arc/rss/"), "www.coindesk.com");
        assert_eq!(source_label("http://127.0.0.1:8080/fng/"), "127.0.0.1:8080");
    }

    // -- the json feeds ------------------------------------------------------

    #[test]
    fn fear_and_greed_reads_its_strings_as_numbers() {
        let value = json!({
            "data": [
                {"value": "8", "value_classification": "Extreme Fear"},
                {"value": "20", "value_classification": "Fear"},
                {"value": "44", "value_classification": "Neutral"}
            ],
            "metadata": {}
        });
        let sentiment = parse_fear_greed(&value);
        assert_eq!(sentiment.status, FeedStatus::Ok);
        assert_eq!(sentiment.value, Some(8.0));
        assert_eq!(sentiment.classification.as_deref(), Some("Extreme Fear"));
        assert_eq!(sentiment.samples, 3);
        // The oldest of the seven is the delta's other end.
        assert_eq!(sentiment.delta_7d, Some(-36.0));
        assert!((sentiment.sentiment_score - -0.84).abs() < 1e-12);
        assert!((sentiment.contrarian_score - 0.84).abs() < 1e-12);

        let empty = parse_fear_greed(&json!({"data": []}));
        assert_eq!(empty.status, FeedStatus::Unavailable);
        assert_eq!(empty.sentiment_score, 0.0);
        let junk = parse_fear_greed(&json!({"data": [{"value": "n/a"}]}));
        assert_eq!(junk.status, FeedStatus::Unavailable);
        assert!(junk.detail.is_some());
        // An object instead of an array is still one reading.
        let single = parse_fear_greed(&json!({
            "data": {"value": 71, "value_classification": "Greed"}
        }));
        assert_eq!(single.value, Some(71.0));
        assert!(single.contrarian_score < 0.0);
    }

    #[test]
    fn funding_reads_a_premium_index_and_calls_crowding() {
        let value = json!({
            "markPrice": "101000.0",
            "indexPrice": "100000.0",
            "lastFundingRate": "0.0012",
            "nextFundingTime": 1
        });
        let funding = parse_funding(&value, "BTC");
        assert_eq!(funding.status, FeedStatus::Ok);
        assert_eq!(funding.symbol, "BTC");
        assert_eq!(funding.last_funding_rate, Some(0.0012));
        assert!((funding.funding_rate_bps - 12.0).abs() < 1e-9);
        assert!((funding.basis_bps.expect("a basis") - 100.0).abs() < 1e-9);
        // Twelve basis points of funding is a quarter of the saturation, and the basis is
        // at it, so the two average to 0.62 rather than to either extreme.
        assert!((funding.positioning_score - 0.62).abs() < 1e-12, "{funding:?}");

        let negative = parse_funding(
            &json!({"markPrice": "99000", "indexPrice": "100000", "lastFundingRate": -0.0005}),
            "ETH",
        );
        assert!((negative.positioning_score + 0.55).abs() < 1e-12);
        assert!((negative.basis_bps.expect("a basis") + 100.0).abs() < 1e-9);

        // A payload with no rate is unavailable, not a zero funding rate.
        let none = parse_funding(&json!({"markPrice": "1"}), "BTC");
        assert_eq!(none.status, FeedStatus::Unavailable);
        assert_eq!(none.funding_rate_bps, 0.0);
        assert_eq!(none.positioning_score, 0.0);
        // An array is its first entry, and a missing basis leaves the funding alone.
        let array = parse_funding(&json!([{"lastFundingRate": "0.0001"}]), "BTC");
        assert_eq!(array.status, FeedStatus::Ok);
        assert_eq!(array.basis_bps, None);
        assert!((array.positioning_score - 0.02).abs() < 1e-12);
    }

    #[test]
    fn the_24h_tape_is_read_under_whichever_name_it_arrives_under() {
        let value = json!([{
            "market": "BTC-EUR",
            "change": -0.0234,
            "volumeQuote": "1234567.5"
        }]);
        let entry = first_entry(&value).expect("an entry");
        assert!((percent_change(entry).expect("a change") + 2.34).abs() < 1e-9);
        assert_eq!(quote_volume(entry), Some(1_234_567.5));

        let named = json!({"change24h": 5.5, "quoteVolume": 10.0});
        let entry = first_entry(&named).expect("an entry");
        assert_eq!(percent_change(entry), Some(5.5));
        assert_eq!(quote_volume(entry), Some(10.0));

        let derived = json!({"last": 110.0, "open24h": 100.0});
        let entry = first_entry(&derived).expect("an entry");
        assert!((percent_change(entry).expect("a change") - 10.0).abs() < 1e-9);
        assert_eq!(quote_volume(entry), None);

        let empty = json!({"market": "BTC-EUR"});
        let entry = first_entry(&empty).expect("an entry");
        assert_eq!(percent_change(entry), None);
        assert_eq!(first_entry(&json!("a string")), None);
    }

    // -- the composite -------------------------------------------------------

    fn venue_ok() -> VenueContext {
        VenueContext {
            market: "BTC-EUR".to_string(),
            status: FeedStatus::Ok,
            detail: None,
            bid: Some(99.0),
            ask: Some(101.0),
            mid: Some(100.0),
            spread_bps: Some(200.0),
            book_imbalance: Some(0.25),
            change_24h_pct: Some(1.5),
            volume_24h_quote: Some(1_000_000.0),
            maker_fee_bps: BITVAVO_MAKER_FEE_BPS,
            taker_fee_bps: BITVAVO_TAKER_FEE_BPS,
            maker_round_trip_bps: Some(30.0 + 200.0),
            taker_round_trip_bps: Some(50.0 + 200.0 + 10.0),
        }
    }

    fn sentiment_ok(value: f64) -> SentimentContext {
        let score = ((value - 50.0) / 50.0).clamp(-1.0, 1.0);
        SentimentContext {
            status: FeedStatus::Ok,
            detail: None,
            value: Some(value),
            classification: None,
            delta_7d: None,
            samples: 7,
            sentiment_score: score,
            contrarian_score: -score,
        }
    }

    fn funding_ok(positioning: f64) -> FundingContext {
        FundingContext {
            symbol: "BTC".to_string(),
            status: FeedStatus::Ok,
            detail: None,
            last_funding_rate: Some(positioning / 10_000.0),
            funding_rate_bps: positioning,
            mark_price: Some(100.0),
            index_price: Some(100.0),
            basis_bps: Some(0.0),
            positioning_score: positioning,
        }
    }

    fn news_ok(score: f64, risk: EventRisk) -> NewsContext {
        NewsContext {
            status: FeedStatus::Ok,
            detail: None,
            news_score: score,
            event_risk: risk,
            event_risk_hits: usize::from(risk != EventRisk::Low),
            bullish_hits: 0,
            bearish_hits: 0,
            items_seen: 10,
            items_kept: 10,
            headlines: Vec::new(),
        }
    }

    #[test]
    fn the_composite_only_counts_what_answered() {
        let all = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(venue_ok()),
            Ok(sentiment_ok(8.0)),
            Ok(funding_ok(0.5)),
            Ok(news_ok(0.6, EventRisk::Low)),
        );
        assert_eq!(all.confidence, 1.0);
        assert_eq!(all.market, "BTC-EUR");
        assert_eq!(all.symbol, "BTC");
        assert_eq!(all.recommended_regime, "neutral");
        // Contrarian fear (+0.84 at 0.3), contrarian crowded longs (-0.5 at 0.3) and the
        // news (+0.6 at 0.4) average to 0.342 over a weight total of one.
        assert!(
            (all.external_score - 0.342).abs() < 1e-12,
            "{}",
            all.external_score
        );
        assert!(all.reasons.iter().any(|line| line.contains("venue answered")));
        assert!(all.reasons.iter().any(|line| line.contains("4 of 4")));
        let json = serde_json::to_value(&all).expect("a context is data");
        assert_eq!(json["venue"]["status"], "ok");
        assert_eq!(json["sentiment"]["status"], "ok");
        assert_eq!(json["news"]["event_risk"], "low");
    }

    #[test]
    fn a_missing_feed_lowers_the_confidence_and_says_why() {
        let partial = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(venue_ok()),
            Ok(sentiment_ok(20.0)),
            Err("funding refused".to_string()),
            Err("the wire refused".to_string()),
        );
        assert!(
            (partial.confidence - 0.5).abs() < 1e-12,
            "{}",
            partial.confidence
        );
        assert_eq!(partial.funding.status, FeedStatus::Unavailable);
        assert_eq!(partial.news.status, FeedStatus::Unavailable);
        assert!(partial
            .reasons
            .iter()
            .any(|line| line.contains("funding did not answer")));
        assert!(partial
            .reasons
            .iter()
            .any(|line| line.contains("news did not answer")));
        // A reading of 20 is contrarian +0.6, and with the news and the funding gone it
        // carries the whole score on its own weight.
        assert!(
            (partial.external_score - 0.6).abs() < 1e-12,
            "{}",
            partial.external_score
        );
        assert_eq!(partial.recommended_regime, "neutral");

        let nothing = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Err("venue down".to_string()),
            Err("fng down".to_string()),
            Err("funding down".to_string()),
            Err("news down".to_string()),
        );
        assert_eq!(nothing.confidence, 0.0);
        assert_eq!(nothing.external_score, 0.0);
        assert_eq!(nothing.recommended_regime, "neutral");
        assert_eq!(nothing.venue.status, FeedStatus::Unavailable);
        // Nothing is invented for a feed that did not answer.
        assert_eq!(nothing.news.news_score, 0.0);
        assert_eq!(nothing.sentiment.contrarian_score, 0.0);
        assert_eq!(nothing.funding.positioning_score, 0.0);
        assert!(
            nothing
                .reasons
                .iter()
                .all(|line| line.contains("did not answer")
                    || line.contains("recommended regime")
                    || line.contains("0 of 4"))
        );
    }

    #[test]
    fn event_risk_and_a_moving_day_choose_the_regime() {
        let shock = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(venue_ok()),
            Ok(sentiment_ok(50.0)),
            Ok(funding_ok(0.0)),
            Ok(news_ok(0.0, EventRisk::High)),
        );
        assert_eq!(shock.recommended_regime, "news_shock");

        let quiet = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(venue_ok()),
            Ok(sentiment_ok(50.0)),
            Ok(funding_ok(0.0)),
            Ok(news_ok(0.0, EventRisk::Elevated)),
        );
        assert_eq!(quiet.recommended_regime, "vol_spike");

        let volatile = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(VenueContext {
                change_24h_pct: Some(-7.5),
                ..venue_ok()
            }),
            Ok(sentiment_ok(50.0)),
            Ok(funding_ok(0.0)),
            Ok(news_ok(0.0, EventRisk::Low)),
        );
        assert_eq!(volatile.recommended_regime, "vol_spike");
        // Event risk outranks a moving day.
        let both = compose(
            "BTC-EUR".to_string(),
            "BTC".to_string(),
            Ok(VenueContext {
                change_24h_pct: Some(9.0),
                ..venue_ok()
            }),
            Ok(sentiment_ok(50.0)),
            Ok(funding_ok(0.0)),
            Ok(news_ok(0.0, EventRisk::High)),
        );
        assert_eq!(both.recommended_regime, "news_shock");
        // And a regime the scenario engine can actually parse.
        let parsed: lucina_trading_strategy::ScenarioRegime =
            shock.recommended_regime.parse().expect("a documented regime");
        assert_eq!(parsed, lucina_trading_strategy::ScenarioRegime::NewsShock);
    }

    // -- transport -----------------------------------------------------------

    #[tokio::test]
    async fn every_source_is_read_from_one_mock_server() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .and(query_param("market", "BTC-EUR"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
                "market": "BTC-EUR",
                "bid": "99500.0",
                "ask": "99520.0",
                "bidSize": "1.5",
                "askSize": "0.5",
                "timestamp": 1759756800000i64
            }])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/ticker/24h"))
            .and(query_param("market", "BTC-EUR"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
                "market": "BTC-EUR",
                "change": -0.0234,
                "volumeQuote": "12345678.0"
            }])))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/fng/"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"value": "8", "value_classification": "Extreme Fear"}]
            })))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/fapi/v1/premiumIndex"))
            .and(query_param("symbol", "BTCUSDT"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "markPrice": "99600.0",
                "indexPrice": "99500.0",
                "lastFundingRate": "0.0009"
            })))
            .expect(1)
            .mount(&server)
            .await;
        let wire = "<rss><channel><item><title>Bitcoin ETF inflow approval rallies BTC</title>"
            .to_string()
            + "<link>https://coindesk.com/a</link>"
            + "<pubDate>Mon, 06 Oct 2025 12:00:00 +0000</pubDate></item></channel></rss>";
        Mock::given(method("GET"))
            .and(path("/feeds/coindesk"))
            .respond_with(ResponseTemplate::new(200).set_body_string(wire))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/feeds/cointelegraph"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .expect(1)
            .mount(&server)
            .await;

        let client = SignalsClient::with_sources(
            server.uri(),
            format!("{}/fng/?limit=7", server.uri()),
            format!("{}/fapi/v1/premiumIndex", server.uri()),
            vec![
                format!("{}/feeds/coindesk", server.uri()),
                format!("{}/feeds/cointelegraph", server.uri()),
            ],
        );
        let context = client.fetch_context("BTC-EUR").await.expect("it answers");

        assert_eq!(context.market, "BTC-EUR");
        assert_eq!(context.symbol, "BTC");
        assert_eq!(context.venue.status, FeedStatus::Ok);
        assert_eq!(context.venue.bid, Some(99_500.0));
        assert_eq!(context.venue.ask, Some(99_520.0));
        let mid = context.venue.mid.expect("a mid");
        assert!((mid - 99_510.0).abs() < 1e-9);
        // A twenty euro spread on a ninety-nine thousand mid is about two basis points.
        let spread = context.venue.spread_bps.expect("a spread");
        assert!(spread > 1.0 && spread < 3.0, "{spread}");
        assert_eq!(context.venue.book_imbalance, Some(0.5));
        // Bitvavo's `change` is a fraction of the last price, so it is scaled to a percent.
        let change = context.venue.change_24h_pct.expect("a change");
        assert!((change + 2.34).abs() < 1e-9, "{change}");
        assert_eq!(context.venue.volume_24h_quote, Some(12_345_678.0));
        // The published schedule plus the observed spread, both ways.
        assert_eq!(context.venue.maker_fee_bps, 15.0);
        assert_eq!(context.venue.taker_fee_bps, 25.0);
        let maker = context.venue.maker_round_trip_bps.expect("a maker cost");
        let taker = context.venue.taker_round_trip_bps.expect("a taker cost");
        assert!((maker - (30.0 + spread)).abs() < 1e-9, "{maker}");
        assert!((taker - (50.0 + spread + 10.0)).abs() < 1e-9, "{taker}");
        // Taker costs more than maker, and the gap is the spread plus the slippage allowance.
        assert!(taker > maker + 20.0);

        assert_eq!(context.sentiment.value, Some(8.0));
        assert!((context.sentiment.contrarian_score - 0.84).abs() < 1e-12);
        assert_eq!(context.funding.status, FeedStatus::Ok);
        let funding = context.funding.funding_rate_bps;
        assert!((funding - 9.0).abs() < 1e-9, "{funding}");
        let basis = context.funding.basis_bps.expect("a basis");
        // A hundred dollars of premium on a ninety-nine and a half thousand index.
        assert!(basis > 10.0 && basis < 10.1, "{basis}");
        assert!(context.funding.positioning_score > 0.0);

        // One wire answered and one refused: the context still composes, and says so.
        assert_eq!(context.news.status, FeedStatus::Ok);
        assert_eq!(context.news.items_seen, 1);
        assert_eq!(context.news.items_kept, 1);
        assert!(context.news.news_score > 0.0);
        let warning = context.news.detail.clone().expect("a warning");
        assert!(warning.contains("cointelegraph"), "{warning}");
        assert_eq!(context.confidence, 1.0);
        assert_eq!(context.recommended_regime, "neutral");
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("news warning")));
        assert_eq!(context.news.headlines[0].source, "coindesk.com");
    }

    #[tokio::test]
    async fn three_dead_feeds_leave_the_venue_working() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ticker/book"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
                "market": "ETH-EUR",
                "bid": "3000.0",
                "ask": "3006.0",
                "bidSize": "2.0",
                "askSize": "2.0"
            }])))
            .expect(1)
            .mount(&server)
            .await;
        // Fear & Greed, the perps and every wire are never mounted, so they answer 404.
        let client = SignalsClient::with_sources(
            server.uri(),
            format!("{}/fng/", server.uri()),
            format!("{}/fapi/v1/premiumIndex", server.uri()),
            vec![format!("{}/feeds/coindesk", server.uri())],
        );
        let context = client.fetch_context("ETH-EUR").await.expect("it answers");

        assert_eq!(context.symbol, "ETH");
        assert_eq!(context.venue.status, FeedStatus::Ok);
        assert_eq!(context.venue.mid, Some(3003.0));
        assert_eq!(context.sentiment.status, FeedStatus::Unavailable);
        assert_eq!(context.funding.status, FeedStatus::Unavailable);
        assert_eq!(context.news.status, FeedStatus::Unavailable);
        assert!((context.confidence - 0.25).abs() < 1e-12);
        // Nothing is invented for the feeds that did not answer.
        assert_eq!(context.sentiment.value, None);
        assert_eq!(context.news.news_score, 0.0);
        assert_eq!(context.funding.funding_rate_bps, 0.0);
        // The venue carries no direction, so with the others gone the score is neutral.
        assert_eq!(context.external_score, 0.0);
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("1 of 4 feeds answered")));
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("sentiment did not answer")));
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("funding did not answer")));
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("news did not answer")));
        assert_eq!(context.recommended_regime, "neutral");
    }

    #[tokio::test]
    async fn a_dead_venue_is_unavailable_and_says_why() {
        let server = MockServer::start().await;
        // Nothing is mounted, so the book refuses and every other feed refuses with it.
        let client = SignalsClient::with_sources(
            format!("{}/v2", server.uri()),
            format!("{}/fng/", server.uri()),
            format!("{}/fapi/v1/premiumIndex", server.uri()),
            Vec::new(),
        );
        let context = client.fetch_context("BTC-EUR").await.expect("it answers");
        assert_eq!(context.venue.status, FeedStatus::Unavailable);
        assert_eq!(context.venue.bid, None);
        assert_eq!(context.venue.mid, None);
        assert_eq!(context.venue.spread_bps, None);
        assert_eq!(context.venue.maker_round_trip_bps, None);
        assert!(context.venue.detail.is_some());
        assert!(!context.venue.live());
        // The published schedule is known whether or not the book answered.
        assert_eq!(context.venue.maker_fee_bps, BITVAVO_MAKER_FEE_BPS);
        assert_eq!(context.venue.taker_fee_bps, BITVAVO_TAKER_FEE_BPS);
        assert_eq!(context.confidence, 0.0);
        assert_eq!(context.external_score, 0.0);
        assert!(context
            .reasons
            .iter()
            .any(|line| line.contains("venue did not answer")));
    }

    #[tokio::test]
    async fn a_market_the_venue_cannot_quote_is_refused_before_any_request() {
        let server = MockServer::start().await;
        let client = SignalsClient::with_sources(
            server.uri(),
            format!("{}/fng/", server.uri()),
            format!("{}/fapi/v1/premiumIndex", server.uri()),
            Vec::new(),
        );
        let error = client.fetch_context("not a market").await.unwrap_err();
        assert!(error.contains("market"), "{error}");
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn a_source_that_overruns_is_a_source_that_did_not_answer() {
        // The budget is a constant, so the overrun is exercised through the guard itself
        // rather than by making a test wait the five seconds production allows.
        let late = guarded_with(Duration::from_millis(20), async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            Ok::<_, String>("late".to_string())
        })
        .await;
        assert_eq!(late.unwrap_err(), "no answer within 20ms");

        let quick = guarded_with(Duration::from_secs(5), async {
            Ok::<_, String>("answered".to_string())
        })
        .await;
        assert_eq!(quick.expect("inside the budget"), "answered");

        // A source that answers with a refusal keeps its own reason.
        let refused: Result<String, String> = guarded(async {
            Err("the wire refused".to_string())
        })
        .await;
        assert_eq!(refused.unwrap_err(), "the wire refused");
        assert_eq!(SOURCE_TIMEOUT, Duration::from_secs(5));
    }

    #[test]
    fn a_trailing_slash_on_a_base_url_does_not_double_the_path() {
        let client = SignalsClient::with_sources(
            "https://api.example.test/v2/",
            "https://api.example.test/fng/",
            "https://api.example.test/fapi/v1/premiumIndex/",
            vec!["https://api.example.test/feeds/".to_string()],
        );
        assert_eq!(client.bitvavo.base_url(), "https://api.example.test/v2");
        assert_eq!(
            client.funding_url,
            "https://api.example.test/fapi/v1/premiumIndex"
        );
        assert_eq!(client.fng_url, "https://api.example.test/fng/");
        assert_eq!(client.news_urls.len(), 1);
    }

    #[test]
    fn self_closing_item_does_not_swallow_the_next_headline() {
        let xml = "<rss><channel><item/><item><title>Bitcoin ETF inflow rises</title><link>https://example.com/1</link></item></channel></rss>";
        let items = parse_rss_items(xml);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].title, "Bitcoin ETF inflow rises");
    }

    #[tokio::test]
    async fn non_rss_html_on_200_degrades_news_to_unavailable() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/rss"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<html><body>not a feed</body></html>"))
            .mount(&server)
            .await;
        let client = SignalsClient::with_sources(
            format!("{}/v2", server.uri()),
            format!("{}/fng/", server.uri()),
            format!("{}/fapi/v1/premiumIndex", server.uri()),
            vec![format!("{}/rss", server.uri())],
        );
        let ctx = client.fetch_context("BTC-EUR").await.expect("degrades cleanly");
        assert_eq!(ctx.news.status, FeedStatus::Unavailable);
    }
}
