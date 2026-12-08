//! LT-C005 · singular property: **broker isolation, reconciliation completeness and
//! the no-withdrawal guarantee**.
//!
//! Four clauses, each pinned below.
//!
//! 1. *Isolation.* `Trading212Client::paper`, `BitvavoClient::paper` and `PaperBook`
//!    can never submit a real-money order. The Bitvavo paper client refuses
//!    `POST /order` and `DELETE /order` before it builds a request, the Trading 212
//!    paper client is built against the demo host only, and the paper book holds no
//!    transport of any kind.
//! 2. *No money movement.* No withdrawal, deposit or transfer route, function or
//!    operation exists anywhere in `crates/broker/src/`.
//! 3. *Credential containment.* Neither credential type writes key material into
//!    `Debug`, `Display` or an error message, and neither consults a repository
//!    `.env` file.
//! 4. *Reconciliation completeness.* `reconcile_orders` classifies every transition,
//!    and its report is a function of the two books rather than of their ordering.
//!
//! Everything runs offline. The venues are `wiremock` servers, and the one probe that
//! needs an unreachable host uses a loopback port that was bound and released, so no
//! packet leaves the machine.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use base64::Engine;
use chrono::{DateTime, TimeZone, Utc};
use lucina_trading_broker::bitvavo::{
    API_KEY_FILE as BITVAVO_KEY_FILE, API_SECRET_FILE as BITVAVO_SECRET_FILE,
    HEADER_SIGNATURE as BITVAVO_SIGNATURE_HEADER, PAPER_ORDER_REFUSAL,
};
use lucina_trading_broker::trading212::{
    API_KEY_ENV, API_KEY_FILE, API_SECRET_ENV, API_SECRET_FILE, XDG_SECRETS_SUBDIR,
};
use lucina_trading_broker::{
    reconcile_orders, BitvavoClient, BitvavoCredentials, Broker, BrokerError, LiveAuthorization,
    OrderDrift, PaperBook, PaperQuote, ReconciliationReport, SimConfig, Trading212Client,
    Trading212Credentials, BITVAVO_BASE_URL, LIVE_BASE_URL, PAPER_BASE_URL,
};
use lucina_trading_core::{
    CapitalPolicy, ExecutionMode, OrderRequest, OrderState, OrderStatus, OrderType, RiskEngine,
    Side, TimeValidity,
};
use serde_json::json;
use wiremock::matchers::{any, method};
use wiremock::{Mock, MockServer, ResponseTemplate};

// -------------------------------------------------------------------------------------
// Fixtures
// -------------------------------------------------------------------------------------

const T212_KEY: &str = "t212-sentinel-key-8f13";
const T212_SECRET: &str = "t212-sentinel-secret-4a90";
const BV_KEY: &str = "bv-sentinel-key-2c77";
const BV_SECRET: &str = "bv-sentinel-secret-b1e6";

fn moment() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 8, 9, 30, 0).unwrap()
}

fn next_day() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 12, 9, 9, 30, 0).unwrap()
}

fn t212_credentials() -> Trading212Credentials {
    Trading212Credentials::new(T212_KEY, T212_SECRET)
}

fn bitvavo_credentials() -> BitvavoCredentials {
    BitvavoCredentials::new(BV_KEY, BV_SECRET)
}

/// The only owner policy that can mint a `LiveAuthorization`: every bound filled and
/// `live_authorized` signed off.
fn signed_policy(live_authorized: bool) -> CapitalPolicy {
    CapitalPolicy {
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
        live_authorized,
        authorized_instruments: vec!["VWCEd_EQ".to_string()],
        ..CapitalPolicy::default()
    }
}

fn authorized() -> LiveAuthorization {
    LiveAuthorization::from_engine(&RiskEngine::new(signed_policy(true)))
        .expect("a complete, signed policy authorizes live trading")
}

fn limit_order(symbol: &str, side: Side) -> OrderRequest {
    OrderRequest::limit(
        format!("cid-{symbol}-{}", side.as_str()),
        symbol,
        side,
        0.5,
        90_000.0,
        TimeValidity::Day,
        "EUR",
        moment(),
    )
}

fn paper_costs() -> SimConfig {
    SimConfig {
        commission_per_order: 1.0,
        spread_bps: 0.0,
        slippage_bps: 0.0,
        fx_fee_bps: 0.0,
        base_currency: Some("EUR".to_string()),
    }
}

fn order(
    order_id: &str,
    state: OrderState,
    filled: f64,
    client_order_id: Option<&str>,
) -> OrderStatus {
    OrderStatus {
        order_id: order_id.to_string(),
        client_order_id: client_order_id.map(str::to_string),
        symbol: "VWCEd_EQ".to_string(),
        side: Side::Buy,
        order_type: OrderType::Limit,
        time_validity: TimeValidity::Day,
        currency: "EUR".to_string(),
        requested_quantity: 4.0,
        filled_quantity: filled,
        limit_price: Some(11.0),
        average_fill_price: None,
        state,
        status_message: None,
        created_at: moment(),
        updated_at: moment(),
    }
}

/// A loopback URL whose port was bound and then released, so a connection attempt is
/// refused by the kernel instead of reaching a real host.
fn closed_loopback_url() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    let address = listener.local_addr().expect("the bound address");
    drop(listener);
    format!("http://{address}")
}

/// Fail rather than hang: a refusal produced without a socket returns at once, so
/// anything that needs waiting was waiting on a connection.
async fn promptly<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(std::time::Duration::from_secs(20), future)
        .await
        .expect("answered without touching the network")
}

// -------------------------------------------------------------------------------------
// Source scanning helpers (clauses 1, 2 and 3)
// -------------------------------------------------------------------------------------

/// Words that name a money-movement operation. `cash` is deliberately absent: the
/// balance fields that report it are reads, not transfers.
const MONEY_WORDS: [&str; 5] = ["withdraw", "deposit", "transfer", "payout", "remittance"];

/// The route prefixes the shipped adapters may address. Anything else is a new
/// endpoint that this property has not been argued about.
const ALLOWED_ROUTES: [&str; 8] = [
    "/equity/",    // Trading 212: account summary, positions, orders.
    "/order",      // Bitvavo: place, cancel and read one order.
    "/ordersOpen", // Bitvavo: the working book.
    "/balance",    // Bitvavo: holdings.
    "/ticker/",    // Bitvavo: public prices.
    "/time",       // Bitvavo: the server clock.
    "/v2",         // The Bitvavo REST root.
    "/api/",       // The Trading 212 REST root.
];

/// The crate's own sources, sorted, as `(file name, contents)`.
fn broker_sources() -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut pending = vec![root];
    let mut files = Vec::new();
    while let Some(dir) = pending.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("{} is readable: {error}", dir.display()))
            .map(|entry| entry.expect("a directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                let name = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .expect("a utf-8 file name")
                    .to_string();
                files.push((
                    name,
                    std::fs::read_to_string(&path).expect("a readable source"),
                ));
            }
        }
    }
    files.sort();
    files
}

/// Text before `#[cfg(test)]`, i.e. what the crate ships. Every module here keeps its
/// tests last, so the cut is exact and the scan judges production code rather than the
/// assertions that probe it.
fn production(source: &str) -> &str {
    match source.find("#[cfg(test)]") {
        Some(position) => &source[..position],
        None => source,
    }
}

/// One line with its trailing `//` comment gone. String literals are tracked, so a
/// documented URL (`https://…`) stays code.
fn code_of(line: &str) -> &str {
    let mut inside = false;
    let mut escaped = false;
    for (index, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if inside => escaped = true,
            '"' => inside = !inside,
            '/' if !inside && line[index..].starts_with("//") => {
                return &line[..index];
            }
            _ => {}
        }
    }
    line
}

/// Production code, comment-free, blank lines dropped.
fn production_code(source: &str) -> String {
    production(source)
        .lines()
        .map(|line| code_of(line).trim_end())
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Contents of every double-quoted run on a line of code.
fn string_literals(line: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut current = String::new();
    let mut inside = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            if inside {
                current.push(ch);
            }
            escaped = false;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                if inside {
                    current.push('\\');
                }
            }
            '"' => {
                if inside {
                    found.push(std::mem::take(&mut current));
                }
                inside = !inside;
            }
            other if inside => current.push(other),
            _ => {}
        }
    }
    found
}

fn looks_like_money(text: &str) -> bool {
    let lowered = text.to_ascii_lowercase();
    MONEY_WORDS.iter().any(|word| lowered.contains(word))
}

/// The path a literal addresses: after the host for an absolute URL, itself otherwise.
fn addressed_path(literal: &str) -> &str {
    match literal.split_once("://") {
        Some((_, rest)) => match rest.find('/') {
            Some(position) => &rest[position..],
            None => "/",
        },
        None => literal,
    }
}

/// Every route or URL literal in a block of code.
fn route_literals(code: &str) -> Vec<String> {
    code.lines()
        .flat_map(|line| string_literals(line).into_iter())
        .filter(|literal| literal.starts_with('/') || literal.contains("://"))
        .collect()
}

/// Names of the functions declared in a block of code, with literals blanked out so a
/// string can neither hide nor invent one.
fn declared_functions(code: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in code.lines() {
        let mut skeleton = String::new();
        let mut inside = false;
        for ch in line.chars() {
            match ch {
                '"' => {
                    inside = !inside;
                    skeleton.push('"');
                }
                other if !inside => skeleton.push(other),
                _ => {}
            }
        }
        let mut rest = skeleton.as_str();
        while let Some(position) = rest.find("fn ") {
            let tail = rest[position + 3..].trim_start();
            let name: String = tail
                .chars()
                .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_')
                .collect();
            if !name.is_empty() {
                names.push(name);
            }
            rest = tail;
        }
    }
    names
}

/// Every `src/**/*.rs` file in the workspace, as `(crate-relative path, contents)`.
fn workspace_sources() -> Vec<(String, String)> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/broker sits two levels below the workspace root")
        .join("crates");
    let mut files = Vec::new();
    let mut pending = std::fs::read_dir(&workspace)
        .expect("the crates directory exists")
        .filter_map(|entry| entry.ok().map(|entry| entry.path().join("src")))
        .collect::<Vec<_>>();
    while let Some(dir) = pending.pop() {
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)
            .expect("src exists")
            .filter_map(Result::ok)
        {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                let relative = path
                    .strip_prefix(&workspace)
                    .unwrap_or(path.as_path())
                    .display()
                    .to_string();
                files.push((
                    relative,
                    std::fs::read_to_string(&path).expect("a readable source"),
                ));
            }
        }
    }
    files.sort();
    files
}

// -------------------------------------------------------------------------------------
// Clause 1 · isolation: no paper surface can submit a real-money order
// -------------------------------------------------------------------------------------

#[test]
fn prop_paper_constructors_never_address_a_live_venue() {
    // Trading 212: the paper constructor and the mode table both land on the demo
    // host, and the demo host is the only one reachable without a policy token.
    let paper = Trading212Client::paper(t212_credentials());
    assert_eq!(paper.base_url(), PAPER_BASE_URL);
    assert_eq!(paper.mode(), ExecutionMode::Paper);
    assert!(
        !paper.base_url().contains("live.trading212.com"),
        "a paper client addressed the live host: {}",
        paper.base_url()
    );
    assert_eq!(
        Trading212Client::endpoint(ExecutionMode::Paper),
        PAPER_BASE_URL
    );
    assert_eq!(
        Trading212Client::endpoint(ExecutionMode::Backtest),
        PAPER_BASE_URL,
        "a backtest must not inherit the live host either"
    );
    assert_ne!(PAPER_BASE_URL, LIVE_BASE_URL);
    assert!(
        !format!("{paper:?}").contains("live.trading212.com"),
        "debug output of a paper client: {paper:?}"
    );

    // Bitvavo runs one environment, so paper is the real host and read-only; the
    // mutation tests pin that half.
    let reader = BitvavoClient::paper(bitvavo_credentials());
    assert_eq!(reader.mode(), ExecutionMode::Paper);
    assert_eq!(reader.base_url(), BITVAVO_BASE_URL);

    // The paper book has no venue address at all, and answers in paper mode.
    let book = PaperBook::new(Some(60_000.0), paper_costs()).expect("a funded book");
    assert_eq!(Broker::mode(&book), ExecutionMode::Paper);
}

#[tokio::test]
async fn prop_bitvavo_paper_refuses_order_mutation_before_building_a_request() {
    // A server that answers anything, so a request that was built would also land.
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(500).set_body_string("a paper client spoke"))
        .mount(&server)
        .await;

    let client = BitvavoClient::paper(bitvavo_credentials()).with_base_url(server.uri());
    let refusal = |error: BrokerError, action: &str| match error {
        BrokerError::Refused(reason) => {
            assert!(reason.contains(PAPER_ORDER_REFUSAL), "{reason}");
            assert!(reason.contains(action), "{reason}");
            assert!(reason.contains("was not sent"), "{reason}");
            assert!(!reason.contains(BV_SECRET), "the secret reached a message");
            assert!(!reason.contains(BV_KEY), "the key reached a message");
        }
        other => panic!("expected a refusal for {action}, got {other:?}"),
    };

    refusal(
        promptly(client.place_limit_order(&limit_order("BTC-EUR", Side::Buy)))
            .await
            .unwrap_err(),
        "place_limit_order",
    );
    refusal(
        promptly(client.place_limit_order(&limit_order("BTC-EUR", Side::Sell)))
            .await
            .unwrap_err(),
        "place_limit_order",
    );
    refusal(
        promptly(client.cancel_order("o-1")).await.unwrap_err(),
        "cancel_order",
    );
    // The gate runs first: an id that could escape the route, and an empty one, are
    // refused as mutations rather than as lookups.
    refusal(
        promptly(client.cancel_order("../order")).await.unwrap_err(),
        "cancel_order",
    );
    refusal(
        promptly(client.cancel_order("   ")).await.unwrap_err(),
        "cancel_order",
    );

    assert!(
        server.received_requests().await.unwrap().is_empty(),
        "a paper mutation reached the venue"
    );

    // Stronger: a client aimed at a port that refuses connections still answers with a
    // refusal rather than a transport error, which is only possible if no request was
    // built, let alone sent.
    let dead = BitvavoClient::paper(bitvavo_credentials()).with_base_url(closed_loopback_url());
    let error = promptly(dead.place_limit_order(&limit_order("BTC-EUR", Side::Buy)))
        .await
        .unwrap_err();
    assert!(
        matches!(error, BrokerError::Refused(_)),
        "the paper client tried to open a socket: {error:?}"
    );
    let error = promptly(dead.cancel_order("o-1")).await.unwrap_err();
    assert!(matches!(error, BrokerError::Refused(_)), "{error:?}");
    assert!(!error.to_string().contains(BV_SECRET));

    // A backtest-mode client is refused by the same gate, so no mode other than `Live`
    // can reach the order routes at all.
    let sim = BitvavoClient::public().with_base_url(server.uri());
    assert_eq!(sim.mode(), ExecutionMode::Backtest);
    refusal(
        promptly(sim.place_limit_order(&limit_order("BTC-EUR", Side::Buy)))
            .await
            .unwrap_err(),
        "place_limit_order",
    );
    refusal(
        promptly(sim.cancel_order("o-1")).await.unwrap_err(),
        "cancel_order",
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn prop_bitvavo_paper_reads_are_allowed_and_only_reads_happen() {
    // The isolation is about submitting orders, not about being unusable: reads work,
    // and a mixed session never issues a mutation.
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(|request: &wiremock::Request| match request.url.path() {
            "/time" => ResponseTemplate::new(200).set_body_json(json!({"time": 1_765_100_400_000i64})),
            "/ticker/book" => ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "bid": "90000", "bidSize": "1", "ask": "90010", "askSize": "1"}
            ])),
            "/ticker/price" => ResponseTemplate::new(200).set_body_json(json!([
                {"market": "BTC-EUR", "price": "90000"}
            ])),
            "/balance" => ResponseTemplate::new(200).set_body_json(json!([
                {"symbol": "EUR", "available": "500", "inOrder": "0"},
                {"symbol": "BTC", "available": "0.5", "inOrder": "0"}
            ])),
            "/ordersOpen" => ResponseTemplate::new(200).set_body_json(json!([
                {"orderId": "o-1", "market": "BTC-EUR", "side": "buy", "amount": "1",
                 "amountRemaining": "0.5", "filledAmount": "0.5", "status": "partiallyFilled"}
            ])),
            "/order" => ResponseTemplate::new(200).set_body_json(json!({
                "orderId": "o-1", "market": "BTC-EUR", "side": "buy", "amount": "1",
                "amountRemaining": "0.5", "filledAmount": "0.5", "status": "partiallyFilled"
            })),
            other if other.ends_with("/candles") => ResponseTemplate::new(200).set_body_json(json!([])),
            other => ResponseTemplate::new(500).set_body_string(format!("unexpected read {other}")),
        })
        .mount(&server)
        .await;

    let client = BitvavoClient::paper(bitvavo_credentials()).with_base_url(server.uri());
    let venue: &dyn Broker = &client;
    assert_eq!(venue.account_summary().await.unwrap().currency, "EUR");
    assert_eq!(venue.positions().await.unwrap().len(), 1);
    assert_eq!(venue.open_orders().await.unwrap().len(), 1);
    assert_eq!(venue.get_order("o-1").await.unwrap().order_id, "o-1");
    assert!(client.server_time_ms().await.unwrap() > 0);
    assert_eq!(client.ticker_book("BTC-EUR").await.unwrap().ask, 90_010.0);
    assert!(client.candles("BTC-EUR", "1d", 5).await.unwrap().is_empty());

    // The mutations, refused in place.
    assert!(venue
        .place_limit_order(&limit_order("BTC-EUR", Side::Buy))
        .await
        .is_err());
    assert!(venue.cancel_order("o-1").await.is_err());

    let received = server.received_requests().await.unwrap();
    assert!(!received.is_empty(), "the reads should have arrived");
    for request in &received {
        assert_eq!(
            request.method.as_str(),
            "GET",
            "a paper client issued {} {}",
            request.method,
            request.url.path()
        );
        assert!(
            !looks_like_money(request.url.path()),
            "money-movement route {}",
            request.url.path()
        );
        // A private read is signed; a mutation would be too, and must never happen.
        if request.url.path() == "/order" {
            assert!(request
                .headers
                .get(BITVAVO_SIGNATURE_HEADER)
                .is_some_and(|value| !value.is_empty()));
        }
    }

    // Only a policy-signed `live` client can post, and its refusal gate then opens.
    let live = BitvavoClient::live(bitvavo_credentials(), authorized()).with_base_url(server.uri());
    assert_eq!(live.mode(), ExecutionMode::Live);
    // The mock answers `POST /order` with nothing sensible, so the call may fail on the
    // payload — what matters is that it is no longer refused by the mode gate.
    let error = promptly(live.place_limit_order(&limit_order("BTC-EUR", Side::Buy)))
        .await
        .map(|_| ())
        .unwrap_err();
    assert!(
        !matches!(error, BrokerError::Refused(_)),
        "a live-authorized client was still refused: {error:?}"
    );
}

#[tokio::test]
async fn prop_trading212_paper_traffic_stays_on_equity_routes() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "o-1", "clientId": "cid", "ticker": "VWCEd_EQ", "type": "Limit",
            "quantity": 1.0, "limitPrice": 11.0, "filledQuantity": 0.0, "status": "Placed"
        })))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "o-1"})))
        .mount(&server)
        .await;

    // The client is the one `paper` builds; only its host moves to the mock, which is
    // what `with_base_url` is for.
    let client = Trading212Client::paper(t212_credentials())
        .with_base_url(server.uri())
        .with_account_currency("EUR");
    assert_eq!(client.mode(), ExecutionMode::Paper);
    assert_eq!(client.base_url(), server.uri());
    let venue: &dyn Broker = &client;
    venue.account_summary().await.ok();
    venue.positions().await.ok();
    venue.open_orders().await.ok();
    venue.get_order("o-1").await.ok();
    venue
        .place_limit_order(&limit_order("VWCEd_EQ", Side::Buy))
        .await
        .ok();
    venue.cancel_order("o-1").await.ok();

    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 6, "every trait method should have spoken");
    for entry in &received {
        let route = entry.url.path();
        assert!(route.starts_with("/equity/"), "off-list route {route}");
        assert!(
            matches!(entry.method.as_str(), "GET" | "POST" | "DELETE"),
            "{route} used {}",
            entry.method
        );
        assert!(!looks_like_money(route), "money-movement route {route}");
        assert!(
            !route.contains("cash"),
            "a cash route was addressed: {route}"
        );
        for secret in [T212_KEY, T212_SECRET, BV_KEY, BV_SECRET] {
            assert!(
                !route.contains(secret) && !format!("{:?}", entry.headers).contains(secret),
                "credentials reached the wire path for {route}"
            );
        }
    }

    // The demo adapter is the only thing a paper constructor builds, and the live host
    // needs the policy-derived token to be named at all.
    assert_eq!(
        Trading212Client::paper(t212_credentials()).base_url(),
        "https://demo.trading212.com/api/v0"
    );
    let live = Trading212Client::live(t212_credentials(), authorized());
    assert_eq!(live.base_url(), LIVE_BASE_URL);
    assert_eq!(live.mode(), ExecutionMode::Live);
}

#[tokio::test]
async fn prop_live_submission_needs_a_policy_minted_authorization() {
    // Without the owner's signature the token does not exist, so the live
    // constructors cannot be called with one.
    let unsigned = LiveAuthorization::from_engine(&RiskEngine::new(CapitalPolicy::default()))
        .expect_err("the default policy does not authorize live trading");
    assert!(unsigned.iter().any(|why| why.contains("live_authorized")));

    let revoked = LiveAuthorization::from_engine(&RiskEngine::new(signed_policy(false)))
        .expect_err("revocation must take effect");
    assert!(revoked.iter().any(|why| why.contains("live_authorized")));

    let incomplete = CapitalPolicy {
        live_authorized: true,
        ..CapitalPolicy::default()
    };
    let reasons = LiveAuthorization::from_engine(&RiskEngine::new(incomplete))
        .expect_err("an incomplete policy is not a signature");
    assert!(!reasons.is_empty(), "{reasons:?}");
    for reason in &reasons {
        assert!(
            !reason.contains(BV_SECRET) && !reason.contains("Basic"),
            "a policy refusal named a credential: {reason}"
        );
    }

    // The token is only ever minted by the risk engine, it is stable, and it names the
    // single endpoint it unlocks.
    let token = authorized();
    assert_eq!(token.endpoint(), LIVE_BASE_URL);
    assert_eq!(
        LiveAuthorization::from_engine(&RiskEngine::new(signed_policy(true))).ok(),
        Some(token)
    );
}

#[tokio::test]
async fn prop_paper_book_makes_no_network_call_of_any_kind() {
    // Static: the paper venue holds no transport, no socket, no URL and no credential.
    let (_, source) = broker_sources()
        .into_iter()
        .find(|(name, _)| name == "paper_book.rs")
        .expect("paper_book.rs is part of the crate");
    let code = production_code(&source);
    for forbidden in [
        "reqwest",
        "hyper",
        "ureq",
        "TcpStream",
        "UdpSocket",
        "UnixStream",
        "std::net",
        "tokio::net",
        "wiremock",
        "Method::",
        ".send(",
        "with_base_url",
        "Credentials",
        "api_key",
        "http://",
        "https://",
        "wss://",
    ] {
        assert!(
            !code.contains(forbidden),
            "the paper book mentions {forbidden:?}, so it could reach a venue"
        );
    }
    assert!(
        code.contains("ExecutionMode::Paper"),
        "the book must only ever claim paper mode"
    );

    // Dynamic: a venue stands by, a full paper session runs — place, fill, cancel,
    // expire, rebuild — and the venue never hears a word.
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(500).set_body_string("the paper book phoned home"))
        .mount(&server)
        .await;

    let book = PaperBook::new(Some(60_000.0), paper_costs()).expect("a funded book");
    let venue: &dyn Broker = &book;
    let resting = venue
        .place_limit_order(&limit_order("BTC-EUR", Side::Buy))
        .await
        .expect("the book queues a resting limit");
    assert_eq!(resting.order_id, "paper-1");
    assert_eq!(resting.state, OrderState::Pending);
    assert_eq!(venue.open_orders().await.unwrap().len(), 1);
    assert_eq!(venue.account_summary().await.unwrap().currency, "EUR");
    assert!(venue.get_order("paper-1").await.is_ok());

    // Nothing fills until a price is handed in from outside.
    assert!(book.fills().is_empty(), "the book invented a fill");
    assert_eq!(book.cash(), 60_000.0);
    let fills = book.set_quote(PaperQuote::new("BTC-EUR", 49_000.0, 49_500.0, moment()));
    assert_eq!(fills.len(), 1, "the crossing quote caused the fill");
    assert_eq!(fills[0].price, 49_500.0);
    assert_eq!(venue.open_orders().await.unwrap().len(), 0);
    assert!(
        venue.cancel_order("paper-1").await.is_err(),
        "a filled order is not cancellable"
    );

    let second = venue
        .place_limit_order(&limit_order("ETH-EUR", Side::Buy))
        .await
        .expect("resting");
    assert_eq!(second.state, OrderState::Pending);
    venue.cancel_order("paper-2").await.unwrap();
    assert_eq!(
        book.order("paper-2").expect("recorded").state,
        OrderState::Cancelled
    );
    assert!(
        book.expire_stale_orders(next_day()).is_empty(),
        "both orders are settled already"
    );
    let rebuilt = PaperBook::reconstruct(60_000.0, paper_costs(), &book.orders(), &book.fills())
        .expect("a book rebuilds from its own journal");
    assert_eq!(rebuilt.cash(), book.cash());
    assert_eq!(rebuilt.orders().len(), book.orders().len());
    assert!(book.unsynced().fills.len() == 1 && !book.unsynced().is_empty());
    book.mark_synced();
    assert!(book.unsynced().is_empty());

    assert!(
        server.received_requests().await.unwrap().is_empty(),
        "the paper book opened a connection"
    );
}

#[test]
fn prop_no_shipped_code_reaches_a_live_venue() {
    // `with_base_url` is a documented test and reverse-proxy hook. Nothing shipped uses
    // it to aim a client at a real-money host.
    let retargeted: Vec<String> = workspace_sources()
        .into_iter()
        .filter_map(|(path, source)| {
            let hits = production_code(&source)
                .lines()
                .filter(|line| {
                    line.contains("with_base_url")
                        && (line.contains("live.trading212.com") || line.contains("LIVE_BASE_URL"))
                })
                .map(str::trim)
                .map(str::to_string)
                .collect::<Vec<_>>();
            (!hits.is_empty()).then(|| format!("{path}: {hits:?}"))
        })
        .collect();
    assert!(
        retargeted.is_empty(),
        "a shipped client was aimed at the live host: {retargeted:?}"
    );

    // And no shipped code constructs a live client at all: both `::live(` call sites
    // live inside the adapters' own tests.
    let constructed: Vec<String> = workspace_sources()
        .into_iter()
        .filter_map(|(path, source)| {
            let hits = production_code(&source)
                .lines()
                .filter(|line| line.contains("Client::live("))
                .map(str::trim)
                .map(str::to_string)
                .collect::<Vec<_>>();
            (!hits.is_empty()).then(|| format!("{path}: {hits:?}"))
        })
        .collect();
    assert!(
        constructed.is_empty(),
        "a live client is constructed in shipped code: {constructed:?}"
    );
}

// -------------------------------------------------------------------------------------
// Clause 2 · no withdrawal, deposit or transfer endpoint exists in the crate
// -------------------------------------------------------------------------------------

#[test]
fn prop_no_money_movement_route_or_function_exists_in_the_broker_crate() {
    let mut routes = BTreeSet::new();
    let mut functions = BTreeSet::new();
    for (name, source) in broker_sources() {
        let code = production_code(&source);
        for literal in route_literals(&code) {
            assert!(
                !looks_like_money(&literal),
                "{name} ships a money-movement endpoint: {literal}"
            );
            let path = addressed_path(&literal);
            let path = path.split(['?', '#']).next().unwrap_or(path).to_string();
            let permitted = path.ends_with("/candles")
                || ALLOWED_ROUTES.iter().any(|prefix| path.starts_with(prefix));
            assert!(
                permitted,
                "{name} addresses {literal}, which is not a read or an order route"
            );
            routes.insert(path);
        }
        for function in declared_functions(&code) {
            assert!(
                !looks_like_money(&function),
                "{name} exposes a money-movement operation: {function}"
            );
            functions.insert(function);
        }
    }
    assert!(
        routes.len() >= 6,
        "the scan should have found the adapters' routes, saw {routes:?}"
    );
    assert!(
        functions.contains("place_limit_order") && functions.contains("cancel_order"),
        "the scan missed the order operations it contrasts with: {functions:?}"
    );
}

#[test]
fn prop_broker_trait_exposes_no_money_movement_operation() {
    // Read the venue contract out of the shipped source rather than trusting prose.
    let (_, source) = broker_sources()
        .into_iter()
        .find(|(name, _)| name == "lib.rs")
        .expect("lib.rs");
    let start = source
        .find("pub trait Broker {")
        .expect("the Broker trait is declared");
    let end = source[start..]
        .find("\n}")
        .map(|offset| start + offset)
        .expect("the trait body closes");
    let declared: BTreeSet<String> = declared_functions(&production_code(&source[start..end]))
        .into_iter()
        .collect();
    let expected: BTreeSet<String> = [
        "mode",
        "account_summary",
        "positions",
        "open_orders",
        "place_limit_order",
        "cancel_order",
        "get_order",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(
        declared, expected,
        "the venue contract changed; a new method must be argued against the \
         no-withdrawal guarantee before it lands"
    );
}

#[test]
fn prop_the_only_mutations_the_adapters_issue_are_order_routes() {
    let code = broker_sources()
        .into_iter()
        .map(|(_, source)| production_code(&source))
        .collect::<Vec<_>>()
        .join("\n");
    let lines: Vec<&str> = code.lines().collect();
    for verb in ["Method::PUT", "Method::PATCH", ".put(", ".patch(", ".post("] {
        assert!(
            !code.contains(verb),
            "{verb} is a mutation verb the property does not cover"
        );
    }
    let mut mutations = 0usize;
    for (index, line) in lines.iter().enumerate() {
        if !(line.contains("Method::POST") || line.contains("Method::DELETE")) {
            continue;
        }
        // The route is usually on the same line or the next few, because the call is
        // built over a wrapped argument list.
        let window = lines[index..index + 5.min(lines.len() - index)].join(" ");
        let literals = string_literals(&window);
        let reached = literals.iter().any(|literal| literal.contains("order"));
        assert!(
            reached,
            "a mutation was sent somewhere that is not an order route: {window}"
        );
        assert!(
            literals.iter().all(|literal| !looks_like_money(literal)),
            "a mutation route names money movement: {window}"
        );
        mutations += 1;
    }
    assert_eq!(mutations, 4, "two submits and two cancels, one per adapter");
}

// -------------------------------------------------------------------------------------
// Clause 3 · credentials never leak, and a repository `.env` is never a source
// -------------------------------------------------------------------------------------

#[test]
fn prop_credentials_never_appear_in_debug_or_display() {
    let t212 = t212_credentials();
    assert_eq!(
        format!("{t212:?}"),
        "Trading212Credentials { api_key: \"[REDACTED]\", api_secret: \"[REDACTED]\" }"
    );
    assert_eq!(
        t212.to_string(),
        "Trading212Credentials([REDACTED])",
        "Display must not name either value"
    );

    let bitvavo = bitvavo_credentials();
    assert_eq!(
        format!("{bitvavo:?}"),
        "BitvavoCredentials { api_key: \"[REDACTED]\", api_secret: \"[REDACTED]\" }"
    );
    assert_eq!(
        bitvavo.to_string(),
        "BitvavoCredentials([REDACTED])",
        "Display must not name either value: {bitvavo}"
    );

    // The API key is often treated as public; here it is a credential, and neither
    // rendering may show it, for either venue.
    let renderings = [
        format!("{t212:?}"),
        t212.to_string(),
        format!("{bitvavo:?}"),
        bitvavo.to_string(),
    ];
    for rendered in &renderings {
        for secret in [T212_KEY, T212_SECRET, BV_KEY, BV_SECRET] {
            assert!(!rendered.contains(secret), "{rendered} leaked {secret:?}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }

    // Clients, in every mode and through every constructor.
    let clients = [
        format!("{:?}", Trading212Client::paper(t212.clone())),
        format!("{:?}", Trading212Client::live(t212.clone(), authorized())),
        format!("{:?}", BitvavoClient::paper(bitvavo.clone())),
        format!("{:?}", BitvavoClient::live(bitvavo.clone(), authorized())),
        format!("{:?}", BitvavoClient::public()),
    ];
    for rendered in &clients {
        for secret in [T212_KEY, T212_SECRET, BV_KEY, BV_SECRET] {
            assert!(!rendered.contains(secret), "{rendered} leaked {secret:?}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }
    // The whole struct, at every depth, is what a `{:?}` of a parent would print.
    let nested = format!(
        "{:?}",
        (Trading212Client::paper(t212.clone()), bitvavo.clone())
    );
    assert!(
        !nested.contains(T212_SECRET) && !nested.contains(BV_SECRET),
        "{nested}"
    );

    // The Basic header is derived secret material: reachable on purpose for the venue,
    // and never present in a debug rendering.
    let header = t212.basic_auth();
    assert!(header.starts_with("Basic "));
    let encoded = base64::engine::general_purpose::STANDARD
        .decode(header.trim_start_matches("Basic "))
        .expect("valid base64");
    assert_eq!(
        String::from_utf8(encoded).expect("utf-8"),
        format!("{T212_KEY}:{T212_SECRET}")
    );
    for rendered in clients.iter().chain(renderings.iter()) {
        assert!(
            !rendered.contains(&header),
            "the authorization header reached a rendering"
        );
    }
}

#[tokio::test]
async fn prop_credential_errors_never_echo_secret_material() {
    let mut messages: Vec<String> = Vec::new();

    // Trading 212: nothing found anywhere.
    messages.push(
        Trading212Credentials::discover(|_| None, None, None)
            .expect_err("no credentials exist in this environment")
            .to_string(),
    );
    // A directory holding a key and a blank secret: neither value comes back.
    let half = tempfile::tempdir().expect("tempdir");
    std::fs::write(half.path().join(API_KEY_FILE), format!("{T212_KEY}\n")).expect("write key");
    std::fs::write(half.path().join(API_SECRET_FILE), "   \n").expect("write blank secret");
    messages.push(
        Trading212Credentials::discover(|_| None, None, Some(half.path()))
            .expect_err("a blank secret is not a credential")
            .to_string(),
    );
    // A missing directory: the io error names a path, never a value.
    messages.push(
        Trading212Credentials::from_directory(Path::new("/nonexistent-lucina-secrets"))
            .expect_err("no such directory")
            .to_string(),
    );
    // Half a pair in the environment, and a pair loaded successfully (whose Display is
    // the redacted form).
    messages.push(
        Trading212Credentials::from_env_with(|name| {
            (name == API_KEY_ENV).then(|| T212_KEY.to_string())
        })
        .map(|loaded| loaded.to_string())
        .unwrap_or_else(|| "the environment carried half a pair".to_string()),
    );
    messages.push(
        Trading212Credentials::from_env_with(|name| {
            Some(
                (if name == API_KEY_ENV {
                    T212_KEY
                } else {
                    T212_SECRET
                })
                .to_string(),
            )
        })
        .expect("a complete pair")
        .to_string(),
    );

    // Bitvavo: the same three paths.
    messages.push(
        BitvavoCredentials::discover(|_| None, None, None)
            .expect_err("no credentials exist in this environment")
            .to_string(),
    );
    let bv_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(bv_dir.path().join(BITVAVO_KEY_FILE), format!("{BV_KEY}\n")).expect("write");
    std::fs::write(bv_dir.path().join(BITVAVO_SECRET_FILE), "\n").expect("write blank");
    messages.push(
        BitvavoCredentials::discover(|_| None, None, Some(bv_dir.path()))
            .expect_err("a blank secret is not a credential")
            .to_string(),
    );
    messages.push(
        BitvavoCredentials::from_directory(Path::new("/nonexistent-lucina-secrets"))
            .expect_err("no such directory")
            .to_string(),
    );
    messages.push(
        BitvavoCredentials::from_env_with(|name| {
            Some(
                (if name == "BITVAVO_API_KEY" {
                    BV_KEY
                } else {
                    BV_SECRET
                })
                .to_string(),
            )
        })
        .expect("a complete pair")
        .to_string(),
    );

    // Transport-layer and gate failures, produced by the clients that hold the keys.
    let t212_client =
        Trading212Client::paper(t212_credentials()).with_base_url(closed_loopback_url());
    let transport = promptly(t212_client.account_summary()).await.unwrap_err();
    messages.push(format!("{transport} and {transport:?}"));
    let unpriced = OrderRequest {
        limit_price: None,
        ..limit_order("VWCEd_EQ", Side::Buy)
    };
    let refused = promptly(t212_client.place_limit_order(&unpriced))
        .await
        .unwrap_err();
    messages.push(format!("{refused} and {refused:?}"));
    assert!(
        matches!(refused, BrokerError::Refused(_)),
        "an unpriced limit must be refused before the wire: {refused:?}"
    );

    let bitvavo_client =
        BitvavoClient::paper(bitvavo_credentials()).with_base_url(closed_loopback_url());
    let gate = promptly(bitvavo_client.cancel_order("o-1"))
        .await
        .unwrap_err();
    messages.push(format!("{gate} and {gate:?}"));
    let anonymous = BitvavoClient::public();
    let unsigned = promptly(anonymous.account_summary()).await.unwrap_err();
    assert!(
        matches!(unsigned, BrokerError::Credentials(_)),
        "a private read without a key must fail before the wire: {unsigned:?}"
    );
    messages.push(format!("{unsigned} and {unsigned:?}"));

    for message in &messages {
        for secret in [T212_KEY, T212_SECRET, BV_KEY, BV_SECRET] {
            assert!(
                !message.contains(secret),
                "a message echoed a credential: {message}"
            );
            // Both the wire form and the on-disk form with its trailing newline.
            let encoded = [
                base64::engine::general_purpose::STANDARD.encode(secret),
                base64::engine::general_purpose::STANDARD.encode(format!("{secret}\n")),
            ];
            for pair in encoded {
                assert!(
                    !message.contains(&pair),
                    "a message echoed an encoded credential: {message}"
                );
            }
        }
        assert!(
            !message.contains("Basic "),
            "an authorization header reached a message: {message}"
        );
    }
}

#[test]
fn prop_repository_dot_env_files_are_never_consulted() {
    // A directory shaped like a repository checkout whose `.env` holds both venues'
    // credentials. It is offered as the explicit secrets directory, and it is refused.
    let repo = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        repo.path().join(".env"),
        format!("{API_KEY_ENV}=dotenv-t212-key\n{API_SECRET_ENV}=dotenv-t212-secret\n"),
    )
    .expect("write .env");
    std::fs::write(
        repo.path().join(".env.local"),
        "BITVAVO_API_KEY=dotenv-bv-key\nBITVAVO_API_SECRET=dotenv-bv-secret\n",
    )
    .expect("write .env.local");

    let error = Trading212Credentials::discover(|_| None, None, Some(repo.path()))
        .expect_err("a .env file is not a credential source");
    let note = error.to_string();
    assert!(note.contains("tried:"), "{note}");
    let bitvavo_error = BitvavoCredentials::discover(|_| None, None, Some(repo.path()))
        .expect_err("a .env file is not a credential source");
    for leaked in [
        "dotenv-t212-key",
        "dotenv-t212-secret",
        "dotenv-bv-key",
        "dotenv-bv-secret",
    ] {
        assert!(
            !note.contains(leaked) && !bitvavo_error.to_string().contains(leaked),
            "a loader read a .env value: {leaked}"
        );
    }

    // The same shape under `$XDG_RUNTIME_DIR/lucina-secrets`.
    let runtime = tempfile::tempdir().expect("tempdir");
    let secrets = runtime.path().join(XDG_SECRETS_SUBDIR);
    std::fs::create_dir_all(&secrets).expect("create the secrets dir");
    std::fs::write(secrets.join(".env"), "TRADING212_API_KEY=xdg-dotenv-key\n").expect("write");
    std::fs::write(
        secrets.join(".env"),
        "BITVAVO_API_SECRET=xdg-dotenv-secret\n",
    )
    .expect("write");
    let error = Trading212Credentials::discover(|_| None, Some(runtime.path()), None)
        .expect_err("only the named secret files count");
    assert!(
        !error.to_string().contains("xdg-dotenv"),
        "the XDG fallback read a .env: {error}"
    );
    let error = BitvavoCredentials::discover(
        |name| Some(format!("noise-{name}")),
        Some(runtime.path()),
        None,
    )
    // The environment is a legitimate source, so a lookup that answers everything
    // succeeds — the point is that it succeeded from the environment and never read
    // the .env file that sits in the runtime secrets directory.
    .expect("the environment is consulted before any file");
    assert_eq!(error.api_key(), "noise-BITVAVO_API_KEY");

    // The named files *are* read, which proves the loader looks at a real source rather
    // than at nothing at all.
    std::fs::write(repo.path().join(API_KEY_FILE), "file-t212-key\n").expect("write");
    std::fs::write(repo.path().join(API_SECRET_FILE), "file-t212-secret\n").expect("write");
    let loaded = Trading212Credentials::discover(|_| None, None, Some(repo.path()))
        .expect("the named secret files are a source");
    assert_eq!(
        loaded.basic_auth(),
        format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("file-t212-key:file-t212-secret")
        )
    );
    assert!(!format!("{loaded:?}").contains("file-t212-secret"));
    assert!(!loaded.to_string().contains("file-t212-key"));

    std::fs::write(repo.path().join(BITVAVO_KEY_FILE), "file-bv-key\n").expect("write");
    std::fs::write(repo.path().join(BITVAVO_SECRET_FILE), "file-bv-secret\n").expect("write");
    let bitvavo = BitvavoCredentials::discover(|_| None, None, Some(repo.path()))
        .expect("the named secret files are a source");
    assert_eq!(bitvavo.api_key(), "file-bv-key");
    assert!(
        !format!("{bitvavo:?}").contains("file-bv-secret"),
        "{bitvavo:?}"
    );
}

#[test]
fn prop_no_dotenv_reader_exists_in_the_shipped_crate() {
    // The guarantee is structural: no shipped code opens a `.env`, and no dotenv reader
    // is anywhere in the dependency graph.
    for (name, source) in broker_sources() {
        for line in production_code(&source).lines() {
            for literal in string_literals(line) {
                assert!(
                    !literal.contains(".env"),
                    "{name} opens {literal:?}; a repository .env is never a credential \
                     source, and a real key must not be found there"
                );
            }
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest
        .parent()
        .and_then(Path::parent)
        .expect("the workspace root");
    for cargo_toml in [
        manifest.join("Cargo.toml"),
        workspace.join("Cargo.toml"),
        workspace.join("crates/cli/Cargo.toml"),
    ] {
        let text = std::fs::read_to_string(&cargo_toml).expect("a manifest");
        assert!(
            !text.to_ascii_lowercase().contains("dotenv"),
            "{} pulls in a dotenv reader",
            cargo_toml.display()
        );
    }
    let lock = std::fs::read_to_string(workspace.join("Cargo.lock")).expect("Cargo.lock is pinned");
    assert!(
        !lock.contains("name = \"dotenv"),
        "a dotenv crate sits in the dependency graph"
    );
    // And no shipped code reads a `.env` path at all.
    let opens: Vec<String> = workspace_sources()
        .into_iter()
        .filter_map(|(path, source)| {
            let hits = production_code(&source)
                .lines()
                .flat_map(|line| string_literals(line).into_iter())
                .filter(|literal| literal.contains(".env"))
                .collect::<Vec<_>>();
            (!hits.is_empty()).then(|| format!("{path}: {hits:?}"))
        })
        .collect();
    assert!(
        opens.is_empty(),
        "shipped code opens a .env file: {opens:?}"
    );
}

// -------------------------------------------------------------------------------------
// Clause 4 · reconcile_orders classifies every transition, whatever the ordering
// -------------------------------------------------------------------------------------

/// One transition, with the bucket the report must put it in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bucket {
    Fill,
    Partial,
    Status,
    Unknown,
    Missing,
}

impl Bucket {
    fn extract(self, report: &ReconciliationReport) -> &[OrderDrift] {
        match self {
            Bucket::Fill => &report.new_fills,
            Bucket::Partial => &report.partial_fills,
            Bucket::Status => &report.status_drift,
            Bucket::Unknown => &report.unknown_remote_orders,
            Bucket::Missing => &report.missing_remote_orders,
        }
    }

    fn ids(self, report: &ReconciliationReport) -> Vec<String> {
        self.extract(report)
            .iter()
            .map(|drift| drift.order_id.clone())
            .collect()
    }
}

const REMOTE_BUCKETS: [Bucket; 4] = [
    Bucket::Fill,
    Bucket::Partial,
    Bucket::Status,
    Bucket::Unknown,
];

/// One order per transition kind, plus a clean pair, a settled local order that must
/// not be reported missing, and a pair that only shares a client order id.
fn fixture() -> (Vec<OrderStatus>, Vec<OrderStatus>) {
    let local = vec![
        order("o-fill", OrderState::Pending, 0.0, Some("cl-1")),
        order("o-partial", OrderState::PartiallyFilled, 1.0, None),
        order("o-status", OrderState::Pending, 2.0, Some("cl-3")),
        order("o-clean", OrderState::Pending, 0.0, Some("cl-4")),
        order("o-missing", OrderState::Pending, 0.0, None),
        order("o-settled", OrderState::Cancelled, 0.0, None),
        order("o-byclient", OrderState::PartiallyFilled, 1.0, Some("cl-7")),
    ];
    let remote = vec![
        order("o-fill", OrderState::Filled, 4.0, Some("cl-1")),
        order("o-partial", OrderState::PartiallyFilled, 2.0, None),
        order("o-status", OrderState::Cancelled, 2.0, Some("cl-3")),
        order("o-clean", OrderState::Pending, 0.0, Some("cl-4")),
        order("o-unknown", OrderState::Filled, 3.0, Some("cl-9")),
        order("broker-77", OrderState::Filled, 4.0, Some("cl-7")),
    ];
    (local, remote)
}

fn ids_in(order_ids: &[&str]) -> Vec<String> {
    order_ids.iter().map(|id| (*id).to_string()).collect()
}

#[test]
fn prop_reconcile_orders_classifies_every_transition() {
    let (local, remote) = fixture();
    let report = reconcile_orders(&local, &remote);

    assert_eq!(
        Bucket::Fill.ids(&report),
        ids_in(&["broker-77", "o-fill"]),
        "full fills, including the order matched only by client order id"
    );
    assert_eq!(Bucket::Partial.ids(&report), ids_in(&["o-partial"]));
    assert_eq!(Bucket::Status.ids(&report), ids_in(&["o-status"]));
    assert_eq!(
        Bucket::Unknown.ids(&report),
        ids_in(&["o-unknown"]),
        "a broker order with no local record"
    );
    assert_eq!(
        Bucket::Missing.ids(&report),
        ids_in(&["o-missing"]),
        "settled local orders are not missing"
    );
    assert_eq!(report.drift_count(), 6);
    assert!(!report.is_consistent());

    // Every drift carries both sides of the comparison, so the operator can act on it.
    let fill = &report.new_fills[1];
    assert_eq!(fill.order_id, "o-fill");
    assert_eq!(fill.local_state, Some(OrderState::Pending));
    assert_eq!(fill.remote_state, Some(OrderState::Filled));
    assert_eq!(
        (fill.local_filled_quantity, fill.remote_filled_quantity),
        (0.0, 4.0)
    );
    assert_eq!(fill.symbol, "VWCEd_EQ");
    assert_eq!(fill.detail, "broker reports more filled quantity");
    assert_eq!(
        report.new_fills[0].order_id, "broker-77",
        "the drift is reported under the id the broker uses"
    );
    assert_eq!(report.new_fills[0].local_filled_quantity, 1.0);

    let partial = &report.partial_fills[0];
    assert_eq!(
        (
            partial.local_filled_quantity,
            partial.remote_filled_quantity
        ),
        (1.0, 2.0)
    );
    assert_eq!(partial.remote_state, Some(OrderState::PartiallyFilled));
    assert_eq!(partial.local_state, Some(OrderState::PartiallyFilled));

    let drift = &report.status_drift[0];
    assert_eq!(drift.detail, "lifecycle state differs");
    assert_eq!(
        (drift.local_state, drift.remote_state),
        (Some(OrderState::Pending), Some(OrderState::Cancelled))
    );
    assert_eq!(
        (drift.local_filled_quantity, drift.remote_filled_quantity),
        (2.0, 2.0),
        "the state moved with no quantity change"
    );

    let unknown = &report.unknown_remote_orders[0];
    assert_eq!(unknown.local_state, None);
    assert_eq!(unknown.remote_state, Some(OrderState::Filled));
    assert_eq!(
        (
            unknown.local_filled_quantity,
            unknown.remote_filled_quantity
        ),
        (0.0, 3.0)
    );
    assert_eq!(unknown.detail, "no local record for this broker order");

    let missing = &report.missing_remote_orders[0];
    assert_eq!(missing.remote_state, None);
    assert_eq!(missing.local_state, Some(OrderState::Pending));
    assert_eq!(missing.remote_filled_quantity, 0.0);
    assert_eq!(
        missing.detail,
        "working order is absent from the broker response"
    );
}

#[test]
fn prop_reconcile_orders_is_invariant_under_input_ordering() {
    // Exhaustive over a 4x4 book that still touches fills, partial fills, status
    // drift, unknown remote orders and a missing working order: all 4! x 4! pairs.
    let small_local = vec![
        order("a", OrderState::Pending, 0.0, None),
        order("b", OrderState::PartiallyFilled, 1.0, None),
        order("c", OrderState::Pending, 2.0, None),
        order("d", OrderState::Pending, 0.0, None),
    ];
    let small_remote = vec![
        order("a", OrderState::Filled, 4.0, None),
        order("b", OrderState::PartiallyFilled, 2.0, None),
        order("c", OrderState::Cancelled, 2.0, None),
        order("z", OrderState::Pending, 0.0, None),
    ];
    let small = reconcile_orders(&small_local, &small_remote);
    assert_eq!(
        (
            small.new_fills.len(),
            small.partial_fills.len(),
            small.status_drift.len(),
            small.unknown_remote_orders.len(),
            small.missing_remote_orders.len()
        ),
        (1, 1, 1, 1, 1),
        "the sweep book must exercise all five buckets: {small:?}"
    );
    let mut pairs = 0usize;
    for left in permutations(&small_local) {
        for right in permutations(&small_remote) {
            assert_eq!(
                reconcile_orders(&left, &right),
                small,
                "ordering changed the report"
            );
            pairs += 1;
        }
    }
    assert_eq!(pairs, 576, "4! x 4! pairs");

    // The seven-order fixture, swept with seeded shuffles of both sides at once.
    let (local, remote) = fixture();
    let canonical = reconcile_orders(&local, &remote);
    let mut rng = Rng::new(0x5eed_2026_1208);
    for round in 0..500 {
        let left = shuffled(&mut rng, &local);
        let right = shuffled(&mut rng, &remote);
        assert_eq!(
            reconcile_orders(&left, &right),
            canonical,
            "shuffle {round} changed the report"
        );
    }

    // Reversing a book, an explicit case the shuffles only reach by chance.
    let reversed: Vec<OrderStatus> = local.iter().rev().cloned().collect();
    assert_eq!(reconcile_orders(&reversed, &remote), canonical);

    // Both books against nothing, and nothing against both.
    let empty: Vec<OrderStatus> = Vec::new();
    let alone = reconcile_orders(&empty, &remote);
    assert_eq!(alone.unknown_remote_orders.len(), remote.len());
    assert!(alone.new_fills.is_empty() && alone.partial_fills.is_empty());
    assert!(alone.missing_remote_orders.is_empty());
    let with_no_answer = reconcile_orders(&local, &empty);
    assert_eq!(
        Bucket::Missing.ids(&with_no_answer),
        ids_in(&[
            "o-byclient",
            "o-clean",
            "o-fill",
            "o-missing",
            "o-partial",
            "o-status",
        ]),
        "every working order is missing; the cancelled one is not"
    );
    assert_eq!(with_no_answer.drift_count(), 6);
    assert!(!with_no_answer.is_consistent());
    assert_eq!(
        reconcile_orders(&empty, &empty),
        ReconciliationReport::default()
    );
}

/// The transition table, stated in the property's own vocabulary.
fn classify(local: &OrderStatus, remote: &OrderStatus) -> Option<Bucket> {
    if remote.filled_quantity > local.filled_quantity {
        Some(if remote.state == OrderState::Filled {
            Bucket::Fill
        } else {
            Bucket::Partial
        })
    } else if remote.state == OrderState::PartiallyFilled {
        Some(Bucket::Partial)
    } else if remote.state != local.state {
        Some(Bucket::Status)
    } else {
        None
    }
}

fn shares_client_order_id(local: &OrderStatus, remote: &OrderStatus) -> bool {
    match (
        local.client_order_id.as_deref(),
        remote.client_order_id.as_deref(),
    ) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// The local record the broker's row refers to: broker id first, client order id as
/// the fallback, exactly as the property requires of a match.
fn counterpart(local: &[OrderStatus], remote: &OrderStatus) -> Option<OrderStatus> {
    local
        .iter()
        .find(|candidate| candidate.order_id == remote.order_id)
        .or_else(|| {
            local
                .iter()
                .find(|candidate| shares_client_order_id(candidate, remote))
        })
        .cloned()
}

#[test]
fn prop_reconcile_orders_matches_its_transition_table_on_arbitrary_books() {
    let mut rng = Rng::new(0x1dea_1234_5678_9abc);
    for case in 0..500 {
        let (local, remote) = generate_books(&mut rng);
        let report = reconcile_orders(&local, &remote);

        // Every remote row: classified by the table, or silent when the books agree.
        for remote_order in &remote {
            let expected = match counterpart(&local, remote_order) {
                None => Some(Bucket::Unknown),
                Some(local_order) => classify(&local_order, remote_order),
            };
            let listed: Vec<Bucket> = REMOTE_BUCKETS
                .into_iter()
                .filter(|bucket| bucket.ids(&report).contains(&remote_order.order_id))
                .collect();
            assert_eq!(
                listed,
                expected.into_iter().collect::<Vec<_>>(),
                "case {case}: {} on {} should be classified {expected:?}, report {report:?}",
                remote_order.order_id,
                remote_order.state
            );
        }

        // Every local row: a working order the broker does not know is reported, and a
        // settled one never is.
        let missing = Bucket::Missing.ids(&report);
        for local_order in &local {
            let known = remote
                .iter()
                .any(|remote_order| remote_order.order_id == local_order.order_id)
                || remote.iter().any(|remote_order| {
                    counterpart(&local, remote_order)
                        .is_some_and(|matched| matched.order_id == local_order.order_id)
                });
            if local_order.state.is_terminal() {
                assert!(
                    !missing.contains(&local_order.order_id),
                    "case {case}: settled {} is not a missing working order",
                    local_order.order_id
                );
            } else if !known {
                assert!(
                    missing.contains(&local_order.order_id),
                    "case {case}: working {} vanished from the report: {report:?}",
                    local_order.order_id
                );
            } else {
                assert!(
                    !missing.contains(&local_order.order_id),
                    "case {case}: matched {} reported as missing",
                    local_order.order_id
                );
            }
        }

        // A pure function of the books: reproducible, and indifferent to ordering.
        assert_eq!(report, reconcile_orders(&local, &remote), "case {case}");
        let left = shuffled(&mut rng, &local);
        let right = shuffled(&mut rng, &remote);
        assert_eq!(
            reconcile_orders(&left, &right),
            report,
            "case {case}: ordering changed the report\nlocal {local:?}\nremote {remote:?}"
        );
    }
}

#[test]
fn prop_reconcile_orders_buckets_are_sorted_unique_disjoint_and_exact() {
    let mut rng = Rng::new(0b1010_1100_0111);
    let mut details: BTreeSet<String> = BTreeSet::new();
    for case in 0..400 {
        let (local, remote) = generate_books(&mut rng);
        let report = reconcile_orders(&local, &remote);
        let mut all: BTreeSet<&str> = BTreeSet::new();

        for bucket in [
            Bucket::Fill,
            Bucket::Partial,
            Bucket::Status,
            Bucket::Unknown,
            Bucket::Missing,
        ] {
            let entries = bucket.extract(&report);
            let ids: Vec<&str> = entries
                .iter()
                .map(|drift| drift.order_id.as_str())
                .collect();
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            assert_eq!(ids, sorted, "case {case}: {bucket:?} is not ordered by id");
            assert_eq!(
                BTreeSet::<_>::from_iter(ids.iter().copied()).len(),
                ids.len(),
                "case {case}: {bucket:?} repeats an order"
            );
            for drift in entries {
                assert!(!drift.detail.is_empty(), "{drift:?}");
                assert!(!drift.symbol.is_empty(), "{drift:?}");
                assert!(
                    !drift.order_id.is_empty(),
                    "case {case}: a drift without an id: {drift:?}"
                );
                assert!(
                    local
                        .iter()
                        .chain(remote.iter())
                        .any(|candidate| candidate.order_id == drift.order_id),
                    "case {case}: invented drift {drift:?}"
                );
                assert!(
                    drift.local_filled_quantity <= 4.0 && drift.remote_filled_quantity <= 4.0,
                    "{drift:?}"
                );
                details.insert(drift.detail.clone());
            }
            for id in ids {
                assert!(all.insert(id), "case {case}: {id} landed in two buckets");
            }
        }

        // Bucket shape, so a misclassification cannot hide behind a total count.
        for fill in &report.new_fills {
            assert_eq!(fill.remote_state, Some(OrderState::Filled));
            assert!(fill.local_filled_quantity < fill.remote_filled_quantity);
            assert!(fill.local_state.is_some());
        }
        for partial in &report.partial_fills {
            assert!(
                partial.local_filled_quantity < partial.remote_filled_quantity
                    || partial.remote_state == Some(OrderState::PartiallyFilled),
                "{partial:?}"
            );
            assert_ne!(partial.remote_state, Some(OrderState::Filled));
        }
        for drift in &report.status_drift {
            let (Some(local_state), Some(remote_state)) = (drift.local_state, drift.remote_state)
            else {
                panic!("status drift needs both sides: {drift:?}");
            };
            assert_ne!(local_state, remote_state);
            assert_ne!(remote_state, OrderState::PartiallyFilled);
            assert!(drift.local_filled_quantity >= drift.remote_filled_quantity);
        }
        for unknown in &report.unknown_remote_orders {
            assert_eq!(unknown.local_state, None);
            assert!(unknown.remote_state.is_some());
            assert_eq!(unknown.local_filled_quantity, 0.0);
        }
        for missing in &report.missing_remote_orders {
            assert_eq!(missing.remote_state, None);
            assert_eq!(missing.remote_filled_quantity, 0.0);
            assert!(missing
                .local_state
                .is_some_and(|state| !state.is_terminal()));
        }

        assert_eq!(
            report.is_consistent(),
            report.drift_count() == 0,
            "case {case}"
        );
        assert_eq!(
            report.drift_count(),
            report.new_fills.len()
                + report.partial_fills.len()
                + report.status_drift.len()
                + report.unknown_remote_orders.len()
                + report.missing_remote_orders.len()
        );
    }
    assert!(
        details.len() >= 5,
        "the sweep should reach every detail string, saw {details:?}"
    );
}

#[test]
fn prop_identical_books_reconcile_cleanly_in_any_order() {
    let mut rng = Rng::new(0x0fdd_9e7c_1234);
    let states = [
        OrderState::Pending,
        OrderState::Filled,
        OrderState::Cancelled,
        OrderState::Rejected,
    ];
    for case in 0..200 {
        let book: Vec<OrderStatus> = (0..6)
            .map(|index| {
                order(
                    &format!("o-{index}"),
                    states[rng.below(states.len())],
                    if index % 2 == 0 { 0.0 } else { 4.0 },
                    Some(&format!("cl-{index}")),
                )
            })
            .collect();
        let left = shuffled(&mut rng, &book);
        let right = shuffled(&mut rng, &book);
        let report = reconcile_orders(&left, &right);
        assert!(
            report.is_consistent(),
            "case {case}: one book in two orders reported {report:?}"
        );
        assert_eq!(report, ReconciliationReport::default());
    }
}

#[test]
fn prop_a_remote_partial_fill_is_reported_even_when_the_local_book_agrees() {
    // Pinned asymmetry, the one case where two equal books do not reconcile clean: a
    // partially filled order is always surfaced, so a fill the journal already holds
    // cannot go quietly unattended. The report is stable and the detail says so.
    let local = vec![order("o-1", OrderState::PartiallyFilled, 1.5, Some("cl-1"))];
    let remote = vec![order("o-1", OrderState::PartiallyFilled, 1.5, Some("cl-1"))];
    let report = reconcile_orders(&local, &remote);
    assert_eq!(report.partial_fills.len(), 1, "{report:?}");
    assert_eq!(report.drift_count(), 1);
    assert!(!report.is_consistent());
    assert_eq!(
        report.partial_fills[0].detail,
        "broker reports a partial fill we do not have"
    );
    assert_eq!(
        report.partial_fills[0].local_filled_quantity,
        report.partial_fills[0].remote_filled_quantity
    );
    assert_eq!(report, reconcile_orders(&local, &remote));
    // A remote partial fill that the local book has not seen at all is the same bucket
    // with the quantity difference recorded.
    let behind = vec![order("o-1", OrderState::Pending, 0.0, Some("cl-1"))];
    let report = reconcile_orders(&behind, &remote);
    assert_eq!(report.partial_fills.len(), 1);
    assert_eq!(
        report.partial_fills[0].local_state,
        Some(OrderState::Pending)
    );
    assert!(report.new_fills.is_empty() && report.status_drift.is_empty());
}

#[test]
fn prop_reconcile_orders_matches_on_client_order_id_whatever_the_input_order() {
    // The broker renamed the order: the client order id is the fallback key, and it has
    // to work wherever the two rows sit in their lists.
    let local = vec![
        order("local-1", OrderState::Pending, 0.0, Some("cid-a")),
        order("local-2", OrderState::Filled, 2.0, Some("cid-b")),
        order("local-3", OrderState::PartiallyFilled, 1.0, Some("cid-c")),
    ];
    let remote = vec![
        order("broker-3", OrderState::PartiallyFilled, 1.0, Some("cid-c")),
        order("broker-1", OrderState::Filled, 4.0, Some("cid-a")),
        order("broker-2", OrderState::Filled, 2.0, Some("cid-b")),
    ];
    let canonical = reconcile_orders(&local, &remote);
    assert!(canonical.unknown_remote_orders.is_empty(), "{canonical:?}");
    assert_eq!(Bucket::Fill.ids(&canonical), ids_in(&["broker-1"]));
    assert_eq!(
        Bucket::Partial.ids(&canonical),
        ids_in(&["broker-3"]),
        "a matching partial fill is still surfaced"
    );
    assert!(canonical.status_drift.is_empty(), "{canonical:?}");
    assert!(
        canonical.missing_remote_orders.is_empty(),
        "every local order was recognised through its client id"
    );

    let mut rng = Rng::new(0xc11e_0000_0001);
    for _ in 0..200 {
        let left = shuffled(&mut rng, &local);
        let right = shuffled(&mut rng, &remote);
        assert_eq!(reconcile_orders(&left, &right), canonical);
    }
}

#[test]
fn prop_an_order_id_match_wins_over_a_shared_client_order_id() {
    // Two local rows, one broker row. The row whose *id* the broker repeats reconciles;
    // the other shares its client id and is reported missing, which is the honest
    // answer and does not depend on ordering.
    let local = vec![
        order("o-9", OrderState::Pending, 0.0, Some("cl-1")),
        order("o-1", OrderState::Pending, 0.0, Some("cl-1")),
    ];
    let remote = vec![order("o-1", OrderState::Filled, 4.0, Some("cl-1"))];
    let expected = ReconciliationReport {
        new_fills: vec![OrderDrift {
            order_id: "o-1".to_string(),
            symbol: "VWCEd_EQ".to_string(),
            local_state: Some(OrderState::Pending),
            remote_state: Some(OrderState::Filled),
            local_filled_quantity: 0.0,
            remote_filled_quantity: 4.0,
            detail: "broker reports more filled quantity".to_string(),
        }],
        partial_fills: Vec::new(),
        status_drift: Vec::new(),
        unknown_remote_orders: Vec::new(),
        missing_remote_orders: vec![OrderDrift {
            order_id: "o-9".to_string(),
            symbol: "VWCEd_EQ".to_string(),
            local_state: Some(OrderState::Pending),
            remote_state: None,
            local_filled_quantity: 0.0,
            remote_filled_quantity: 0.0,
            detail: "working order is absent from the broker response".to_string(),
        }],
    };
    let mut rng = Rng::new(0x71d5_0000_0000);
    for _ in 0..40 {
        let left = shuffled(&mut rng, &local);
        let right = shuffled(&mut rng, &remote);
        assert_eq!(reconcile_orders(&left, &right), expected);
    }
}

#[test]
fn prop_reconcile_orders_is_complete_over_the_whole_state_space() {
    // Exhaustive over one local row against one remote row: five lifecycle states on
    // each side, three fill levels on each. Every combination lands in exactly one
    // bucket, the one the transition table names.
    let states = [
        OrderState::Pending,
        OrderState::PartiallyFilled,
        OrderState::Filled,
        OrderState::Cancelled,
        OrderState::Rejected,
    ];
    let levels = [0.0, 2.0, 4.0];
    let mut combinations = 0usize;
    for local_state in states {
        for remote_state in states {
            for local_filled in levels {
                for remote_filled in levels {
                    let local = vec![order("o-1", local_state, local_filled, Some("cl-1"))];
                    let remote = vec![order("o-1", remote_state, remote_filled, Some("cl-1"))];
                    let report = reconcile_orders(&local, &remote);
                    let expected = classify(&local[0], &remote[0]);
                    let listed: Vec<Bucket> = REMOTE_BUCKETS
                        .into_iter()
                        .filter(|bucket| bucket.ids(&report).contains(&"o-1".to_string()))
                        .collect();
                    assert_eq!(
                        listed,
                        expected.into_iter().collect::<Vec<_>>(),
                        "local {local_state}/{local_filled} against remote \
                         {remote_state}/{remote_filled} gave {report:?}"
                    );
                    assert!(
                        report.missing_remote_orders.is_empty(),
                        "a matched order is never missing: {report:?}"
                    );
                    assert!(
                        report.unknown_remote_orders.is_empty(),
                        "a matched order is never unknown: {report:?}"
                    );
                    combinations += 1;
                }
            }
        }
    }
    assert_eq!(combinations, 5 * 5 * 3 * 3);
}

/// Deterministic books: ids unique per side, client order ids unique per slot, so each
/// remote row refers to at most one local row and the transition table is the whole
/// story.
fn generate_books(rng: &mut Rng) -> (Vec<OrderStatus>, Vec<OrderStatus>) {
    let states = [
        OrderState::Pending,
        OrderState::PartiallyFilled,
        OrderState::Filled,
        OrderState::Cancelled,
        OrderState::Rejected,
    ];
    let levels = [0.0, 1.0, 2.0, 4.0];
    let mut local = Vec::new();
    let mut remote = Vec::new();
    for slot in 0..6usize {
        let state = states[rng.below(states.len())];
        let filled = levels[rng.below(levels.len())];
        let client = (slot % 4 != 3).then(|| format!("cl-{slot}"));
        if rng.below(10) < 7 {
            local.push(order(
                &format!("o-{slot}"),
                state,
                filled,
                client.as_deref(),
            ));
        }
        if rng.below(10) >= 7 {
            continue;
        }
        let (remote_state, remote_filled) = if rng.below(10) < 5 {
            (state, filled)
        } else {
            (
                states[rng.below(states.len())],
                levels[rng.below(levels.len())],
            )
        };
        // Half the remote rows keep the broker id, half arrive under a new one while
        // holding the client order id, so both match paths are swept.
        let order_id = if slot % 2 == 0 {
            format!("o-{slot}")
        } else {
            format!("b-{slot}")
        };
        remote.push(order(
            &order_id,
            remote_state,
            remote_filled,
            client.as_deref(),
        ));
    }
    (local, remote)
}

/// Every ordering of `items`, produced by swaps so the sequence is deterministic.
fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    let mut buffer = items.to_vec();
    collect_permutations(&mut buffer, 0, &mut out);
    out
}

fn collect_permutations<T: Clone>(buffer: &mut Vec<T>, depth: usize, out: &mut Vec<Vec<T>>) {
    if depth == buffer.len() {
        out.push(buffer.clone());
        return;
    }
    for index in depth..buffer.len() {
        buffer.swap(depth, index);
        collect_permutations(buffer, depth + 1, out);
        buffer.swap(depth, index);
    }
}

/// A small deterministic generator, so a failing shuffle is always reproducible.
struct Rng(usize);

impl Rng {
    fn new(seed: usize) -> Self {
        Self(seed.wrapping_mul(2_654_435_761).wrapping_add(1))
    }

    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            self.next() % bound
        }
    }
}

fn shuffled(rng: &mut Rng, items: &[OrderStatus]) -> Vec<OrderStatus> {
    let mut out = items.to_vec();
    for index in 1..out.len() {
        let swap = rng.below(index + 1);
        out.swap(index, swap);
    }
    out
}
