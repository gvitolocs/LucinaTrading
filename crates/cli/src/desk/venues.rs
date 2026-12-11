//! The venues the desk can read and — only when the owner authorized live — trade.
//!
//! A venue's mode is decided once, at start-up, from things that all have to agree:
//! the policy's `live_authorized`, the risk engine's own verdict on LIVE, and, for
//! Bitvavo, the integer operator id the policy names. Credentials alone buy
//! `paper`: reads work, proposals can be made, and an approval answers `409`
//! because there is no live endpoint to send to.
//!
//! Nothing here formats a key, a secret or a signature into anything. The clients
//! redact their own credentials, and the notes written below name only what the
//! operator can act on.

use std::path::Path;

use anyhow::{anyhow, Result};
use serde::Serialize;
use serde_json::{json, Value};

use lucina_trading_broker::{
    BitvavoClient, BitvavoCredentials, Broker, BrokerError, LiveAuthorization, Trading212Client,
    Trading212Credentials,
};
use lucina_trading_core::{CapitalPolicy, OrderRequest, OrderStatus, Position};

/// The crypto venue, named in the watchlist and in the API.
pub const BITVAVO: &str = "bitvavo";
/// The equity venue, named in the watchlist and in the API.
pub const T212: &str = "t212";

/// What a venue is allowed to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum VenueMode {
    /// The policy authorized live, the risk engine agrees, and Bitvavo's operator
    /// id is named. Orders may be placed, and only on the confirm route.
    Live,
    /// Credentials exist. Reads work and proposals can be made; an approval is
    /// refused, because nothing here can send an order.
    Paper,
    /// No credentials, so nothing is read and nothing is proposed.
    Off,
}

impl VenueMode {
    pub fn as_str(self) -> &'static str {
        match self {
            VenueMode::Live => "live",
            VenueMode::Paper => "paper",
            VenueMode::Off => "off",
        }
    }
}

/// One cash row: what the account can spend and what working orders tied it up.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CashRow {
    pub currency: String,
    pub available: f64,
    #[serde(rename = "inOrder")]
    pub in_order: f64,
}

/// A venue the desk holds a client for, or knows it cannot hold one for.
pub struct Venue {
    pub name: &'static str,
    pub mode: VenueMode,
    /// Why the venue is not live, in words the operator can act on.
    pub note: Option<String>,
    client: Option<Client>,
}

/// The two adapters, behind one door so no route has to match on venue names.
enum Client {
    Bitvavo(BitvavoClient),
    T212(Trading212Client),
}

impl Venue {
    pub fn is_live(&self) -> bool {
        self.mode == VenueMode::Live && self.client.is_some()
    }

    /// What the account holds in cash, or the reason it could not be read.
    pub async fn cash(&self) -> std::result::Result<Vec<CashRow>, String> {
        match &self.client {
            Some(Client::Bitvavo(client)) => Ok(client
                .balances()
                .await
                .map_err(|error| error.to_string())?
                .iter()
                .filter_map(cash_row)
                .collect()),
            Some(Client::T212(client)) => {
                let summary = client
                    .account_summary()
                    .await
                    .map_err(|error| error.to_string())?;
                Ok(vec![CashRow {
                    currency: summary.currency.clone(),
                    available: summary.available_cash_to_trade,
                    in_order: (summary.cash - summary.available_cash_to_trade).max(0.0),
                }])
            }
            None => Ok(Vec::new()),
        }
    }

    /// What the account holds in instruments.
    pub async fn positions(&self) -> std::result::Result<Vec<Position>, String> {
        match &self.client {
            Some(Client::Bitvavo(client)) => client.positions().await.map_err(|e| e.to_string()),
            Some(Client::T212(client)) => client.positions().await.map_err(|e| e.to_string()),
            None => Ok(Vec::new()),
        }
    }

    /// Orders the venue may still fill.
    pub async fn open_orders(&self) -> std::result::Result<Vec<OrderStatus>, String> {
        match &self.client {
            Some(Client::Bitvavo(client)) => client.open_orders().await.map_err(|e| e.to_string()),
            Some(Client::T212(client)) => client.open_orders().await.map_err(|e| e.to_string()),
            None => Ok(Vec::new()),
        }
    }

    /// The most recent price this venue reports for one instrument, or nothing.
    ///
    /// A risk decision is taken at a price the venue itself gave when it can give
    /// one; the archive is the fallback, and the caller records which was used.
    pub async fn last_price(&self, symbol: &str) -> Option<f64> {
        match &self.client {
            Some(Client::Bitvavo(client)) => client
                .ticker_book(symbol)
                .await
                .ok()
                .map(|quote| quote.mid())
                .filter(|price| price.is_finite() && *price > 0.0),
            Some(Client::T212(client)) => client
                .positions()
                .await
                .ok()?
                .into_iter()
                .find(|position| position.symbol.eq_ignore_ascii_case(symbol))
                .and_then(|position| position.current_price)
                .filter(|price| price.is_finite() && *price > 0.0),
            None => None,
        }
    }

    /// Submit an order. The only caller is the confirm route, and it calls this once.
    pub async fn place(
        &self,
        request: &OrderRequest,
    ) -> std::result::Result<OrderStatus, BrokerError> {
        match &self.client {
            Some(Client::Bitvavo(client)) => client.place_order(request).await,
            Some(Client::T212(client)) => client.place_order(request).await,
            None => Err(BrokerError::Refused(format!(
                "{} is off: there is no venue to place on",
                self.name
            ))),
        }
    }

    /// Pull one working order and report what the venue now says about it.
    pub async fn cancel(&self, order_id: &str) -> Result<OrderStatus> {
        match &self.client {
            Some(Client::Bitvavo(client)) => {
                client.cancel_order(order_id).await?;
                Ok(client.get_order(order_id).await?)
            }
            Some(Client::T212(client)) => {
                client.cancel_order(order_id).await?;
                Ok(client.get_order(order_id).await?)
            }
            None => Err(anyhow!(
                "{} is off: there is no venue to cancel on",
                self.name
            )),
        }
    }

    /// The venue as the overview answers it. Every read is attempted once, so a
    /// venue that is down still answers with what it could read and why not.
    pub async fn overview(&self) -> Value {
        let cash = self.cash().await;
        let positions = self.positions().await;
        let open_orders = self.open_orders().await;
        let error = cash
            .as_ref()
            .err()
            .or(positions.as_ref().err())
            .or(open_orders.as_ref().err())
            .cloned();
        json!({
            "venue": self.name,
            "mode": self.mode,
            "cash": cash.unwrap_or_default(),
            "positions": positions.unwrap_or_default().iter().map(position_row).collect::<Vec<Value>>(),
            "openOrders": open_orders.unwrap_or_default(),
            "error": error,
        })
    }
}

/// Every venue the desk knows about, in the order the report lists them.
pub struct Venues {
    venues: Vec<Venue>,
}

impl Venues {
    pub fn all(&self) -> &[Venue] {
        &self.venues
    }

    pub fn get(&self, name: &str) -> Option<&Venue> {
        self.venues
            .iter()
            .find(|venue| venue.name.eq_ignore_ascii_case(name))
    }
}

/// The venue an API path named, or the refusal.
pub fn named<'a>(venues: &'a Venues, name: &str) -> Result<&'a Venue> {
    venues
        .get(name)
        .ok_or_else(|| anyhow!("'{name}' is not a venue; the desk holds bitvavo and t212"))
}

/// Decide every venue's mode and build the client that mode allows.
///
/// `authorization` is the sealed proof the risk engine minted, or `None` when the
/// policy is not written for real money. `operator_id` is what Bitvavo demands on
/// every order; without one a live Bitvavo client would refuse every placement
/// locally, so the venue is reported as paper rather than live-and-useless.
pub fn build(
    policy: &CapitalPolicy,
    authorization: Option<LiveAuthorization>,
    operator_id: Option<i64>,
    secrets_dir: Option<&Path>,
) -> Result<Venues> {
    assemble(policy, authorization, operator_id, secrets_dir, None)
}

/// The same venues, with each client pointed at a host a test chose instead of the
/// one the adapter ships with. A test can therefore count the orders the desk
/// would send without sending any to a venue.
#[cfg(test)]
pub fn build_mocked(
    policy: &CapitalPolicy,
    authorization: Option<LiveAuthorization>,
    operator_id: Option<i64>,
    secrets_dir: Option<&Path>,
    endpoints: (&str, &str),
) -> Result<Venues> {
    assemble(
        policy,
        authorization,
        operator_id,
        secrets_dir,
        Some(endpoints),
    )
}

/// One client, aimed at a test's mock server when the caller named one. On the
/// shipped path `endpoints` is always `None`, so this hands the client back as it
/// was built.
fn retarget(client: Client, endpoints: Option<(&str, &str)>) -> Client {
    match (client, endpoints) {
        (Client::Bitvavo(client), Some((bitvavo, _))) => {
            Client::Bitvavo(client.with_base_url(bitvavo))
        }
        (Client::T212(client), Some((_, t212))) => Client::T212(client.with_base_url(t212)),
        (client, None) => client,
    }
}

/// Decide every venue's mode and build the client that mode allows. `endpoints` is
/// `None` on the shipped path; a test passes its own hosts here.
fn assemble(
    policy: &CapitalPolicy,
    authorization: Option<LiveAuthorization>,
    operator_id: Option<i64>,
    secrets_dir: Option<&Path>,
    endpoints: Option<(&str, &str)>,
) -> Result<Venues> {
    let bitvavo_reason = not_live_reason(policy, authorization.is_some())
        .or_else(|| (operator_id.is_none()).then(|| {
            "the policy names no [venues.bitvavo] operator_id, which Bitvavo requires on every order"
                .to_string()
        }));
    let t212_reason = not_live_reason(policy, authorization.is_some());

    let bitvavo = match BitvavoCredentials::load(secrets_dir) {
        Ok(credentials) => {
            let live = bitvavo_reason.is_none();
            let client = if live {
                let proof = authorization.expect("live was decided above");
                let operator = operator_id.expect("an operator id was decided above");
                Some(Client::Bitvavo(
                    BitvavoClient::live(credentials, proof).with_operator_id(operator),
                ))
            } else {
                Some(Client::Bitvavo(BitvavoClient::paper(credentials)))
            }
            .map(|client| retarget(client, endpoints));
            Venue {
                name: BITVAVO,
                mode: if live {
                    VenueMode::Live
                } else {
                    VenueMode::Paper
                },
                note: bitvavo_reason,
                client,
            }
        }
        Err(error) => Venue {
            name: BITVAVO,
            mode: VenueMode::Off,
            note: Some(format!("no Bitvavo credentials: {error}")),
            client: None,
        },
    };

    let t212 = match Trading212Credentials::load(secrets_dir) {
        Ok(credentials) => {
            let live = t212_reason.is_none();
            let client = if live {
                let proof = authorization.expect("live was decided above");
                Some(Client::T212(
                    Trading212Client::live(credentials, proof)
                        .with_account_currency(base_currency(policy)),
                ))
            } else {
                Some(Client::T212(Trading212Client::paper(credentials)))
            }
            .map(|client| retarget(client, endpoints));
            Venue {
                name: T212,
                mode: if live {
                    VenueMode::Live
                } else {
                    VenueMode::Paper
                },
                note: t212_reason,
                client,
            }
        }
        Err(error) => Venue {
            name: T212,
            mode: VenueMode::Off,
            note: Some(format!("no Trading 212 credentials: {error}")),
            client: None,
        },
    };

    Ok(Venues {
        venues: vec![bitvavo, t212],
    })
}

/// Why a venue with working credentials is not live, in the owner's own terms.
fn not_live_reason(policy: &CapitalPolicy, authorized: bool) -> Option<String> {
    if !policy.live_authorized {
        return Some("live_authorized is not set in the policy".to_string());
    }
    if !authorized {
        return Some("the risk engine refuses LIVE for this policy".to_string());
    }
    None
}

fn base_currency(policy: &CapitalPolicy) -> String {
    policy.base_currency().unwrap_or("EUR").to_ascii_uppercase()
}

/// One Bitvavo balance row, in the shape the overview answers.
fn cash_row(row: &Value) -> Option<CashRow> {
    let currency = row
        .get("symbol")
        .or_else(|| row.get("currency"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())?
        .to_ascii_uppercase();
    Some(CashRow {
        currency,
        available: number(row.get("available")),
        in_order: number(row.get("inOrder")),
    })
}

/// Bitvavo quotes amounts as decimal strings; anything unusable is zero held.
fn number(value: Option<&Value>) -> f64 {
    match value {
        Some(Value::String(text)) => text.trim().parse().unwrap_or(0.0),
        Some(other) => other.as_f64().unwrap_or(0.0),
        None => 0.0,
    }
}

fn position_row(position: &Position) -> Value {
    json!({
        "symbol": position.symbol,
        "quantity": position.quantity,
        "avgPrice": position.average_price,
        "lastPrice": position.current_price,
        "valueEur": position.market_value,
        "unrealisedEur": position.unrealised_pnl,
    })
}
