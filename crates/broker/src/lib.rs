//! Broker abstraction plus the implementations the pipeline needs: the
//! deterministic backtest simulator, the Trading 212 demo/live adapter, the Bitvavo
//! v2 adapter and the journal-backed paper venue that trades against live quotes.
//!
//! There is deliberately no withdrawal, transfer or money-movement operation
//! anywhere in this crate. A compromised key can place and cancel equity or crypto
//! orders, nothing else.

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use lucina_trading_core::{
    AccountSummary, ExecutionMode, Fill, OrderRequest, OrderState, OrderStatus, Position,
    RiskEngine,
};

pub mod bitvavo;
pub mod paper_book;
pub mod sim;
pub mod trading212;

pub use bitvavo::{BitvavoClient, BitvavoCredentials, BITVAVO_BASE_URL};
pub use paper_book::{PaperBook, PaperBookState, PaperQuote};
pub use sim::{SimBroker, SimConfig, SimCosts};
pub use trading212::{Trading212Client, Trading212Credentials, LIVE_BASE_URL, PAPER_BASE_URL};

/// Errors raised while talking to a broker.
#[derive(Debug, Error)]
pub enum BrokerError {
    #[error("http transport failed: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("unexpected status {status} from {path}: {body}")]
    Status {
        status: u16,
        path: String,
        body: String,
    },
    #[error("rate limited by the broker, retry after {retry_after_secs}s")]
    RateLimited { retry_after_secs: u64 },
    #[error("cannot decode broker payload: {0}")]
    Decode(String),
    #[error("broker credentials unavailable: {0}")]
    Credentials(String),
    #[error("operation refused: {0}")]
    Refused(String),
    #[error("order {client_order_id} left this process unanswered: it may or may not exist at the broker, so reconcile it from the working orders and never send it again")]
    OrderStateUnknown { client_order_id: String },
}

pub type Result<T> = std::result::Result<T, BrokerError>;

/// The error an order POST whose fate cannot be ruled out must report.
///
/// Only a failure to establish a connection proves the venue never saw the request. Past
/// that point everything else — a timeout, a reset mid-body, a payload that arrives
/// unreadable, even a 5xx — leaves an order that may well exist, and `OrderStateUnknown`
/// is the only honest report: the caller reconciles `client_order_id` against the working
/// orders instead of resending it or treating it as a plain transport failure.
pub(crate) fn order_fate_unknown(client_order_id: &str) -> BrokerError {
    BrokerError::OrderStateUnknown {
        client_order_id: client_order_id.to_string(),
    }
}

/// Anything the pipeline can ask of an execution venue.
///
/// The three methods with a default body are the ones a venue only answers if it
/// really can: a venue that does not place an order type, or does not remember
/// history, says so instead of inventing an answer.
#[async_trait]
pub trait Broker {
    fn mode(&self) -> ExecutionMode;
    async fn account_summary(&self) -> Result<AccountSummary>;
    async fn positions(&self) -> Result<Vec<Position>>;
    async fn open_orders(&self) -> Result<Vec<OrderStatus>>;

    /// Submit any request the type can describe. `place_limit_order` is the
    /// narrower, older door and stays available.
    async fn place_order(&self, req: &OrderRequest) -> Result<OrderStatus> {
        Err(BrokerError::Refused(format!(
            "{} cannot place a {} order",
            self.mode(),
            req.order_type
        )))
    }

    async fn place_limit_order(&self, req: &OrderRequest) -> Result<OrderStatus>;
    async fn cancel_order(&self, order_id: &str) -> Result<()>;
    async fn get_order(&self, order_id: &str) -> Result<OrderStatus>;

    /// Orders the venue remembers, most recent first, capped at `limit`. A
    /// `symbol` narrows the answer to one instrument.
    async fn order_history(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<OrderStatus>> {
        let _ = (symbol, limit);
        Err(BrokerError::Refused(format!(
            "{} reports no order history",
            self.mode()
        )))
    }

    /// Executions the venue reports, most recent first, capped at `limit`.
    async fn trades(&self, symbol: Option<&str>, limit: usize) -> Result<Vec<Fill>> {
        let _ = (symbol, limit);
        Err(BrokerError::Refused(format!(
            "{} reports no trades",
            self.mode()
        )))
    }
}

/// Proof that the owner's policy actually authorizes LIVE trading. Only
/// `RiskEngine::validate_for_mode(Live)` success can mint it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveAuthorization {
    _sealed: (),
}

impl LiveAuthorization {
    /// Mint the token, or explain every reason LIVE is unavailable.
    pub fn from_engine(engine: &RiskEngine) -> std::result::Result<Self, Vec<String>> {
        engine
            .validate_for_mode(ExecutionMode::Live)
            .map(|()| Self { _sealed: () })
    }

    /// The only live endpoint this token unlocks.
    pub fn endpoint(&self) -> &'static str {
        crate::trading212::LIVE_BASE_URL
    }
}

/// A single difference between what we believe and what the broker believes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderDrift {
    pub order_id: String,
    pub symbol: String,
    pub local_state: Option<OrderState>,
    pub remote_state: Option<OrderState>,
    pub local_filled_quantity: f64,
    pub remote_filled_quantity: f64,
    pub detail: String,
}

/// Result of comparing the local journal with the broker's order list.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    /// Orders the broker reports as fully filled that we do not have as filled.
    pub new_fills: Vec<OrderDrift>,
    /// Orders the broker reports as partially filled.
    pub partial_fills: Vec<OrderDrift>,
    /// Orders whose lifecycle state differs without a quantity change.
    pub status_drift: Vec<OrderDrift>,
    /// Broker orders we have no local record of.
    pub unknown_remote_orders: Vec<OrderDrift>,
    /// Local orders the broker no longer reports and never settled.
    pub missing_remote_orders: Vec<OrderDrift>,
}

impl ReconciliationReport {
    pub fn is_consistent(&self) -> bool {
        self.new_fills.is_empty()
            && self.partial_fills.is_empty()
            && self.status_drift.is_empty()
            && self.unknown_remote_orders.is_empty()
            && self.missing_remote_orders.is_empty()
    }

    pub fn drift_count(&self) -> usize {
        self.new_fills.len()
            + self.partial_fills.len()
            + self.status_drift.len()
            + self.unknown_remote_orders.len()
            + self.missing_remote_orders.len()
    }
}

/// Compare local (journal) and remote (broker) views of the working book.
///
/// Orders are matched on the broker id first, then on the client order id, so a
/// response that omits one of the two still reconciles. Output vectors are
/// sorted by order id, making the report deterministic.
pub fn reconcile_orders(local: &[OrderStatus], remote: &[OrderStatus]) -> ReconciliationReport {
    let mut report = ReconciliationReport::default();

    let local_by_id: BTreeMap<&str, &OrderStatus> = local
        .iter()
        .map(|order| (order.order_id.as_str(), order))
        .collect();
    let local_by_client: BTreeMap<&str, &OrderStatus> = local
        .iter()
        .filter_map(|order| order.client_order_id.as_deref().map(|id| (id, order)))
        .collect();

    let mut matched_local: std::collections::HashSet<&str> = std::collections::HashSet::new();

    for remote_order in remote {
        let local_order = local_by_id
            .get(remote_order.order_id.as_str())
            .copied()
            .or_else(|| {
                remote_order
                    .client_order_id
                    .as_deref()
                    .and_then(|id| local_by_client.get(id).copied())
            });

        let Some(local_order) = local_order else {
            report.unknown_remote_orders.push(drift_of(
                None,
                remote_order,
                "no local record for this broker order",
            ));
            continue;
        };
        matched_local.insert(local_order.order_id.as_str());

        let gained_quantity = remote_order.filled_quantity > local_order.filled_quantity;
        if gained_quantity {
            let drift = drift_of(
                Some(local_order),
                remote_order,
                "broker reports more filled quantity",
            );
            if remote_order.state == OrderState::Filled {
                report.new_fills.push(drift);
            } else {
                report.partial_fills.push(drift);
            }
        } else if remote_order.state == OrderState::PartiallyFilled {
            report.partial_fills.push(drift_of(
                Some(local_order),
                remote_order,
                "broker reports a partial fill we do not have",
            ));
        } else if remote_order.state != local_order.state {
            report.status_drift.push(drift_of(
                Some(local_order),
                remote_order,
                "lifecycle state differs",
            ));
        }
    }

    for local_order in local {
        if local_order.state.is_terminal() || matched_local.contains(local_order.order_id.as_str())
        {
            continue;
        }
        report.missing_remote_orders.push(OrderDrift {
            order_id: local_order.order_id.clone(),
            symbol: local_order.symbol.clone(),
            local_state: Some(local_order.state),
            remote_state: None,
            local_filled_quantity: local_order.filled_quantity,
            remote_filled_quantity: 0.0,
            detail: "working order is absent from the broker response".to_string(),
        });
    }

    for bucket in [
        &mut report.new_fills,
        &mut report.partial_fills,
        &mut report.status_drift,
        &mut report.unknown_remote_orders,
        &mut report.missing_remote_orders,
    ] {
        bucket.sort_by(|left, right| left.order_id.cmp(&right.order_id));
        bucket.dedup_by(|left, right| left.order_id == right.order_id);
    }
    report
}

fn drift_of(local: Option<&OrderStatus>, remote: &OrderStatus, detail: &str) -> OrderDrift {
    OrderDrift {
        order_id: remote.order_id.clone(),
        symbol: remote.symbol.clone(),
        local_state: local.map(|order| order.state),
        remote_state: Some(remote.state),
        local_filled_quantity: local.map(|order| order.filled_quantity).unwrap_or(0.0),
        remote_filled_quantity: remote.filled_quantity,
        detail: detail.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, TimeZone, Utc};
    use lucina_trading_core::{CapitalPolicy, OrderType, Side, TimeValidity};

    fn ts() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 1, 15, 10, 0, 0).unwrap()
    }

    fn order(order_id: &str, state: OrderState, filled: f64, client: Option<&str>) -> OrderStatus {
        OrderStatus {
            order_id: order_id.to_string(),
            client_order_id: client.map(str::to_string),
            symbol: "VWCEd_EQ".to_string(),
            side: Side::Buy,
            order_type: OrderType::Limit,
            time_validity: TimeValidity::Day,
            currency: "EUR".to_string(),
            requested_quantity: 4.0,
            filled_quantity: filled,
            limit_price: Some(11.0),
            stop_price: None,
            average_fill_price: None,
            state,
            status_message: None,
            created_at: ts(),
            updated_at: ts(),
        }
    }

    #[test]
    fn identical_books_reconcile_cleanly() {
        let local = vec![
            order("o-2", OrderState::Pending, 0.0, None),
            order("o-1", OrderState::Filled, 4.0, None),
        ];
        let remote = vec![
            order("o-1", OrderState::Filled, 4.0, None),
            order("o-2", OrderState::Pending, 0.0, None),
        ];
        let report = reconcile_orders(&local, &remote);
        assert!(report.is_consistent(), "{report:?}");
        assert_eq!(report.drift_count(), 0);
    }

    #[test]
    fn full_and_partial_fills_are_detected_from_the_remote_view() {
        let local = vec![order("o-1", OrderState::Pending, 0.0, None)];
        let remote = vec![
            order("o-1", OrderState::Filled, 4.0, None),
            order("o-2", OrderState::PartiallyFilled, 1.0, None),
        ];
        let report = reconcile_orders(&local, &remote);
        assert_eq!(report.new_fills.len(), 1);
        assert_eq!(report.new_fills[0].order_id, "o-1");
        assert_eq!(report.new_fills[0].local_state, Some(OrderState::Pending));
        assert_eq!(report.new_fills[0].remote_filled_quantity, 4.0);
        assert_eq!(report.unknown_remote_orders.len(), 1);
        assert_eq!(report.unknown_remote_orders[0].order_id, "o-2");
        assert!(!report.is_consistent());
        assert_eq!(report.drift_count(), 2);
    }

    #[test]
    fn partial_fill_growth_lands_in_partial_bucket() {
        let local = vec![order("o-1", OrderState::PartiallyFilled, 1.0, None)];
        let remote = vec![order("o-1", OrderState::PartiallyFilled, 2.0, None)];
        let report = reconcile_orders(&local, &remote);
        assert_eq!(report.partial_fills.len(), 1);
        assert_eq!(report.partial_fills[0].local_filled_quantity, 1.0);
        assert!(report.new_fills.is_empty());
    }

    #[test]
    fn status_drift_without_a_quantity_change_is_reported() {
        let local = vec![order("o-1", OrderState::Pending, 1.0, None)];
        let remote = vec![order("o-1", OrderState::Cancelled, 1.0, None)];
        let report = reconcile_orders(&local, &remote);
        assert_eq!(report.status_drift.len(), 1);
        assert_eq!(
            report.status_drift[0].remote_state,
            Some(OrderState::Cancelled)
        );
        assert_eq!(report.status_drift[0].detail, "lifecycle state differs");
    }

    #[test]
    fn working_orders_the_broker_does_not_know_about_are_missing() {
        let local = vec![
            order("o-1", OrderState::Pending, 0.0, None),
            order("o-2", OrderState::Cancelled, 0.0, None),
        ];
        let report = reconcile_orders(&local, &[]);
        assert_eq!(
            report.missing_remote_orders.len(),
            1,
            "terminal orders are not missing"
        );
        assert_eq!(report.missing_remote_orders[0].order_id, "o-1");
        assert_eq!(report.missing_remote_orders[0].remote_state, None);
    }

    #[test]
    fn client_order_id_is_a_fallback_match_key() {
        let local = vec![order("local-1", OrderState::Pending, 0.0, Some("cid-9"))];
        let mut remote = order("broker-9", OrderState::Filled, 4.0, Some("cid-9"));
        remote.client_order_id = Some("cid-9".to_string());
        let report = reconcile_orders(&local, &[remote]);
        assert!(
            report.unknown_remote_orders.is_empty(),
            "matched by client id: {:?}",
            report.unknown_remote_orders
        );
        assert_eq!(report.new_fills.len(), 1);
        assert_eq!(report.new_fills[0].order_id, "broker-9");
    }

    #[test]
    fn reports_are_sorted_and_deterministic() {
        let local: Vec<OrderStatus> = Vec::new();
        let remote = vec![
            order("o-9", OrderState::Filled, 4.0, None),
            order("o-3", OrderState::Filled, 4.0, None),
            order("o-5", OrderState::Pending, 0.0, None),
        ];
        let first = reconcile_orders(&local, &remote);
        let second = reconcile_orders(&local, &remote);
        assert_eq!(first, second);
        let ids: Vec<&str> = first
            .unknown_remote_orders
            .iter()
            .map(|d| d.order_id.as_str())
            .collect();
        assert_eq!(ids, vec!["o-3", "o-5", "o-9"]);
    }

    /// A venue that answers only the original five methods.
    struct BareVenue;

    #[async_trait]
    impl Broker for BareVenue {
        fn mode(&self) -> ExecutionMode {
            ExecutionMode::Backtest
        }

        async fn account_summary(&self) -> Result<AccountSummary> {
            unreachable!("not part of this test")
        }

        async fn positions(&self) -> Result<Vec<Position>> {
            unreachable!("not part of this test")
        }

        async fn open_orders(&self) -> Result<Vec<OrderStatus>> {
            unreachable!("not part of this test")
        }

        async fn place_limit_order(&self, _req: &OrderRequest) -> Result<OrderStatus> {
            unreachable!("not part of this test")
        }

        async fn cancel_order(&self, _order_id: &str) -> Result<()> {
            unreachable!("not part of this test")
        }

        async fn get_order(&self, _order_id: &str) -> Result<OrderStatus> {
            unreachable!("not part of this test")
        }
    }

    #[tokio::test]
    async fn a_venue_that_does_not_answer_the_new_methods_says_so() {
        let req = OrderRequest::limit(
            "cid-1",
            "VWCEd_EQ",
            Side::Buy,
            1.0,
            10.0,
            TimeValidity::Day,
            "EUR",
            ts(),
        );
        for error in [
            BareVenue.place_order(&req).await.unwrap_err(),
            BareVenue.order_history(None, 10).await.unwrap_err(),
            BareVenue.trades(Some("VWCEd_EQ"), 10).await.unwrap_err(),
        ] {
            assert!(
                matches!(error, BrokerError::Refused(_)),
                "an unimplemented venue must not invent an answer: {error:?}"
            );
        }
    }

    #[test]
    fn live_authorization_only_comes_from_a_signed_policy() {
        let unauthorized = RiskEngine::new(CapitalPolicy {
            live_authorized: false,
            ..CapitalPolicy::default()
        });
        let error =
            LiveAuthorization::from_engine(&unauthorized).expect_err("needs owner sign-off");
        assert!(error
            .iter()
            .any(|reason| reason.contains("live_authorized")));

        let mut policy = CapitalPolicy {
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
        };
        let authorization = LiveAuthorization::from_engine(&RiskEngine::new(policy.clone()))
            .expect("complete policy authorizes live");
        assert_eq!(authorization.endpoint(), trading212::LIVE_BASE_URL);
        policy.live_authorized = false;
        assert!(LiveAuthorization::from_engine(&RiskEngine::new(policy)).is_err());
    }
}
