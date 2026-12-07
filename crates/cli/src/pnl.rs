//! Realised profit and loss rebuilt from journaled fills.
//!
//! The paper cycle needs `total_loss_breached` and `daily_loss_breached` for the
//! risk engine, and the only trustworthy source for those is the local journal.
//! This recomputes realised P&L with an average-cost walk over the recorded
//! fills, fees included, instead of asking the broker for a number it does not
//! publish in a stable form.

use chrono::NaiveDate;
use lucina_trading_core::{Fill, Side};
use lucina_trading_strategy::copenhagen_day;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, PartialEq)]
struct Lot {
    quantity: f64,
    /// Average acquisition price per unit, entry fees included.
    average_price: f64,
}

/// Sum of realised P&L across every fill, in the instrument currency of each
/// fill, net of commission and FX fees.
pub fn realised_pnl(fills: &[Fill]) -> f64 {
    realised_by_day(fills).values().sum()
}

/// Realised P&L attributable to the Copenhagen day each fill printed on.
///
/// A sell books the difference between its proceeds and the average cost of the
/// units it released at the moment it fills, which is when the loss becomes
/// real. More than one sell on a day sums.
pub fn realised_by_day(fills: &[Fill]) -> BTreeMap<NaiveDate, f64> {
    let mut lots: BTreeMap<(String, String), Lot> = BTreeMap::new();
    let mut by_day: BTreeMap<NaiveDate, f64> = BTreeMap::new();

    let mut ordered: Vec<&Fill> = fills.iter().collect();
    ordered.sort_by(|left, right| {
        (left.timestamp, left.fill_id.as_str()).cmp(&(right.timestamp, right.fill_id.as_str()))
    });

    for fill in ordered {
        let lot = lots
            .entry((fill.symbol.clone(), fill.currency.clone()))
            .or_default();
        match fill.side {
            Side::Buy => {
                let cost = fill.quantity * fill.price + fill.commission + fill.fx_fee;
                let quantity = lot.quantity + fill.quantity;
                lot.average_price = if quantity > 0.0 {
                    (lot.quantity * lot.average_price + cost) / quantity
                } else {
                    0.0
                };
                lot.quantity = quantity;
            }
            Side::Sell => {
                // Only units this ledger actually saw being bought may release cost
                // basis. A fill we cannot attribute is left out rather than booked as
                // pure profit, which would loosen the loss ceilings; reconciliation is
                // the place where a missing buy becomes visible.
                let released = fill.quantity.min(lot.quantity);
                if released <= 0.0 {
                    continue;
                }
                let share = released / fill.quantity;
                let proceeds = released * fill.price - (fill.commission + fill.fx_fee) * share;
                *by_day.entry(copenhagen_day(fill.timestamp)).or_insert(0.0) +=
                    proceeds - released * lot.average_price;
                lot.quantity -= released;
                if lot.quantity <= 0.0 {
                    lot.quantity = 0.0;
                    lot.average_price = 0.0;
                }
            }
        }
    }

    by_day
}

/// Realised P&L booked on one Copenhagen day.
pub fn realised_on(fills: &[Fill], day: NaiveDate) -> f64 {
    realised_by_day(fills).get(&day).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Utc};
    use lucina_trading_core::Side;

    fn at(year: i32, month: u32, day: u32, hour: u32) -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(year, month, day, hour, 0, 0).unwrap()
    }

    fn fill(
        id: &str,
        side: Side,
        quantity: f64,
        price: f64,
        timestamp: chrono::DateTime<Utc>,
    ) -> Fill {
        Fill {
            fill_id: id.to_string(),
            order_id: format!("o-{id}"),
            symbol: "VWCEd_EQ".to_string(),
            side,
            quantity,
            price,
            commission: 0.0,
            fx_fee: 0.0,
            currency: "EUR".to_string(),
            timestamp,
        }
    }

    #[test]
    fn no_fills_no_pnl() {
        assert_eq!(realised_pnl(&[]), 0.0);
        assert!(realised_by_day(&[]).is_empty());
    }

    #[test]
    fn an_open_position_books_nothing() {
        let fills = vec![fill("f-1", Side::Buy, 2.0, 100.0, at(2026, 1, 5, 9))];
        assert_eq!(realised_pnl(&fills), 0.0);
        assert!(realised_by_day(&fills).is_empty());
    }

    #[test]
    fn a_round_trip_books_the_difference_net_of_fees() {
        let mut buy = fill("f-1", Side::Buy, 2.0, 100.0, at(2026, 1, 5, 9));
        buy.commission = 1.0;
        let mut sell = fill("f-2", Side::Sell, 2.0, 110.0, at(2026, 1, 9, 9));
        sell.commission = 1.0;
        sell.fx_fee = 0.5;
        let pnl = realised_pnl(&[buy, sell]);
        // Cost basis 201.0, proceeds 218.5.
        assert!((pnl - 17.5).abs() < 1e-9, "{pnl}");
    }

    #[test]
    fn partial_exits_use_the_average_cost_basis() {
        let fills = vec![
            fill("f-1", Side::Buy, 2.0, 100.0, at(2026, 1, 5, 9)),
            fill("f-2", Side::Buy, 2.0, 104.0, at(2026, 1, 6, 9)),
            fill("f-3", Side::Sell, 2.0, 110.0, at(2026, 1, 7, 9)),
        ];
        // Basis 102.0 per unit, so 2 units released 16.0 of profit.
        assert!((realised_pnl(&fills) - 16.0).abs() < 1e-9);
    }

    #[test]
    fn fees_paid_on_entry_raise_the_basis() {
        let mut buy = fill("f-1", Side::Buy, 1.0, 100.0, at(2026, 1, 5, 9));
        buy.commission = 2.0;
        buy.fx_fee = 1.0;
        let sells = vec![fill("f-2", Side::Sell, 1.0, 100.0, at(2026, 1, 6, 9))];
        let mut all = vec![buy];
        all.extend(sells);
        assert!((realised_pnl(&all) + 3.0).abs() < 1e-9);
    }

    #[test]
    fn losses_are_negative() {
        let fills = vec![
            fill("f-1", Side::Buy, 1.0, 100.0, at(2026, 1, 5, 9)),
            fill("f-2", Side::Sell, 1.0, 80.0, at(2026, 1, 6, 9)),
        ];
        assert!((realised_pnl(&fills) + 20.0).abs() < 1e-9);
    }

    #[test]
    fn each_day_is_billed_separately() {
        let fills = vec![
            fill("f-1", Side::Buy, 1.0, 100.0, at(2026, 1, 5, 9)),
            fill("f-2", Side::Sell, 1.0, 90.0, at(2026, 1, 6, 9)),
            fill("f-3", Side::Buy, 1.0, 90.0, at(2026, 1, 7, 9)),
            fill("f-4", Side::Sell, 1.0, 100.0, at(2026, 1, 8, 9)),
        ];
        let by_day = realised_by_day(&fills);
        assert_eq!(by_day.len(), 2);
        assert!((realised_on(&fills, at(2026, 1, 6, 9).date_naive()) + 10.0).abs() < 1e-9);
        assert!((realised_on(&fills, at(2026, 1, 8, 9).date_naive()) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn ordering_does_not_change_the_answer() {
        let fills = vec![
            fill("f-1", Side::Buy, 1.0, 100.0, at(2026, 1, 5, 9)),
            fill("f-2", Side::Buy, 1.0, 90.0, at(2026, 1, 6, 9)),
            fill("f-3", Side::Sell, 2.0, 100.0, at(2026, 1, 7, 9)),
        ];
        let forwards = realised_pnl(&fills);
        let backwards = realised_pnl(&fills.iter().rev().cloned().collect::<Vec<_>>());
        assert_eq!(forwards, 10.0, "average basis 95.0 against 100.0 out");
        assert_eq!(forwards, backwards);
    }

    #[test]
    fn symbols_and_currencies_are_tracked_apart() {
        let mut other = fill("f-2", Side::Sell, 1.0, 100.0, at(2026, 1, 6, 9));
        other.symbol = "SAPd_EQ".to_string();
        other.currency = "USD".to_string();
        let fills = vec![fill("f-1", Side::Buy, 1.0, 100.0, at(2026, 1, 5, 9)), other];
        // The USD sale has no matching lot in this ledger, so it books nothing.
        assert_eq!(realised_pnl(&fills), 0.0);
    }
}
