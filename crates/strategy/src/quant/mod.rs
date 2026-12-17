//! The rules the quant literature contributes, in the three books they trade.
//!
//! [`trend_vol`] holds the rules that follow a trend and size the position against the
//! volatility they are traded in, [`reversion_micro`] the rules that buy a stretch against
//! the market's own microstructure, and [`alpha_regime`] the rules that build an alpha from
//! several signals or settle a regime before they trade at all.
//!
//! Every rule here is a pure function of the bars it is given: no clock, no randomness, and
//! no order a later bar can rewrite. The arithmetic they share is in [`helpers`], and the
//! look-ahead each one must not have is asserted over every prefix in [`crate::registry`].

pub mod alpha_regime;
pub mod helpers;
pub mod reversion_micro;
pub mod short_term;
pub mod trend_vol;

pub use alpha_regime::{GrinoldIcAlpha, IlmanenRegime, LopezCusumBarrier};
pub use reversion_micro::{BouchaudOrderFlow, ChanOuReversion};
pub use short_term::{
    AzizVwapBreakout, CarteaOfiImpulse, CarverNoTradeBand, ChanShortHalflife, HasbrouckVrRegime,
    IntradayConvexBreakout, IntradayVolExpansion, OharaInventorySweep,
};
pub use trend_vol::{
    CarverVolTrend, ElderTripleScreen, TalebConvexTail, ThorpKellyMomentum, TsayGarchVol,
};
