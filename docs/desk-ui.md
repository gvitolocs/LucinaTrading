# The desk page

`crates/cli/assets/desk.html` is one self-contained file: inline CSS, one inline
`<script>`, no framework, no build step, no external URL of any kind. The service
serves it with `include_str!("../assets/desk.html")` at `GET /ui/`; this document
describes what the page does once it is served.

The page runs sandboxed (`connect-src 'none'`, opaque origin): it cannot store
anything between reloads, so every number on screen was read from the desk a
moment ago and lives in memory only. It calls the API with relative paths —
`fetch("api/…")` — and never an absolute URL; the host app's bridge relays those
and adds `X-Lucina-Plugin-Token` upstream, so the page never sees or sends it.
Errors always show the API's `error.message`; a 401 says "the desk is not
reachable from this app" and stops polling instead of retrying.

Overview and signals refresh themselves every 60 seconds while the page is
visible and no sheet is open. Nothing else polls.

## Desk

The account at a glance: total value with its as-of stamp, the policy block
(live authorised, base currency, maximum position size, maximum daily loss), and
one card per venue with its live/paper/off badge, cash, positions with
unrealised P/L, and open orders. Each open order has a Cancel button that asks
first in a sheet, then calls `DELETE api/orders/{venue}/{id}` and re-reads the
overview. A venue the desk could not read shows its own error line inside its
card.

Calls: `GET api/overview`, `DELETE api/orders/{venue}/{id}`.

## Meter

One symbol at a time, chosen from the watchlist. A semicircle gauge runs from
strong sell (−1) to strong buy (+1) with the needle at the score, the label, the
score and the confidence under it, and a context line with as-of, close, bars
read, costs and the rules consulted. Below, the three components (technical
rating, strategy consensus, regime) as diverging bars with their weights, their
groups, and an expandable vote list per component showing indicator, value, vote
and reason — a withheld vote says so instead of printing a number. The
disclaimer is on screen whenever the meter is, never collapsed.

Calls: `GET api/meter?symbol=…&strategies=…` (the strategies of the watchlist
item), `GET api/watchlist` to fill the picker.

## Signals

One row per watchlist item: the meter chip, an enter/exit/hold chip per strategy
with its edge verdict badge (no evidence / promising / looks real), and the
holding line with its hold-check action and stop, or "no holding" when the desk
holds nothing.

Calls: `GET api/signals`, `GET api/overview` (for the venue badges).

## Proposals

What Lucina suggested, open or in history. Each card shows side, symbol, venue,
type, size, estimated value, the rationale lines, the risk decision with its
reasons, and a live countdown to expiry. Reject asks in a sheet, then
`POST api/proposals/{id}/reject`. Approve calls `POST api/proposals/{id}/approve`
and opens a sheet that states exactly what will be sent, shows the six-digit
code with a 60 second countdown, and sends `POST api/proposals/{id}/confirm`
only after the owner types the code. The outcome is reported plainly: placed,
failed, or unknown — and an unknown outcome says to check the open orders on the
Desk before trying again, never offering a resend. "Ask Lucina now" is
`POST api/proposals/refresh`; "New order" is a form (venue, symbol, side, type,
size by quantity or by € amount for market orders, limit/stop price as the type
needs) that posts `POST api/proposals` and then walks the same approve flow. An
expired or refused proposal cannot be approved.

Calls: `GET api/proposals?status=open|all`, `POST api/proposals/{id}/approve`,
`POST api/proposals/{id}/confirm`, `POST api/proposals/{id}/reject`,
`POST api/proposals/refresh`, `POST api/proposals`.

## Strategies

The registry of every rule the desk knows, a backtest table per watchlist symbol
(return, drawdown, Sharpe, trades, edge verdict) with a checkbox per rule, and a
Save selection button that writes the chosen rules back with
`PUT api/watchlist`. Below, the watchlist with its venue badges and chosen
rules, a Remove button per symbol, and a form to add a symbol with its venue —
also `PUT api/watchlist`. Saving invalidates the meter and signals panels so
they read the new list the next time you open them.

Calls: `GET api/strategies`, `GET api/strategies?symbol=…`, `GET api/watchlist`,
`PUT api/watchlist`.

## Manual test list

Run the page from the app that serves it (`GET /ui/`) and check:

1. At 375 px wide, all five tabs are reachable and every tap target is at least
   44 px tall; tables scroll inside their card instead of pushing the page wide.
2. Light and dark palettes both follow the system setting; figures are tabular
   so columns line up.
3. Desk: total value, badges per venue, cash, positions with signed unrealised
   P/L; Cancel on an open order opens a sheet, and confirming sends the DELETE
   and the order leaves the list.
4. Meter: the needle sits at the score, the label and confidence match the
   score, three components with weights and expandable votes, and the
   disclaimer is visible without scrolling past it. Changing the symbol reloads
   the meter.
5. Signals: one row per watchlist item; chips coloured by signal; edge verdict
   badges readable; the holding line shows quantity, entry and the hold-check.
6. Proposals: the expiry countdown ticks down and reaches "expired"; an expired
   or refused proposal has its Approve button disabled and says why. Approving
   shows the code; typing a wrong code is refused by the desk and the sheet
   stays open; the right code places the order and the outcome says Placed with
   no resend offered. Withdrawing the network mid-confirm shows the unknown
   outcome and points at the Desk.
7. New order: a market order sized in € hides the quantity field and a limit
   order hides the amount; an empty quantity is refused before any request.
8. Strategies: ticking a rule enables Save selection; saving writes the list and
   the watchlist row shows the new rule; adding and removing a symbol works;
   the backtest table changes with the symbol.
9. Turn the desk off (or return 401): the page says "the desk is not reachable
   from this app" once and stops polling; no request loop.
10. Leave the page open for two minutes with the tab visible: overview and
    signals refresh on their own; with the tab hidden or a sheet open, they do
    not.
11. Reload the page: nothing persists — no stored orders, no remembered tab.