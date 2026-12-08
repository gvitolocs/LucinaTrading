//! LT-C005 — singular property verification: **GPU schedule exclusivity**.
//!
//! GPU workloads may run exclusively while the `Europe/Copenhagen` wall clock shows
//! `[08:00:00, 23:00:00)`. Everything else must wait.
//!
//! Every test compares `lucina_trading_core::scheduler` against a local oracle (`ref_*`)
//! derived from the DST *rule* itself — Directive 2000/84/EC: summer time starts at 01:00
//! UTC on the last Sunday of March and ends at 01:00 UTC on the last Sunday of October —
//! instead of from the implementation under test. The oracle never calls `chrono_tz`, so
//! agreement between the two is evidence rather than a tautology.
//!
//! Coverage is exhaustive at one-minute granularity over the spring-forward week
//! (2026-03-29), the fall-back week (2026-10-25), the leap-day weeks (2027-02-28 is the
//! month end, 2028-02-29 exists), both year ends and every minute of 2026 and 2027.

use chrono::{DateTime, Datelike, Duration, NaiveDate, NaiveDateTime, TimeZone, Timelike, Utc};
use chrono_tz::Europe::Copenhagen;
use lucina_trading_core::scheduler::{
    is_gpu_window_open, next_gpu_window_start, GpuJob, GpuJobQueue, GPU_WINDOW_END,
    GPU_WINDOW_START,
};

const MINUTES_PER_DAY: i64 = 24 * 60;
/// The window is 15 hours of wall clock, every day, DST or not.
const OPEN_MINUTES_PER_DAY: i64 = 15 * 60;
const CET: i64 = 1;
const CEST: i64 = 2;

// ---------------------------------------------------------------------------
// Deterministic instant helpers: no clock is ever read in this suite.
// ---------------------------------------------------------------------------

fn utc(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: u32) -> DateTime<Utc> {
    date(year, month, day)
        .and_hms_opt(hour, minute, second)
        .expect("wall time is valid")
        .and_utc()
}

fn date(year: i32, month: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, month, day).expect("calendar date is valid")
}

/// Copenhagen local wall time, resolved to the earliest matching UTC instant. A wall time
/// inside the fall-back overlap therefore means its **first** occurrence.
fn local(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
    copenhagen_at(year, month, day, hour, minute, 0, true)
}

/// Copenhagen local wall time with seconds, first occurrence.
fn local_secs(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
) -> DateTime<Utc> {
    copenhagen_at(year, month, day, hour, minute, second, true)
}

/// Copenhagen local wall time, resolved to the latest matching UTC instant: the second
/// occurrence of a wall time inside the fall-back overlap.
fn local_latest(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
    copenhagen_at(year, month, day, hour, minute, 0, false)
}

fn copenhagen_at(
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
    second: u32,
    earliest: bool,
) -> DateTime<Utc> {
    let mapped = Copenhagen.with_ymd_and_hms(year, month, day, hour, minute, second);
    let at = if earliest {
        mapped.earliest()
    } else {
        mapped.latest()
    };
    let at = at.unwrap_or_else(|| {
        panic!("local time {year}-{month:02}-{day:02} {hour:02}:{minute:02} does not exist")
    });
    at.with_timezone(&Utc)
}

/// `count` instants one minute apart starting at `start`.
struct Minutes {
    cursor: DateTime<Utc>,
    left: i64,
}

fn minutes(start: DateTime<Utc>, count: i64) -> Minutes {
    Minutes {
        cursor: start,
        left: count,
    }
}

impl Iterator for Minutes {
    type Item = DateTime<Utc>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.left <= 0 {
            return None;
        }
        self.left -= 1;
        let at = self.cursor;
        self.cursor = at + Duration::minutes(1);
        Some(at)
    }
}

// ---------------------------------------------------------------------------
// Oracle: the Copenhagen window straight from the EU DST rule.
// ---------------------------------------------------------------------------

/// Day number of the last Sunday of a 31-day changeover month.
fn last_sunday_of(year: i32, month: u32) -> u32 {
    assert!(
        matches!(month, 3 | 10),
        "the oracle only models the EU changeover months"
    );
    let last = date(year, month, 31);
    31 - last.weekday().num_days_from_sunday()
}

/// 02:00 CET becomes 03:00 CEST at 01:00 UTC on the last Sunday of March.
fn summer_time_start(year: i32) -> DateTime<Utc> {
    date(year, 3, last_sunday_of(year, 3))
        .and_hms_opt(1, 0, 0)
        .expect("01:00 exists")
        .and_utc()
}

/// 03:00 CEST becomes 02:00 CET at 01:00 UTC on the last Sunday of October.
fn summer_time_end(year: i32) -> DateTime<Utc> {
    date(year, 10, last_sunday_of(year, 10))
        .and_hms_opt(1, 0, 0)
        .expect("01:00 exists")
        .and_utc()
}

fn ref_offset_hours(at: DateTime<Utc>) -> i64 {
    let year = at.year();
    if at >= summer_time_start(year) && at < summer_time_end(year) {
        CEST
    } else {
        CET
    }
}

fn ref_local(at: DateTime<Utc>) -> NaiveDateTime {
    at.naive_utc() + Duration::hours(ref_offset_hours(at))
}

fn ref_open(at: DateTime<Utc>) -> bool {
    let local = ref_local(at);
    local.time() >= GPU_WINDOW_START && local.time() < GPU_WINDOW_END
}

/// Earliest UTC instant whose Copenhagen wall clock shows 08:00 on `day`, or `None` if the
/// local morning is missing because a DST gap was placed on it (Copenhagen has never done
/// this, and the rule does not produce it).
fn ref_morning(day: NaiveDate) -> Option<DateTime<Utc>> {
    let naive = day.and_time(GPU_WINDOW_START);
    // The larger offset gives the earlier instant, so an ambiguous morning resolves to its
    // first occurrence exactly like `LocalResult::earliest`.
    for offset in [CEST, CET] {
        let candidate = (naive - Duration::hours(offset)).and_utc();
        if ref_offset_hours(candidate) == offset {
            return Some(candidate);
        }
    }
    None
}

fn ref_next_open(at: DateTime<Utc>) -> DateTime<Utc> {
    if ref_open(at) {
        return at;
    }
    let local = ref_local(at);
    let mut day = local.date();
    if local.time() >= GPU_WINDOW_START {
        day = day.succ_opt().expect("day has a successor");
    }
    for _ in 0..4 {
        if let Some(morning) = ref_morning(day) {
            if morning > at {
                return morning;
            }
        }
        day = day.succ_opt().expect("day has a successor");
    }
    panic!("oracle found no open instant within four days of {at}")
}

// ---------------------------------------------------------------------------
// Property 1 — the window predicate is exactly [08:00, 23:00) Copenhagen.
// ---------------------------------------------------------------------------

#[test]
fn prop_window_predicate_matches_the_dst_rule_every_minute_of_2026_and_2027() {
    let start = utc(2026, 1, 1, 0, 0, 0);
    let days = 730_i64; // 2026 and 2027 are both common years.
    let mut open_minutes = 0_i64;
    let mut closed_minutes = 0_i64;

    for at in minutes(start, days * MINUTES_PER_DAY) {
        let expected = ref_open(at);
        assert_eq!(
            is_gpu_window_open(at),
            expected,
            "window predicate disagrees with the DST rule at {at}"
        );
        if expected {
            open_minutes += 1;
        } else {
            closed_minutes += 1;
        }
    }

    // 15 open hours per local day, and one local day always holds exactly one window —
    // including the two days whose wall clock runs 23 or 25 hours.
    assert_eq!(open_minutes, days * OPEN_MINUTES_PER_DAY);
    assert_eq!(
        closed_minutes,
        days * (MINUTES_PER_DAY - OPEN_MINUTES_PER_DAY)
    );
}

#[test]
fn prop_window_is_half_open_at_both_boundaries_in_cet_and_cest() {
    let days = [
        ("deep winter", date(2026, 1, 15)),
        ("before spring forward", date(2026, 3, 28)),
        ("spring forward day", date(2026, 3, 29)),
        ("high summer", date(2026, 7, 15)),
        ("fall back day", date(2026, 10, 25)),
        ("leap day", date(2028, 2, 29)),
    ];

    for (label, day) in days {
        let (y, m, d) = (day.year(), day.month(), day.day());

        assert!(
            !is_gpu_window_open(local_secs(y, m, d, 7, 59, 59)),
            "{label}: 07:59:59 local must still be closed"
        );
        assert!(
            is_gpu_window_open(local(y, m, d, 8, 0)),
            "{label}: 08:00:00 local is inclusive"
        );
        assert!(
            is_gpu_window_open(local_secs(y, m, d, 22, 59, 59)),
            "{label}: 22:59:59 local must be open"
        );
        assert!(
            !is_gpu_window_open(local(y, m, d, 23, 0)),
            "{label}: 23:00:00 local is exclusive"
        );

        let open = local(y, m, d, 8, 0);
        let close = local(y, m, d, 23, 0);
        assert_eq!(
            (close - open).num_minutes(),
            OPEN_MINUTES_PER_DAY,
            "{label}: the window must stay 15 real hours"
        );
    }
}

#[test]
fn prop_the_gpu_window_never_contains_a_dst_transition() {
    // Copenhagen changes its clock at 02:00/03:00 local, always inside the closed band, so
    // a changeover can never stretch or cut the GPU window.
    for year in 2026..=2035 {
        for at in [summer_time_start(year), summer_time_end(year)] {
            assert_eq!(at.hour(), 1, "EU changeovers happen at 01:00 UTC");
            assert!(
                !is_gpu_window_open(at),
                "the clock change at {at} falls inside the GPU window"
            );
            assert!(!ref_open(at), "oracle disagrees about {at}");
        }
    }
}

#[test]
fn prop_window_boundaries_shift_by_exactly_one_hour_in_utc_at_each_changeover() {
    // Before spring forward Copenhagen is CET (+1): 08:00 local is 07:00 UTC.
    assert_eq!(local(2026, 3, 28, 8, 0), utc(2026, 3, 28, 7, 0, 0));
    assert_eq!(local(2026, 3, 28, 23, 0), utc(2026, 3, 28, 22, 0, 0));
    // From the changeover onwards it is CEST (+2): the same wall window sits an hour
    // earlier in UTC.
    assert_eq!(local(2026, 3, 29, 8, 0), utc(2026, 3, 29, 6, 0, 0));
    assert_eq!(local(2026, 3, 29, 23, 0), utc(2026, 3, 29, 21, 0, 0));

    // Before fall back the window is the CEST one again.
    assert_eq!(local(2026, 10, 24, 8, 0), utc(2026, 10, 24, 6, 0, 0));
    assert_eq!(local(2026, 10, 24, 23, 0), utc(2026, 10, 24, 21, 0, 0));
    // The changeover day itself is already CET at 08:00.
    assert_eq!(local(2026, 10, 25, 8, 0), utc(2026, 10, 25, 7, 0, 0));
    assert_eq!(local(2026, 10, 26, 8, 0), utc(2026, 10, 26, 7, 0, 0));
    assert!(!is_gpu_window_open(utc(2026, 10, 25, 6, 59, 59)));
}

// ---------------------------------------------------------------------------
// Property 2 — next_gpu_window_start.
// ---------------------------------------------------------------------------

#[test]
fn prop_next_window_start_returns_now_while_the_window_is_open() {
    let mut checked = 0_i64;
    for at in minutes(utc(2026, 1, 1, 0, 0, 0), 365 * MINUTES_PER_DAY) {
        if is_gpu_window_open(at) {
            assert_eq!(
                next_gpu_window_start(at),
                at,
                "an open window must not be pushed into the future at {at}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 365 * OPEN_MINUTES_PER_DAY);
}

#[test]
fn prop_next_window_start_never_returns_an_instant_inside_the_closed_band() {
    let ranges = [
        (utc(2026, 1, 1, 0, 0, 0), 365 * MINUTES_PER_DAY),
        (utc(2026, 3, 27, 0, 0, 0), 7 * MINUTES_PER_DAY),
        (utc(2026, 10, 23, 0, 0, 0), 8 * MINUTES_PER_DAY),
        (utc(2027, 2, 26, 0, 0, 0), 5 * MINUTES_PER_DAY),
        (utc(2028, 2, 27, 0, 0, 0), 5 * MINUTES_PER_DAY),
        (utc(2026, 12, 30, 0, 0, 0), 4 * MINUTES_PER_DAY),
        (utc(2027, 12, 30, 0, 0, 0), 4 * MINUTES_PER_DAY),
    ];

    let mut closed_answers = 0_i64;
    for (start, count) in ranges {
        for at in minutes(start, count) {
            let next = next_gpu_window_start(at);
            assert!(next >= at, "{next} is before the question {at}");
            if is_gpu_window_open(at) {
                assert_eq!(next, at);
                continue;
            }
            assert!(
                is_gpu_window_open(next),
                "next_gpu_window_start({at}) = {next}, which reads {next_local} in \
                 Copenhagen and sits inside the closed band [23:00, 08:00)",
                next_local = next.with_timezone(&Copenhagen)
            );
            assert!(next > at, "{at} is closed, so the answer must move forward");
            closed_answers += 1;
        }
    }
    assert!(
        closed_answers > 20_000,
        "the sweep must cover closed instants"
    );
}

#[test]
fn prop_next_window_start_matches_the_rule_every_minute_of_the_spring_forward_week() {
    let mut answered = 0_i64;
    for at in minutes(utc(2026, 3, 27, 0, 0, 0), 7 * MINUTES_PER_DAY) {
        let next = next_gpu_window_start(at);
        assert_eq!(
            next,
            ref_next_open(at),
            "spring-forward week: wrong answer at {at}"
        );
        if !ref_open(at) {
            assert!(ref_open(next));
            answered += 1;
        }
    }
    assert!(answered >= 6 * (MINUTES_PER_DAY - OPEN_MINUTES_PER_DAY));
}

#[test]
fn prop_next_window_start_matches_the_rule_every_minute_of_the_fall_back_week() {
    let mut answered = 0_i64;
    for at in minutes(utc(2026, 10, 23, 0, 0, 0), 8 * MINUTES_PER_DAY) {
        let next = next_gpu_window_start(at);
        assert_eq!(
            next,
            ref_next_open(at),
            "fall-back week: wrong answer at {at}"
        );
        if !ref_open(at) {
            assert!(ref_open(next));
            answered += 1;
        }
    }
    assert!(answered >= 7 * (MINUTES_PER_DAY - OPEN_MINUTES_PER_DAY));
}

#[test]
fn prop_next_window_start_matches_the_rule_across_the_leap_days() {
    // 2027-02-28 rolls straight into 2027-03-01; 2028-02-29 exists and rolls into
    // 2028-03-01. The candidate-day arithmetic has to survive both.
    for (start, count) in [
        (utc(2027, 2, 26, 0, 0, 0), 5 * MINUTES_PER_DAY),
        (utc(2028, 2, 27, 0, 0, 0), 5 * MINUTES_PER_DAY),
    ] {
        for at in minutes(start, count) {
            assert_eq!(
                next_gpu_window_start(at),
                ref_next_open(at),
                "leap-day week: wrong answer at {at}"
            );
        }
    }

    let last_closed = local(2028, 2, 29, 23, 30);
    assert_eq!(
        next_gpu_window_start(last_closed),
        ref_morning(date(2028, 3, 1)).expect("1 March 2028 has a morning")
    );
    let before_open = local(2028, 2, 29, 3, 0);
    assert_eq!(
        next_gpu_window_start(before_open),
        ref_morning(date(2028, 2, 29)).expect("29 February 2028 has a morning")
    );
}

#[test]
fn prop_next_window_start_rolls_over_year_and_month_ends() {
    // 23:30 local on the last day of each month answers with 08:00 local the next calendar
    // day, across 30- and 31-day months, February in leap and common years and the
    // 31 December -> 1 January rollover.
    for year in 2026..=2028 {
        for month in 1..=12 {
            let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
            let last_day = match month {
                2 => {
                    if leap {
                        29
                    } else {
                        28
                    }
                }
                4 | 6 | 9 | 11 => 30,
                _ => 31,
            };
            let at = local(year, month, last_day, 23, 30);
            let next = next_gpu_window_start(at);
            assert!(
                is_gpu_window_open(next),
                "{at} answered {next}, which is not open"
            );
            assert_eq!(
                next,
                ref_next_open(at),
                "month end {year}-{month:02}-{last_day:02}"
            );
            assert!(
                next - at < Duration::hours(16),
                "{year}-{month:02}-{last_day:02}: waited {next}"
            );
        }
    }
}

#[test]
fn prop_next_window_start_is_the_earliest_open_instant() {
    // Nothing between `at` and the answer may be open: the answer is a least upper bound,
    // not merely a valid one.
    let ranges = [
        (utc(2026, 3, 27, 0, 0, 0), 7 * MINUTES_PER_DAY),
        (utc(2026, 10, 23, 0, 0, 0), 8 * MINUTES_PER_DAY),
        (utc(2028, 2, 28, 0, 0, 0), 3 * MINUTES_PER_DAY),
        (utc(2026, 12, 31, 0, 0, 0), 2 * MINUTES_PER_DAY),
    ];
    for (start, count) in ranges {
        for at in minutes(start, count) {
            let next = next_gpu_window_start(at);
            if next == at {
                continue;
            }
            let mut probe = at + Duration::minutes(1);
            while probe < next {
                assert!(
                    !is_gpu_window_open(probe),
                    "{at} answered {next}, but {probe} was already open"
                );
                probe += Duration::minutes(1);
            }
            assert!(
                !is_gpu_window_open(next - Duration::minutes(1)),
                "{at} answered {next}, but a minute earlier was already open"
            );
            assert!(is_gpu_window_open(next));
        }
    }
}

#[test]
fn prop_next_window_start_maps_both_repetitions_of_the_fall_back_hour_to_one_morning() {
    // 02:30 CEST (00:30 UTC) and 02:30 CET (01:30 UTC) are two distinct instants on the
    // same wall clock. Both are closed, and both must answer with the very next open
    // instant rather than skipping past it or landing inside the closed band.
    let first = local(2026, 10, 25, 2, 30);
    let second = local_latest(2026, 10, 25, 2, 30);
    assert_ne!(first, second, "the fall-back hour must occur twice");
    assert_eq!(first, utc(2026, 10, 25, 0, 30, 0));
    assert_eq!(second, utc(2026, 10, 25, 1, 30, 0));

    let morning = ref_morning(date(2026, 10, 25)).expect("the changeover day has a morning");
    assert!(is_gpu_window_open(morning));
    for at in [first, second] {
        assert!(!is_gpu_window_open(at), "{at} should read as closed");
        assert_eq!(next_gpu_window_start(at), morning);
    }
}

#[test]
fn prop_next_window_start_at_the_exact_boundaries() {
    // 07:59:59.999999999 local is the last closed instant; the answer is 08:00 sharp.
    let just_before = date(2026, 7, 15)
        .and_hms_nano_opt(5, 59, 59, 999_999_999)
        .expect("valid")
        .and_utc();
    assert!(!is_gpu_window_open(just_before));
    assert_eq!(
        next_gpu_window_start(just_before),
        utc(2026, 7, 15, 6, 0, 0)
    );

    // 22:59:59.999999999 local is the last open instant, so the answer is `now`.
    let last_open = date(2026, 7, 15)
        .and_hms_nano_opt(20, 59, 59, 999_999_999)
        .expect("valid")
        .and_utc();
    assert!(is_gpu_window_open(last_open));
    assert_eq!(next_gpu_window_start(last_open), last_open);

    // The first closed instant after the window points at the following morning.
    let just_after = utc(2026, 7, 15, 21, 0, 0);
    assert!(!is_gpu_window_open(just_after));
    assert_eq!(next_gpu_window_start(just_after), utc(2026, 7, 16, 6, 0, 0));

    // A whole closed band (23:00 -> 08:00) is spanned from either end.
    assert_eq!(
        next_gpu_window_start(local(2026, 1, 15, 4, 0)),
        local(2026, 1, 15, 8, 0)
    );
    assert_eq!(
        next_gpu_window_start(local(2026, 1, 15, 23, 5)),
        local(2026, 1, 16, 8, 0)
    );
}

// ---------------------------------------------------------------------------
// Property 3 — GpuJobQueue::dequeue_ready.
// ---------------------------------------------------------------------------

/// A deterministic queue: an ungated head, a job whose gate has passed, a job gated into
/// the future and an ungated tail, so each call exercises the gate/window interleavings
/// instead of one shape only.
fn seeded_queue(anchor: DateTime<Utc>, skew: Duration) -> GpuJobQueue {
    let mut queue = GpuJobQueue::new();
    queue.enqueue(GpuJob::new("head", "ungated", anchor));
    queue.enqueue(
        GpuJob::new("gate-passed", "already due", anchor)
            .with_earliest_start(anchor - Duration::hours(2)),
    );
    queue.enqueue(
        GpuJob::new("gate-future", "later", anchor)
            .with_earliest_start(anchor + Duration::hours(6) + skew),
    );
    queue.enqueue(
        GpuJob::new("tail", "ungated", anchor).with_earliest_start(anchor - Duration::minutes(1)),
    );
    queue
}

#[test]
fn prop_dequeue_ready_never_yields_a_job_outside_the_copenhagen_window() {
    let ranges = [
        (utc(2026, 3, 27, 0, 0, 0), 7 * MINUTES_PER_DAY),
        (utc(2026, 10, 23, 0, 0, 0), 8 * MINUTES_PER_DAY),
        (utc(2028, 2, 27, 0, 0, 0), 5 * MINUTES_PER_DAY),
        (utc(2026, 1, 1, 0, 0, 0), 30 * MINUTES_PER_DAY),
    ];
    let mut releases = 0_i64;
    let mut refusals = 0_i64;

    for (start, count) in ranges {
        for (index, at) in minutes(start, count).enumerate() {
            let mut queue = seeded_queue(start, Duration::minutes(index as i64 % 97));
            let before = queue.len();
            match queue.dequeue_ready(at) {
                Some(job) => {
                    assert!(
                        is_gpu_window_open(at),
                        "released {} at {at}, outside [08:00, 23:00) Copenhagen",
                        job.id
                    );
                    assert!(
                        ref_open(at),
                        "released {} at {at}, which the DST rule says is closed",
                        job.id
                    );
                    assert!(
                        job.not_before.is_none_or(|gate| gate <= at),
                        "released {} before its gate",
                        job.id
                    );
                    assert_eq!(queue.len(), before - 1);
                    releases += 1;
                }
                None => {
                    assert_eq!(
                        queue.len(),
                        before,
                        "a refused dequeue must not consume the queue at {at}"
                    );
                    assert!(
                        !is_gpu_window_open(at)
                            || queue
                                .pending()
                                .all(|job| job.not_before.is_some_and(|gate| gate > at)),
                        "dequeue_ready({at}) returned None while runnable work was queued"
                    );
                    refusals += 1;
                }
            }
        }
    }
    assert!(releases > 1_000, "the sweep must actually release work");
    assert!(refusals > 1_000, "the sweep must actually refuse work");
}

#[test]
fn prop_dequeue_ready_preserves_fifo_order_once_the_window_opens() {
    // Jobs arrive while the simulated clock runs; with no gates the release order is the
    // arrival order, minute by minute across both changeover weeks, including the closed
    // band that precedes the first release.
    for week_start in [utc(2026, 3, 27, 0, 0, 0), utc(2026, 10, 23, 0, 0, 0)] {
        let mut queue = GpuJobQueue::new();
        let mut released: Vec<String> = Vec::new();
        let mut arrived: Vec<String> = Vec::new();

        for (index, at) in minutes(week_start, 3 * MINUTES_PER_DAY).enumerate() {
            let index = index as i64;
            if index % 41 == 0 && index < 12 * 41 {
                let id = format!("job-{}", index / 41);
                arrived.push(id.clone());
                queue.enqueue(GpuJob::new(id, "plain", at));
            }
            if let Some(job) = queue.dequeue_ready(at) {
                assert!(
                    is_gpu_window_open(at) && ref_open(at),
                    "released {} outside the window at {at}",
                    job.id
                );
                assert!(
                    job.enqueued_at <= at,
                    "released {} at {at} before it was queued at {}",
                    job.id,
                    job.enqueued_at
                );
                released.push(job.id);
            }
        }
        assert_eq!(released.len(), 12, "not every job was released");
        assert_eq!(released, arrived, "FIFO order broken from {week_start}");
        assert!(queue.is_empty());
    }
}

#[test]
fn prop_dequeue_ready_holds_every_job_while_the_window_is_closed() {
    let bands = [
        (local(2026, 1, 15, 23, 0), local(2026, 1, 16, 8, 0)),
        (local(2026, 3, 28, 23, 0), local(2026, 3, 29, 8, 0)),
        (local(2026, 3, 29, 23, 0), local(2026, 3, 30, 8, 0)),
        (local(2026, 10, 24, 23, 0), local(2026, 10, 25, 8, 0)),
        (local(2026, 10, 25, 23, 0), local(2026, 10, 26, 8, 0)),
        (local(2028, 2, 29, 23, 0), local(2028, 3, 1, 8, 0)),
    ];

    for (close, reopen) in bands {
        let mut queue = GpuJobQueue::new();
        for i in 0..5 {
            queue.enqueue(GpuJob::new(format!("job-{i}"), "queued", close));
        }
        assert!(!is_gpu_window_open(close), "{close} must be closed");
        assert!(is_gpu_window_open(reopen), "{reopen} must be open");

        let mut at = close;
        while at < reopen {
            assert_eq!(
                queue.dequeue_ready(at),
                None,
                "leaked a job at {at}, inside the closed band"
            );
            assert_eq!(queue.len(), 5, "a refusal consumed the queue at {at}");
            at += Duration::minutes(1);
        }

        let job = queue.dequeue_ready(reopen).expect("the window just opened");
        assert_eq!(job.id, "job-0");
    }
}

#[test]
fn prop_dequeue_ready_respects_not_before_across_the_window() {
    let gates = [
        ("well past", Duration::hours(-30)),
        ("one minute ago", Duration::minutes(-1)),
        ("right now", Duration::zero()),
        ("one minute ahead", Duration::minutes(1)),
        ("inside the open window", Duration::hours(4)),
        ("inside the closed band", Duration::hours(16)),
        ("two days ahead", Duration::hours(48)),
    ];

    for (label, offset) in gates {
        let anchor = local(2026, 10, 24, 10, 0); // CEST, mid-window
        let gate = anchor + offset;
        let mut queue = GpuJobQueue::new();
        queue.enqueue(GpuJob::new("gated", label, anchor).with_earliest_start(gate));

        let mut release = None;
        for at in minutes(anchor, 4 * MINUTES_PER_DAY) {
            if let Some(job) = queue.dequeue_ready(at) {
                assert!(is_gpu_window_open(at), "{label}: released at {at}");
                assert!(
                    job.not_before.is_some_and(|gate| gate <= at),
                    "{label}: released at {at} without a passed gate"
                );
                release = Some(at);
                break;
            }
        }

        let released_at = release.unwrap_or_else(|| panic!("{label}: job never released"));
        let expected = ref_next_open(gate.max(anchor));
        assert_eq!(
            released_at, expected,
            "{label}: earliest legal instant is {expected}, gate was {gate}"
        );
        assert!(
            is_gpu_window_open(released_at) && ref_open(released_at),
            "{label}: released into a closed window at {released_at}"
        );
        assert!(
            released_at >= gate,
            "{label}: released {released_at} before its gate {gate}"
        );
    }
}

#[test]
fn prop_dequeue_ready_does_not_let_an_undated_head_block_a_due_job() {
    // A head job that is not due yet must not starve a runnable job behind it, while a
    // closed window still blocks everything regardless of gates.
    let anchor = local(2026, 7, 1, 9, 0);
    let mut queue = GpuJobQueue::new();
    queue.enqueue(
        GpuJob::new("head-gated", "waits until noon", anchor)
            .with_earliest_start(local(2026, 7, 1, 12, 0)),
    );
    queue.enqueue(GpuJob::new("tail-open", "runnable", anchor));
    assert!(is_gpu_window_open(anchor));

    let job = queue.dequeue_ready(anchor).expect("a due job exists");
    assert_eq!(job.id, "tail-open");
    assert!(
        is_gpu_window_open(anchor),
        "the release at {} was outside the window",
        anchor
    );

    let mut other = GpuJobQueue::new();
    other.enqueue(
        GpuJob::new("head-gated", "waits", anchor).with_earliest_start(local(2026, 7, 1, 12, 0)),
    );
    other.enqueue(GpuJob::new("tail-open", "runnable", anchor));
    assert_eq!(
        other.dequeue_ready(local(2026, 7, 1, 23, 30)),
        None,
        "the closed window must win over any gate"
    );
    assert_eq!(other.len(), 2);
}

#[test]
fn prop_queue_releases_every_job_exactly_once_across_both_changeover_weeks() {
    // Deterministic arrivals: a job every 97 minutes with a rotating gate, simulated
    // minute by minute over the spring-forward week and then the fall-back week.
    // Conservation, exclusivity and gating are checked together.
    let mut queue = GpuJobQueue::new();
    let mut released: Vec<String> = Vec::new();
    let mut enqueued: Vec<String> = Vec::new();

    let spring = utc(2026, 3, 27, 0, 0, 0);
    let autumn = utc(2026, 10, 23, 0, 0, 0);
    for (week, name) in [(&spring, "mar"), (&autumn, "oct")] {
        for (index, at) in minutes(*week, 7 * MINUTES_PER_DAY).enumerate() {
            let index = index as i64;
            if index % 97 == 0 && index < 6 * MINUTES_PER_DAY {
                let id = format!("job-{name}-{index}");
                let job = match index % 3 {
                    0 => GpuJob::new(id.as_str(), "ungated", at),
                    1 => GpuJob::new(id.as_str(), "past gate", at)
                        .with_earliest_start(at - Duration::hours(5)),
                    _ => GpuJob::new(id.as_str(), "future gate", at)
                        .with_earliest_start(at + Duration::hours(20)),
                };
                enqueued.push(id);
                queue.enqueue(job);
            }
            if let Some(job) = queue.dequeue_ready(at) {
                assert!(
                    is_gpu_window_open(at) && ref_open(at),
                    "{} released at {at}, outside the window",
                    job.id
                );
                assert!(
                    job.not_before.is_none_or(|gate| gate <= at),
                    "{} released before its gate",
                    job.id
                );
                assert!(!released.contains(&job.id), "{} released twice", job.id);
                released.push(job.id);
            }
        }
    }

    assert_eq!(
        released.len(),
        enqueued.len(),
        "queued work was lost or left stuck: {} released of {} enqueued",
        released.len(),
        enqueued.len()
    );
    assert_eq!(queue.len(), 0, "{} jobs never released", queue.len());
}

#[test]
fn prop_next_release_at_names_an_instant_when_a_job_is_really_handed_out() {
    // next_release_at is the queue's promise to a sleeping caller: the instant it returns
    // must (a) be inside the window, (b) actually release something and (c) be no later
    // than the first minute that would.
    let anchor = local(2026, 1, 15, 9, 0);

    let mut ungated = GpuJobQueue::new();
    ungated.enqueue(GpuJob::new("a", "plain", anchor));
    ungated.enqueue(GpuJob::new("b", "plain", anchor));

    let mut gated_behind_free = GpuJobQueue::new();
    gated_behind_free.enqueue(
        GpuJob::new("gate", "waits three hours", anchor)
            .with_earliest_start(anchor + Duration::hours(3)),
    );
    gated_behind_free.enqueue(GpuJob::new("free", "runnable now", anchor));

    let mut gate_in_closed_band = GpuJobQueue::new();
    gate_in_closed_band.enqueue(
        GpuJob::new("late", "gated at 23:30 local", anchor)
            .with_earliest_start(local(2026, 1, 15, 23, 30)),
    );

    let mut gate_over_the_changeover = GpuJobQueue::new();
    gate_over_the_changeover.enqueue(
        GpuJob::new("oct", "gated inside the repeated hour", anchor)
            .with_earliest_start(local(2026, 10, 25, 2, 30)),
    );

    let shapes: Vec<(&str, GpuJobQueue)> = vec![
        ("empty", GpuJobQueue::new()),
        ("ungated only", ungated),
        ("gated behind a free job", gated_behind_free),
        ("gate inside the closed band", gate_in_closed_band),
        ("gate over the fall-back day", gate_over_the_changeover),
    ];

    for (label, queue) in &shapes {
        for (index, at) in minutes(anchor, 3 * MINUTES_PER_DAY).enumerate() {
            if index % 7 != 0 {
                continue;
            }
            let Some(when) = queue.next_release_at(at) else {
                assert!(
                    queue.is_empty(),
                    "{label}: promised nothing for a non-empty queue at {at}"
                );
                continue;
            };
            assert!(
                is_gpu_window_open(when) && ref_open(when),
                "{label}: next_release_at({at}) = {when}, which reads {when_local} in \
                 Copenhagen and sits inside the closed band",
                when_local = when.with_timezone(&Copenhagen)
            );

            let mut probe = queue.clone();
            assert!(
                probe.dequeue_ready(when).is_some(),
                "{label}: next_release_at({at}) = {when} but nothing is released there"
            );

            // No minute between `at` and the promise may already hand a job out. Skipped
            // when the promise is far in the future, since the sweep there is pointless.
            if when - at < Duration::hours(40) {
                let mut walker = queue.clone();
                let mut first = None;
                for candidate in minutes(at, 48 * 60) {
                    if candidate > when {
                        break;
                    }
                    if walker.dequeue_ready(candidate).is_some() {
                        first = Some(candidate);
                        break;
                    }
                }
                let first =
                    first.unwrap_or_else(|| panic!("{label}: nothing released at all by {when}"));
                assert!(
                    when <= first,
                    "{label}: next_release_at({at}) = {when} is later than the real first \
                     release {first}"
                );
            }
        }
    }
}

#[test]
fn prop_next_release_at_agrees_with_the_window_for_an_ungated_queue() {
    let cases = [
        (local(2026, 3, 28, 6, 0), "before spring forward"),
        (local(2026, 3, 29, 6, 30), "spring-forward day, closed"),
        (local(2026, 3, 29, 12, 0), "spring-forward day, open"),
        (local(2026, 10, 25, 2, 30), "fall-back first pass"),
        (local(2026, 10, 25, 23, 0), "fall-back day, closed"),
        (local(2026, 10, 26, 7, 59), "day after fall back, closed"),
        (local(2028, 2, 29, 23, 30), "leap day, closed"),
    ];

    for (at, label) in cases {
        let mut queue = GpuJobQueue::new();
        queue.enqueue(GpuJob::new("job", "ungated", at));
        let expected = if is_gpu_window_open(at) {
            at
        } else {
            ref_next_open(at)
        };
        assert_eq!(
            queue.next_release_at(at),
            Some(expected),
            "{label}: next_release_at must name the next open instant"
        );
        let when = queue.next_release_at(at).expect("the queue holds a job");
        assert!(
            is_gpu_window_open(when),
            "{label}: release instant {when} is closed"
        );
        if is_gpu_window_open(at) {
            assert!(
                queue.dequeue_ready(at).is_some(),
                "{label}: an open window must hand out the queued job"
            );
        } else {
            assert_eq!(
                queue.dequeue_ready(at),
                None,
                "{label}: a closed window must hand out nothing"
            );
        }
    }

    let empty = GpuJobQueue::new();
    assert_eq!(empty.next_release_at(local(2026, 6, 1, 12, 0)), None);
}
