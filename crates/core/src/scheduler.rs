//! Hardware scheduling policy.
//!
//! GPU workloads may run **exclusively** between 08:00:00 (inclusive) and
//! 23:00:00 (exclusive) `Europe/Copenhagen`. Everything else must wait. The queue
//! below is the only way to obtain a job, so no caller can bypass the guard by
//! accident.

use std::collections::VecDeque;

use chrono::{DateTime, Datelike, NaiveTime, TimeZone, Utc};
use chrono_tz::Europe::Copenhagen;
use chrono_tz::Tz;

/// Inclusive local start of the GPU window.
pub const GPU_WINDOW_START: NaiveTime =
    NaiveTime::from_hms_opt(8, 0, 0).expect("08:00:00 is valid");
/// Exclusive local end of the GPU window.
pub const GPU_WINDOW_END: NaiveTime = NaiveTime::from_hms_opt(23, 0, 0).expect("23:00:00 is valid");
/// Inclusive start of the continuous European equity session.
pub const EU_MARKET_OPEN: NaiveTime = NaiveTime::from_hms_opt(9, 0, 0).expect("09:00:00 is valid");
/// Exclusive end of the continuous European equity session.
pub const EU_MARKET_CLOSE: NaiveTime =
    NaiveTime::from_hms_opt(17, 30, 0).expect("17:30:00 is valid");

/// The timezone every schedule decision in LucinaTrading is made in.
pub fn copenhagen() -> Tz {
    Copenhagen
}

fn local_time(now: DateTime<Utc>) -> DateTime<Tz> {
    now.with_timezone(&copenhagen())
}

/// True while `now` falls inside the Copenhagen local time window
/// `[08:00:00, 23:00:00)`.
pub fn is_gpu_window_open(now: DateTime<Utc>) -> bool {
    let local = local_time(now).time();
    local >= GPU_WINDOW_START && local < GPU_WINDOW_END
}

/// Earliest instant at or after `now` when the GPU window is open again.
///
/// Returns `now` itself when the window is already open. DST transitions are
/// resolved through the IANA database, so the answer stays correct across the
/// summer and winter changeovers in `Europe/Copenhagen`.
pub fn next_gpu_window_start(now: DateTime<Utc>) -> DateTime<Utc> {
    if is_gpu_window_open(now) {
        return now;
    }
    let local = local_time(now);
    // Before 08:00 the window opens later the same local day, otherwise tomorrow.
    let mut candidate_date = local.date_naive();
    if local.time() >= GPU_WINDOW_START {
        candidate_date = candidate_date
            .succ_opt()
            .expect("a date before year 262143 has a successor");
    }
    // A local 08:00 can be missing (spring forward) or ambiguous (fall back); walk
    // forward until the IANA database resolves it to an instant after `now`.
    for _ in 0..3 {
        let naive = candidate_date.and_time(GPU_WINDOW_START);
        if let Some(local_start) = copenhagen().from_local_datetime(&naive).earliest() {
            let utc = local_start.with_timezone(&Utc);
            if utc > now {
                return utc;
            }
        }
        candidate_date = candidate_date
            .succ_opt()
            .expect("a date before year 262143 has a successor");
    }
    // Unreachable for a daily recurring window; stay conservative instead of panicking.
    now + chrono::Duration::try_hours(24).expect("24 hours is representable")
}

/// True during the continuous European equity session: Monday to Friday,
/// Copenhagen local time `[09:00, 17:30)`.
pub fn is_eu_market_hours(now: DateTime<Utc>) -> bool {
    let local = local_time(now);
    match local.weekday().num_days_from_monday() {
        0..=4 => {}
        _ => return false,
    }
    let time = local.time();
    time >= EU_MARKET_OPEN && time < EU_MARKET_CLOSE
}

/// A unit of work that needs the GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuJob {
    pub id: String,
    pub label: String,
    pub enqueued_at: DateTime<Utc>,
    /// Optional earliest start, for example the next EU market open.
    pub not_before: Option<DateTime<Utc>>,
}

impl GpuJob {
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        enqueued_at: DateTime<Utc>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            enqueued_at,
            not_before: None,
        }
    }

    pub fn with_earliest_start(mut self, not_before: DateTime<Utc>) -> Self {
        self.not_before = Some(not_before);
        self
    }

    /// Whether the policy window currently permits this job to run.
    pub fn is_ready(&self, now: DateTime<Utc>) -> bool {
        is_gpu_window_open(now) && self.not_before.is_none_or(|earliest| earliest <= now)
    }
}

/// FIFO queue of GPU-dependent work.
///
/// Jobs are always accepted into the queue, but `dequeue_ready` refuses to hand
/// one out outside the Copenhagen 08:00..23:00 window. There is no API that
/// forces a job through.
#[derive(Debug, Default, Clone)]
pub struct GpuJobQueue {
    pending: VecDeque<GpuJob>,
}

impl GpuJobQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue a job for later execution.
    pub fn enqueue(&mut self, job: GpuJob) {
        self.pending.push_back(job);
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Next runnable job, or `None` while the GPU window is closed or the job is
    /// not yet due. Jobs stay queued.
    pub fn dequeue_ready(&mut self, now: DateTime<Utc>) -> Option<GpuJob> {
        if !is_gpu_window_open(now) {
            return None;
        }
        let index = self
            .pending
            .iter()
            .position(|job| job.not_before.is_none_or(|earliest| earliest <= now))?;
        self.pending.remove(index)
    }

    /// The next instant at or after `now` when a queued job can be released.
    /// `None` when the queue is empty.
    pub fn next_release_at(&self, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
        if self.pending.is_empty() {
            return None;
        }
        let window = next_gpu_window_start(now);
        // `dequeue_ready` hands out the first *due* job, so a gated head never blocks a
        // runnable job behind it. The wake-up has to be the earliest instant any single
        // job becomes releasable: that job's gate, or the window if the gate falls in the
        // closed band.
        let earliest = self
            .pending
            .iter()
            .map(|job| match job.not_before {
                Some(gate) => next_gpu_window_start(gate.max(window)),
                None => window,
            })
            .min()
            .unwrap_or(window);
        Some(earliest)
    }

    /// Queued jobs, oldest first.
    pub fn pending(&self) -> impl Iterator<Item = &GpuJob> {
        self.pending.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Weekday;

    fn utc(year: i32, month: u32, day: u32, hour: u32, min: u32, sec: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(year, month, day, hour, min, sec)
            .single()
            .expect("timestamp is unambiguous in UTC")
    }

    /// Copenhagen is UTC+1 in winter and UTC+2 in summer.
    fn copenhagen_local_as_utc(
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
        sec: u32,
    ) -> DateTime<Utc> {
        copenhagen()
            .with_ymd_and_hms(year, month, day, hour, min, sec)
            .single()
            .expect("local time is unambiguous")
            .with_timezone(&Utc)
    }

    #[test]
    fn window_opens_at_0800_and_closes_at_2300_winter() {
        // 2026-01-15 is CET (UTC+1).
        assert!(!is_gpu_window_open(copenhagen_local_as_utc(
            2026, 1, 15, 7, 59, 59
        )));
        assert!(is_gpu_window_open(copenhagen_local_as_utc(
            2026, 1, 15, 8, 0, 0
        )));
        assert!(is_gpu_window_open(copenhagen_local_as_utc(
            2026, 1, 15, 22, 59, 59
        )));
        assert!(!is_gpu_window_open(copenhagen_local_as_utc(
            2026, 1, 15, 23, 0, 0
        )));
    }

    #[test]
    fn window_opens_at_0800_and_closes_at_2300_summer() {
        // 2026-07-15 is CEST (UTC+2), so the boundaries shift by an hour in UTC.
        assert!(!is_gpu_window_open(copenhagen_local_as_utc(
            2026, 7, 15, 7, 59, 59
        )));
        assert!(is_gpu_window_open(copenhagen_local_as_utc(
            2026, 7, 15, 8, 0, 0
        )));
        assert!(is_gpu_window_open(copenhagen_local_as_utc(
            2026, 7, 15, 22, 59, 59
        )));
        assert!(!is_gpu_window_open(copenhagen_local_as_utc(
            2026, 7, 15, 23, 0, 0
        )));
        assert_eq!(
            copenhagen_local_as_utc(2026, 7, 15, 8, 0, 0),
            utc(2026, 7, 15, 6, 0, 0)
        );
    }

    #[test]
    fn boundary_instants_are_exactly_fifteen_hours_apart() {
        let open = copenhagen_local_as_utc(2026, 1, 15, 8, 0, 0);
        let close = copenhagen_local_as_utc(2026, 1, 15, 23, 0, 0);
        assert_eq!(close_signed_hours(open, close), 15.0);
        let open = copenhagen_local_as_utc(2026, 7, 15, 8, 0, 0);
        let close = copenhagen_local_as_utc(2026, 7, 15, 23, 0, 0);
        assert_eq!(close_signed_hours(open, close), 15.0);
    }

    fn close_signed_hours(a: DateTime<Utc>, b: DateTime<Utc>) -> f64 {
        (b - a).num_seconds() as f64 / 3600.0
    }

    #[test]
    fn next_start_before_window_returns_same_day() {
        let now = copenhagen_local_as_utc(2026, 3, 3, 6, 0, 0);
        let next = next_gpu_window_start(now);
        assert_eq!(next, copenhagen_local_as_utc(2026, 3, 3, 8, 0, 0));
        assert!(is_gpu_window_open(next));
    }

    #[test]
    fn next_start_after_window_rolls_to_next_morning() {
        let now = copenhagen_local_as_utc(2026, 3, 3, 23, 30, 0);
        let next = next_gpu_window_start(now);
        assert_eq!(next, copenhagen_local_as_utc(2026, 3, 4, 8, 0, 0));
        assert!(is_gpu_window_open(next));
        assert!(next > now);
    }

    #[test]
    fn next_start_while_open_is_now() {
        let now = copenhagen_local_as_utc(2026, 3, 3, 12, 0, 0);
        assert_eq!(next_gpu_window_start(now), now);
    }

    #[test]
    fn spring_forward_transition_keeps_local_boundaries() {
        // 2026-03-29: Copenhagen jumps 02:00 -> 03:00, CET to CEST.
        let before = copenhagen_local_as_utc(2026, 3, 29, 1, 30, 0);
        assert!(!is_gpu_window_open(before));
        let next = next_gpu_window_start(before);
        // 08:00 CEST on the transition day is 06:00 UTC.
        assert_eq!(next, utc(2026, 3, 29, 6, 0, 0));
        assert!(is_gpu_window_open(next));
        assert!(!is_gpu_window_open(utc(2026, 3, 29, 5, 59, 59)));
        assert!(!is_gpu_window_open(utc(2026, 3, 29, 21, 0, 0)));
    }

    #[test]
    fn fall_back_transition_keeps_local_boundaries() {
        // 2026-10-25: Copenhagen falls back 03:00 -> 02:00, CEST to CET.
        let evening = copenhagen_local_as_utc(2026, 10, 25, 23, 30, 0);
        assert!(!is_gpu_window_open(evening));
        let next = next_gpu_window_start(evening);
        // 08:00 CET the next morning is 07:00 UTC.
        assert_eq!(next, utc(2026, 10, 26, 7, 0, 0));
        assert!(is_gpu_window_open(next));
        assert!(is_gpu_window_open(utc(2026, 10, 25, 7, 0, 0)));
        assert!(!is_gpu_window_open(utc(2026, 10, 25, 6, 59, 59)));
    }

    #[test]
    fn eu_market_hours_are_weekday_0900_to_1730() {
        // 2026-01-12 is a Monday, 2026-01-10 a Saturday, 2026-01-11 a Sunday.
        assert_eq!(
            copenhagen_local_as_utc(2026, 1, 12, 9, 0, 0).weekday(),
            Weekday::Mon
        );
        assert!(!is_eu_market_hours(copenhagen_local_as_utc(
            2026, 1, 12, 8, 59, 59
        )));
        assert!(is_eu_market_hours(copenhagen_local_as_utc(
            2026, 1, 12, 9, 0, 0
        )));
        assert!(is_eu_market_hours(copenhagen_local_as_utc(
            2026, 1, 12, 17, 29, 59
        )));
        assert!(!is_eu_market_hours(copenhagen_local_as_utc(
            2026, 1, 12, 17, 30, 0
        )));
        // Mid-day is inside both guards.
        let noon = copenhagen_local_as_utc(2026, 1, 12, 12, 0, 0);
        assert!(is_eu_market_hours(noon) && is_gpu_window_open(noon));
    }

    #[test]
    fn eu_market_hours_exclude_weekends() {
        // 2026-01-10 is a Saturday, 2026-01-11 a Sunday.
        for day in [10u32, 11] {
            let local = copenhagen_local_as_utc(2026, 1, day, 12, 0, 0);
            assert!(matches!(local.weekday(), Weekday::Sat | Weekday::Sun));
            assert!(!is_eu_market_hours(local));
        }
    }

    #[test]
    fn eu_market_hours_track_summer_offset() {
        // 2026-07-13 is a Monday; 09:00 CEST is 07:00 UTC.
        let open = copenhagen_local_as_utc(2026, 7, 13, 9, 0, 0);
        assert_eq!(open, utc(2026, 7, 13, 7, 0, 0));
        assert!(is_eu_market_hours(open));
        assert!(!is_eu_market_hours(utc(2026, 7, 13, 6, 59, 59)));
    }

    #[test]
    fn queue_holds_jobs_closed_outside_the_window() {
        let mut queue = GpuJobQueue::new();
        let closed = copenhagen_local_as_utc(2026, 1, 15, 23, 30, 0);
        let open = copenhagen_local_as_utc(2026, 1, 16, 8, 0, 0);
        queue.enqueue(GpuJob::new("job-1", "feature pipeline", closed));
        queue.enqueue(GpuJob::new("job-2", "retrain baseline", closed));

        assert_eq!(queue.len(), 2);
        assert_eq!(queue.dequeue_ready(closed), None);
        assert_eq!(queue.len(), 2, "a closed window must not consume the queue");
        assert_eq!(queue.next_release_at(closed), Some(open));

        let job = queue.dequeue_ready(open).expect("window is open");
        assert_eq!(job.id, "job-1");
        assert_eq!(queue.len(), 1);
        assert_eq!(
            queue
                .dequeue_ready(copenhagen_local_as_utc(2026, 1, 16, 22, 59, 59))
                .map(|job| job.id),
            Some("job-2".to_string())
        );
        assert!(queue.is_empty());
    }

    #[test]
    fn queue_waits_for_a_future_earliest_start() {
        let mut queue = GpuJobQueue::new();
        let now = copenhagen_local_as_utc(2026, 1, 15, 9, 0, 0);
        let later = copenhagen_local_as_utc(2026, 1, 15, 11, 0, 0);
        queue.enqueue(GpuJob::new("later", "waits", now).with_earliest_start(later));

        assert_eq!(queue.dequeue_ready(now), None);
        assert_eq!(queue.next_release_at(now), Some(later));
        assert_eq!(
            queue.dequeue_ready(later).map(|job| job.id),
            Some("later".to_string())
        );
    }

    #[test]
    fn queue_outside_window_never_releases_even_past_earliest_start() {
        let mut queue = GpuJobQueue::new();
        let enqueued = copenhagen_local_as_utc(2026, 6, 1, 8, 30, 0);
        let closed = copenhagen_local_as_utc(2026, 6, 1, 23, 0, 0);
        queue.enqueue(GpuJob::new("job", "queued while closed", enqueued));
        assert_eq!(queue.dequeue_ready(closed), None);
        assert_eq!(queue.pending().count(), 1);
    }

    #[test]
    fn next_release_at_never_promises_a_closed_instant() {
        let mut queue = GpuJobQueue::new();
        let now = copenhagen_local_as_utc(2026, 1, 15, 9, 0, 0);
        let gate = copenhagen_local_as_utc(2026, 1, 15, 23, 30, 0);
        queue.enqueue(GpuJob::new("night", "gated after close", now).with_earliest_start(gate));

        let when = queue.next_release_at(now).expect("a job is queued");
        assert!(
            is_gpu_window_open(when),
            "a wake-up inside the closed band would wake onto nothing"
        );
        assert_eq!(when, copenhagen_local_as_utc(2026, 1, 16, 8, 0, 0));
        assert!(queue.clone().dequeue_ready(when).is_some());
    }

    #[test]
    fn next_release_at_wakes_for_the_earliest_releasable_job() {
        let mut queue = GpuJobQueue::new();
        let now = copenhagen_local_as_utc(2026, 1, 15, 9, 0, 0);
        let gate = copenhagen_local_as_utc(2026, 1, 15, 23, 30, 0);
        queue.enqueue(GpuJob::new("gated", "waits past close", now).with_earliest_start(gate));
        queue.enqueue(GpuJob::new("runnable", "due now", now));

        // The gated head cannot run until tomorrow, but dequeue_ready takes the runnable
        // job behind it today, so the wake-up must not be tomorrow.
        assert_eq!(queue.next_release_at(now), Some(now));
    }
}
