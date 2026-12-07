//! Minimal OHLCV CSV reader.
//!
//! Accepts the shapes an export actually arrives in — a header row naming the
//! columns, or the plain positional `date,open,high,low,close,volume` order —
//! and refuses anything that cannot be a real bar. The symbol comes from the
//! caller because the CLI asks for it explicitly; a stray `ticker` column in the
//! file must never decide where data is written.

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use lucina_trading_core::Bar;
use std::path::{Path, PathBuf};

/// Daily bars carry no clock time. Anchoring them at 08:00 UTC keeps the
/// Copenhagen calendar date identical all year (09:00 CET / 10:00 CEST) and
/// inside the GPU window, so a bar labelled 2024-01-05 is booked on the 5th.
pub const DAILY_BAR_HOUR_UTC: u32 = 8;

/// Why a file could not be read as market data.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CsvError {
    #[error("cannot read {path}: {message}")]
    Io { path: PathBuf, message: String },
    #[error("no data rows found")]
    Empty,
    #[error("header problem: {0}")]
    Header(String),
    #[error("line {line}: {reason}")]
    Line { line: usize, reason: String },
}

/// Columns the reader understands, matched case-insensitively on the header.
const TIME_NAMES: &[&str] = &["date", "time", "timestamp", "datetime", "dt"];
const CURRENCY_NAMES: &[&str] = &["currency", "ccy", "quote_currency"];
const PRICE_NAMES: &[(&str, &str)] = &[
    ("open", "open"),
    ("o", "open"),
    ("high", "high"),
    ("h", "high"),
    ("low", "low"),
    ("l", "low"),
    ("close", "close"),
    ("c", "close"),
    ("volume", "volume"),
    ("vol", "volume"),
    ("quantity", "volume"),
];

/// Read and parse a CSV file of bars for `symbol`.
pub fn read_bars(path: &Path, symbol: &str, currency: Option<&str>) -> Result<Vec<Bar>, CsvError> {
    let text = std::fs::read_to_string(path).map_err(|error| CsvError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    parse_bars(&text, symbol, currency)
}

/// Parse CSV text into ascending, de-duplicated bars.
///
/// `currency` labels rows the file does not carry a currency for. An archive
/// without a listing currency cannot price FX fees, so the caller decides.
pub fn parse_bars(text: &str, symbol: &str, currency: Option<&str>) -> Result<Vec<Bar>, CsvError> {
    if symbol.trim().is_empty() {
        return Err(CsvError::Header("symbol is empty".to_string()));
    }

    let mut bars: Vec<Bar> = Vec::new();
    let mut columns: Option<Columns> = None;
    let mut rows_seen = 0usize;

    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let fields: Vec<String> = split_csv_line(trimmed).into_iter().map(unquote).collect();

        if let Some(expected) = columns.as_ref() {
            if !expected.matches(&fields) {
                columns = Some(infer(&fields, line)?);
                continue;
            }
        } else {
            match infer(&fields, line) {
                Ok(found) => {
                    columns = Some(found);
                    continue;
                }
                Err(header_error) => {
                    // Not a header. Only fall back to the positional layout when the
                    // first field is genuinely a date; otherwise the file is malformed
                    // and saying so is more useful than inventing a column map.
                    let first = fields.first().map(String::as_str).unwrap_or("");
                    if parse_timestamp(first, line).is_err() {
                        return Err(header_error);
                    }
                    columns = Some(Columns::positional());
                }
            }
        }

        let found = columns
            .as_ref()
            .expect("columns are set before the first data row");
        let bar = bar_from_fields(found, &fields, symbol, currency, line)?;
        bars.push(bar);
        rows_seen += 1;
    }

    if rows_seen == 0 {
        return Err(CsvError::Empty);
    }

    bars.sort_by_key(|bar| bar.timestamp);
    // Last write wins for a repeated timestamp, matching MyBook upsert semantics.
    let mut deduped: Vec<Bar> = Vec::with_capacity(bars.len());
    for bar in bars {
        match deduped.last_mut() {
            Some(previous) if previous.timestamp == bar.timestamp => *previous = bar,
            _ => deduped.push(bar),
        }
    }
    Ok(deduped)
}

/// Field indices for one file shape. `usize::MAX` means "the file has no such column".
#[derive(Debug, Clone, PartialEq, Eq)]
struct Columns {
    time: usize,
    open: usize,
    high: usize,
    low: usize,
    close: usize,
    volume: usize,
    currency: usize,
    width: usize,
}

impl Columns {
    fn positional() -> Self {
        Self {
            time: 0,
            open: 1,
            high: 2,
            low: 3,
            close: 4,
            volume: 5,
            currency: usize::MAX,
            width: 6,
        }
    }

    fn matches(&self, fields: &[String]) -> bool {
        fields.len() >= self.width
    }

    fn get<'a>(
        &'a self,
        fields: &'a [String],
        index: usize,
        line: usize,
    ) -> Result<&'a str, CsvError> {
        fields
            .get(index)
            .map(String::as_str)
            .ok_or_else(|| CsvError::Line {
                line,
                reason: format!(
                    "expected at least {} columns, found {}",
                    self.width,
                    fields.len()
                ),
            })
    }
}

/// Read a header row and map the columns by name.
fn infer(fields: &[String], line: usize) -> Result<Columns, CsvError> {
    let mut columns = Columns {
        time: usize::MAX,
        open: usize::MAX,
        high: usize::MAX,
        low: usize::MAX,
        close: usize::MAX,
        volume: usize::MAX,
        currency: usize::MAX,
        width: fields.len(),
    };
    for (index, field) in fields.iter().enumerate() {
        let name = field.trim().to_ascii_lowercase();
        if TIME_NAMES.contains(&name.as_str()) {
            columns.time = index;
            continue;
        }
        if CURRENCY_NAMES.contains(&name.as_str()) {
            columns.currency = index;
            continue;
        }
        for (alias, target) in PRICE_NAMES {
            if name != *alias {
                continue;
            }
            match *target {
                "open" => columns.open = index,
                "high" => columns.high = index,
                "low" => columns.low = index,
                "close" => columns.close = index,
                "volume" => columns.volume = index,
                _ => {}
            }
            break;
        }
    }

    let missing: Vec<&str> = [
        (columns.time, "date"),
        (columns.open, "open"),
        (columns.high, "high"),
        (columns.low, "low"),
        (columns.close, "close"),
        (columns.volume, "volume"),
    ]
    .into_iter()
    .filter(|(index, _)| *index == usize::MAX)
    .map(|(_, name)| name)
    .collect();
    if !missing.is_empty() {
        return Err(CsvError::Header(format!(
            "no header row and no positional fit (line {line}): missing {}",
            missing.join(", ")
        )));
    }
    Ok(columns)
}

fn bar_from_fields(
    columns: &Columns,
    fields: &[String],
    symbol: &str,
    fallback_currency: Option<&str>,
    line: usize,
) -> Result<Bar, CsvError> {
    let timestamp = parse_timestamp(columns.get(fields, columns.time, line)?.trim(), line)?;
    let open = parse_price(columns.get(fields, columns.open, line)?, "open", line)?;
    let high = parse_price(columns.get(fields, columns.high, line)?, "high", line)?;
    let low = parse_price(columns.get(fields, columns.low, line)?, "low", line)?;
    let close = parse_price(columns.get(fields, columns.close, line)?, "close", line)?;
    let volume = parse_price(columns.get(fields, columns.volume, line)?, "volume", line)?;

    for (name, value) in [
        ("open", open),
        ("high", high),
        ("low", low),
        ("close", close),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(CsvError::Line {
                line,
                reason: format!("{name} must be a positive finite price, got {value}"),
            });
        }
    }
    if !volume.is_finite() || volume < 0.0 {
        return Err(CsvError::Line {
            line,
            reason: format!("volume must be a non-negative number, got {volume}"),
        });
    }
    if high < low {
        return Err(CsvError::Line {
            line,
            reason: format!("high {high} is below low {low}"),
        });
    }
    if high < open.max(close) {
        return Err(CsvError::Line {
            line,
            reason: format!("high {high} does not cover open {open} / close {close}"),
        });
    }
    if low > open.min(close) {
        return Err(CsvError::Line {
            line,
            reason: format!("low {low} does not cover open {open} / close {close}"),
        });
    }

    let currency = match columns.currency {
        usize::MAX => fallback_currency
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| value.to_ascii_uppercase()),
        index => fields
            .get(index)
            .map(|value| value.trim().to_ascii_uppercase())
            .filter(|value| !value.is_empty()),
    };

    Ok(Bar {
        symbol: symbol.trim().to_string(),
        timestamp,
        open,
        high,
        low,
        close,
        volume,
        currency,
    })
}

fn parse_price(field: &str, name: &str, line: usize) -> Result<f64, CsvError> {
    let cleaned = field
        .trim()
        .replace(',', "")
        .replace(' ', "")
        .trim_start_matches(['$', '€', '£'])
        .to_string();
    if cleaned.is_empty() {
        return Err(CsvError::Line {
            line,
            reason: format!("{name} is empty"),
        });
    }
    cleaned.parse::<f64>().map_err(|_| CsvError::Line {
        line,
        reason: format!("{name} is not a number: '{}'", field.trim()),
    })
}

/// Parse `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SS[±hh:mm]`, `YYYY-MM-DD HH:MM:SS` or a
/// unix epoch (seconds or milliseconds, as Trading 212 exports emit).
pub fn parse_timestamp(field: &str, line: usize) -> Result<DateTime<Utc>, CsvError> {
    let value = field.trim();
    let invalid = |reason: String| CsvError::Line {
        line,
        reason: format!("unparseable date '{value}': {reason}"),
    };

    if value.bytes().all(|byte| byte.is_ascii_digit()) && value.len() >= 10 {
        let seconds: i64 = value
            .parse()
            .map_err(|_| invalid("epoch value is out of range".to_string()))?;
        let seconds = if value.len() >= 13 {
            seconds / 1000
        } else {
            seconds
        };
        return Utc
            .timestamp_opt(seconds, 0)
            .single()
            .ok_or_else(|| invalid("epoch value is outside the supported range".to_string()));
    }

    if let Ok(moment) = DateTime::parse_from_rfc3339(value) {
        return Ok(moment.with_timezone(&Utc));
    }
    let date_part = value.replace('T', " ");
    if let Some((date, clock)) = date_part.split_once(' ') {
        let day = NaiveDate::parse_from_str(date, "%Y-%m-%d")
            .or_else(|_| NaiveDate::parse_from_str(date, "%Y/%m/%d"))
            .map_err(|_| invalid("expected a YYYY-MM-DD date".to_string()))?;
        let mut parts = clock.split(':');
        let hour = next_part(&mut parts).map_err(invalid)?.unwrap_or(0);
        let minute = next_part(&mut parts).map_err(invalid)?.unwrap_or(0);
        let second = next_part(&mut parts).map_err(invalid)?.unwrap_or(0);
        if hour > 23 || minute > 59 || second > 60 {
            return Err(invalid("time of day is out of range".to_string()));
        }
        return day
            .and_hms_opt(hour, minute, second)
            .map(|moment| moment.and_utc())
            .ok_or_else(|| invalid("time of day is out of range".to_string()));
    }
    let day = NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .or_else(|_| NaiveDate::parse_from_str(value, "%Y/%m/%d"))
        .map_err(|_| invalid("expected a YYYY-MM-DD date or a full timestamp".to_string()))?;
    day.and_hms_opt(DAILY_BAR_HOUR_UTC, 0, 0)
        .map(|moment| moment.and_utc())
        .ok_or_else(|| invalid("date is out of range".to_string()))
}

fn next_part<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Result<Option<u32>, String> {
    match parts.next() {
        None => Ok(None),
        Some(raw) => raw
            .split('.')
            .next()
            .unwrap_or(raw)
            .parse::<u32>()
            .map(Some)
            .map_err(|_| "time of day is not numeric".to_string()),
    }
}

/// Split on commas that sit outside double quotes.
fn split_csv_line(line: &str) -> Vec<&str> {
    let mut fields = Vec::new();
    let mut start = 0usize;
    let mut inside = false;
    for (index, byte) in line.bytes().enumerate() {
        match byte {
            b'"' => inside = !inside,
            b',' if !inside => {
                fields.push(&line[start..index]);
                start = index + 1;
            }
            _ => {}
        }
    }
    fields.push(&line[start..]);
    fields
}

fn unquote(field: &str) -> String {
    let trimmed = field.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn bar_at(timestamp: DateTime<Utc>, close: f64) -> Bar {
        Bar {
            symbol: "VWCEd_EQ".to_string(),
            timestamp,
            open: close,
            high: close + 0.5,
            low: close - 0.5,
            close,
            volume: 100_000.0,
            currency: Some("EUR".to_string()),
        }
    }

    #[test]
    fn positional_rows_need_no_header() {
        let text =
            "2024-01-02,100.0,102.0,99.0,101.5,250000\n2024-01-03,101.5,103.0,99.5,100.0,300000\n";
        let bars = parse_bars(text, "VWCEd_EQ", None).unwrap();
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].symbol, "VWCEd_EQ");
        assert_eq!(bars[0].close, 101.5);
        assert_eq!(bars[1].open, 101.5);
    }

    #[test]
    fn a_daily_bar_is_anchored_inside_the_gpu_window() {
        let bars = parse_bars("2024-01-02,1,1,1,1,1\n", "SAPd_EQ", None).unwrap();
        let expected = Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap();
        assert_eq!(bars[0].timestamp, expected);
        assert!(lucina_trading_core::is_gpu_window_open(bars[0].timestamp));
    }

    #[test]
    fn header_names_set_the_column_order() {
        let text = "\"Timestamp\",\"Volume\",\"Low\",\"Close\",\"High\",\"Open\"\n2024-01-02T09:30:00Z,250000,99.0,101.5,102.0,100.0\n";
        let bars = parse_bars(text, "VWCEd_EQ", None).unwrap();
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0].open, 100.0);
        assert_eq!(bars[0].high, 102.0);
        assert_eq!(bars[0].low, 99.0);
        assert_eq!(bars[0].close, 101.5);
        assert_eq!(bars[0].volume, 250_000.0);
        assert_eq!(
            bars[0].timestamp,
            Utc.with_ymd_and_hms(2024, 1, 2, 9, 30, 0).unwrap()
        );
    }

    #[test]
    fn out_of_order_rows_are_sorted_and_duplicates_collapse() {
        let later = bar_at(Utc.with_ymd_and_hms(2024, 1, 3, 8, 0, 0).unwrap(), 101.0);
        let earlier = bar_at(Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap(), 100.0);
        let mut rewritten = earlier.clone();
        rewritten.close = 100.25;
        let text = format!(
            "{},{},{},{},{},{}\n{},{},{},{},{},{}\n{},{},{},{},{},{}\n",
            "2024-01-03",
            later.open,
            later.high,
            later.low,
            later.close,
            later.volume,
            "2024-01-02",
            earlier.open,
            earlier.high,
            earlier.low,
            earlier.close,
            earlier.volume,
            "2024-01-02",
            rewritten.open,
            rewritten.high,
            rewritten.low,
            rewritten.close,
            rewritten.volume,
        );
        let bars = parse_bars(&text, "VWCEd_EQ", None).unwrap();
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].close, 100.25, "the last row for a day wins");
        assert_eq!(bars[1].close, 101.0);
        assert!(bars[0].timestamp < bars[1].timestamp);
    }

    #[test]
    fn epoch_milliseconds_and_offsets_are_understood() {
        assert_eq!(
            parse_timestamp("1704182400000", 1).unwrap(),
            Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap()
        );
        assert_eq!(
            parse_timestamp("1704182400", 1).unwrap(),
            Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap()
        );
        assert_eq!(
            parse_timestamp("2024-01-02T10:00:00+02:00", 1).unwrap(),
            Utc.with_ymd_and_hms(2024, 1, 2, 8, 0, 0).unwrap()
        );
        assert_eq!(
            parse_timestamp("2024-01-02 10:00", 1).unwrap(),
            Utc.with_ymd_and_hms(2024, 1, 2, 10, 0, 0).unwrap()
        );
    }

    #[test]
    fn a_bad_number_names_the_line_that_broke() {
        let text =
            "2024-01-02,100.0,102.0,99.0,101.5,250000\n2024-01-03,101.5,abc,100.0,100.0,300000\n";
        let error = parse_bars(text, "VWCEd_EQ", None).unwrap_err();
        assert_eq!(
            error,
            CsvError::Line {
                line: 2,
                reason: "high is not a number: 'abc'".to_string()
            }
        );
    }

    #[test]
    fn impossible_candles_are_refused() {
        let inverted = "2024-01-02,100.0,90.0,99.0,101.5,250000\n";
        assert!(parse_bars(inverted, "VWCEd_EQ", None)
            .unwrap_err()
            .to_string()
            .contains("is below low"));

        let narrow = "2024-01-02,100.0,102.0,99.0,105.0,250000\n";
        assert!(parse_bars(narrow, "VWCEd_EQ", None)
            .unwrap_err()
            .to_string()
            .contains("does not cover"));

        let negative = "2024-01-02,100.0,102.0,-99.0,101.5,250000\n";
        assert!(parse_bars(negative, "VWCEd_EQ", None)
            .unwrap_err()
            .to_string()
            .contains("positive finite price"));

        let nan = "2024-01-02,100.0,102.0,99.0,NaN,250000\n";
        assert!(parse_bars(nan, "VWCEd_EQ", None).is_err());
    }

    #[test]
    fn blank_lines_and_comments_are_skipped() {
        let text = "# exported by the exchange\n\n2024-01-02,100.0,102.0,99.0,101.5,250000\n\n";
        assert_eq!(parse_bars(text, "VWCEd_EQ", None).unwrap().len(), 1);
    }

    #[test]
    fn thousands_separators_and_currency_signs_are_tolerated() {
        let text = "2024-01-02,$1 000.50,1020.0,990.0,1015.0,\"250,000\"\n";
        let bars = parse_bars(text, "VWCEd_EQ", None).unwrap();
        assert_eq!(bars[0].open, 1000.5);
        assert_eq!(bars[0].volume, 250_000.0);
    }

    #[test]
    fn an_empty_file_is_an_error_not_zero_bars() {
        assert_eq!(
            parse_bars("", "VWCEd_EQ", None).unwrap_err(),
            CsvError::Empty
        );
        assert_eq!(
            parse_bars("date,open,high,low,close,volume\n", "VWCEd_EQ", None).unwrap_err(),
            CsvError::Empty
        );
    }

    #[test]
    fn a_header_without_every_column_is_refused() {
        let error = parse_bars("date,close\n2024-01-02,101.5\n", "VWCEd_EQ", None).unwrap_err();
        assert!(matches!(error, CsvError::Header(_)), "{error:?}");
    }

    #[test]
    fn crlf_line_endings_parse() {
        let text = "2024-01-02,100.0,102.0,99.0,101.5,250000\r\n2024-01-03,101.5,103.0,99.5,100.0,300000\r\n";
        assert_eq!(parse_bars(text, "VWCEd_EQ", None).unwrap().len(), 2);
    }

    #[test]
    fn a_currency_column_wins_over_the_caller_fallback() {
        let text =
            "date,open,high,low,close,volume,currency\n2024-01-02,100,102,99,101.5,250000,sek\n";
        let bars = parse_bars(text, "Novo-B_EQ", Some("EUR")).unwrap();
        assert_eq!(bars[0].currency.as_deref(), Some("SEK"));

        let bare = "2024-01-02,100.0,102.0,99.0,101.5,250000\n";
        assert_eq!(
            parse_bars(bare, "Novo-B_EQ", Some("dkk")).unwrap()[0]
                .currency
                .as_deref(),
            Some("DKK")
        );
        assert_eq!(
            parse_bars(bare, "Novo-B_EQ", None).unwrap()[0].currency,
            None
        );
    }

    #[test]
    fn an_empty_symbol_is_refused() {
        assert!(parse_bars("2024-01-02,1,1,1,1,1\n", " ", None).is_err());
    }

    #[test]
    fn reads_from_disk_and_reports_the_path() {
        let dir = tempfile::TempDir::new().unwrap();
        let good = dir.path().join("bars.csv");
        std::fs::write(&good, "2024-01-02,100.0,102.0,99.0,101.5,250000\n").unwrap();
        assert_eq!(read_bars(&good, "VWCEd_EQ", None).unwrap().len(), 1);

        let missing = dir.path().join("absent.csv");
        let error = read_bars(&missing, "VWCEd_EQ", None).unwrap_err();
        assert!(matches!(error, CsvError::Io { path, .. } if path == missing));
    }
}
