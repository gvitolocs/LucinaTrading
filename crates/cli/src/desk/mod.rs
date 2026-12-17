//! `lucina-trading desk` — Lucina proposes, the owner approves, then (and only
//! then) an order.
//!
//! The desk is a loopback HTTP service built from the pieces the command line
//! already uses: the meter and the rule registry for a proposal's rationale, the
//! risk engine for its decision, MyBook for the bars, the journal for the record
//! and the broker adapters for the venue. Nothing here invents a new price
//! source, a new limit or a new order path.
//!
//! Three rules hold the design together:
//!
//! * an order leaves this process on exactly one path, the confirm route, and
//!   that path places at most once per proposal;
//! * a venue is `live` only when the owner's policy says so and the risk engine
//!   agrees, so a paper venue answers `409` to an approval instead of faking a
//!   fill;
//! * every route but `GET /plugin.json` and `GET /health` demands a token read
//!   from a file that only the running user can read.

pub mod api;
pub mod proposals;
pub mod venues;

use std::collections::HashMap;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use axum::http::HeaderMap;
use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use serde_json::{json, Value};
use tokio::net::TcpListener;

use lucina_trading_broker::LiveAuthorization;
use lucina_trading_core::{CapitalPolicy, RiskEngine};
use lucina_trading_storage::{DeskProposal, Journal, JournalError, WatchlistItem};

use crate::commands::{Paths, Rendered};
use crate::serve;

pub use venues::Venues;

/// How many orders one UTC day may place, however many the owner approves.
pub const MAX_PLACED_PER_UTC_DAY: u32 = 10;
/// An answer the owner has not given stops being answerable after six hours.
pub const PROPOSAL_TTL: Duration = Duration::from_secs(6 * 3600);
/// A confirm code is valid for one minute and is spent on first use.
pub const CONFIRM_TTL: Duration = Duration::from_secs(60);
/// Wrong codes the owner may spend on one approval before it is cleared, so a code
/// guessed at in a loop cannot keep probing a proposal that is already approved.
pub const MAX_WRONG_CODES: u32 = 3;
/// The proposer looks for a new daily bar every fifteen minutes.
pub const REFRESH_EVERY: Duration = Duration::from_secs(15 * 60);
/// Every proposal carries this, because no proposal is advice.
pub const DISCLAIMER: &str = "A statistical reading of past prices, not advice.";
/// The header the plugin page sends; the only credential this service accepts.
pub const TOKEN_HEADER: &str = "x-lucina-plugin-token";
/// Shortest token the desk will run with.
pub const TOKEN_MIN_BYTES: usize = 32;
/// Cap on one request's headers plus body, so a client cannot grow the process.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// Requests are answered within this window or dropped.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
/// The page the desk serves, owned by the desk's front end and embedded verbatim.
pub const DESK_PAGE: &str = include_str!("../../assets/desk.html");

/// The plugin manifest, served without a token so the host can discover it.
pub fn plugin_manifest() -> Value {
    json!({
        "id": "lucina-trading",
        "name": "Trading",
        "version": env!("CARGO_PKG_VERSION"),
        "description": "Lucina's trading desk: meter, signals, proposals you approve.",
        "ui": "/ui/",
        "api": "/api",
    })
}

// ---------------------------------------------------------------------------
// The token file
// ---------------------------------------------------------------------------

/// The shared secret every authenticated route demands.
///
/// The file is read once, at start-up, and every later comparison is against the
/// bytes held here — never against the file on disk, so a token changed under a
/// running desk cannot silently split one answer from the next.
#[derive(Debug, Clone)]
pub struct Token {
    bytes: Vec<u8>,
}

impl Token {
    /// Read the token file, or refuse.
    ///
    /// The file must exist, be a regular file — and not a symbolic link to one —
    /// carry mode `0600`, be owned by the user this process runs as, and hold at
    /// least [`TOKEN_MIN_BYTES`] bytes. Anything else is a refusal to start rather
    /// than a weaker rule: a world readable token on a loopback port is a token
    /// every other account on the machine holds, and loopback is not a secret.
    ///
    /// The metadata is read with `symlink_metadata` so the link itself is what is
    /// inspected. Following it would let a token live anywhere on the machine and
    /// be swapped under a running desk by whoever owns the far end of the link.
    pub fn load(path: &Path) -> Result<Self> {
        let metadata = std::fs::symlink_metadata(path).with_context(|| {
            format!(
                "cannot read the token file {}: the desk needs one that exists, is a regular \
                 file, has mode 0600 and is owned by the running user",
                path.display()
            )
        })?;
        if !metadata.is_file() {
            return Err(anyhow!(
                "the token file {} is not a regular file",
                path.display()
            ));
        }
        verify_owner(&metadata, path)?;
        let raw = std::fs::read(path)
            .with_context(|| format!("cannot read the token file {}", path.display()))?;
        if raw.len() < TOKEN_MIN_BYTES {
            return Err(anyhow!(
                "the token file {} holds {} bytes, it must hold at least {TOKEN_MIN_BYTES}",
                path.display(),
                raw.len()
            ));
        }
        let text = String::from_utf8(raw)
            .with_context(|| format!("the token file {} is not valid UTF-8", path.display()))?;
        let token = text.trim();
        if token.is_empty() {
            return Err(anyhow!(
                "the token file {} holds nothing but whitespace",
                path.display()
            ));
        }
        Ok(Self {
            bytes: token.as_bytes().to_vec(),
        })
    }

    /// Whether `presented` is this token. Constant time in the token's length:
    /// the comparison never returns early on the first differing byte.
    pub fn accepts(&self, presented: &str) -> bool {
        constant_time_eq(self.bytes.as_slice(), presented.trim().as_bytes())
    }

    /// The bytes compared against, for the start-up report and the tests.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Byte comparison that takes the same number of steps for equal and unequal
/// inputs of the same length, and for lengths that differ only in their last
/// digit. The length itself is folded into the result rather than tested up
/// front, so a caller learns nothing about the secret's size from the timing.
///
/// The accumulator is a `usize`, not a `u8`: truncating the length difference to
/// a byte would let two inputs whose lengths differ by a multiple of 256 compare
/// equal, and a 288 byte token would then be accepted for a 32 byte secret.
pub fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let mut difference = (left.len() ^ right.len()) as usize;
    for index in 0..left.len().max(right.len()) {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        difference |= (a ^ b) as usize;
    }
    difference == 0
}

/// The token a request presented in its header, or nothing at all.
///
/// Every authenticated surface — the desk and the compute server — reads its
/// credential this way, so the header name and the constant-time comparison behind it
/// live in one place and cannot drift apart.
pub fn presented_token(headers: &HeaderMap) -> &str {
    headers
        .get(TOKEN_HEADER)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
}

/// The refusal every authenticated route answers with when no token was presented.
pub fn unauthorized() -> DeskError {
    DeskError::new(
        401,
        "unauthorized",
        format!(
            "this route needs the {} header holding the token the operator's token file \
             carries",
            TOKEN_HEADER.to_ascii_uppercase()
        ),
    )
}

/// The uid this process runs as. Read from the kernel rather than guessed, so a
/// desk started under `sudo` verifies the file against the effective user.
#[cfg(unix)]
fn running_uid() -> Result<u32> {
    let status = std::fs::read_to_string("/proc/self/status")
        .context("cannot read /proc/self/status to learn which user this desk runs as")?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let first = rest.split_whitespace().next().ok_or_else(|| {
                anyhow!("/proc/self/status carries a Uid line with no number in it")
            })?;
            return first
                .parse::<u32>()
                .with_context(|| format!("/proc/self/status Uid is not a number: {first}"));
        }
    }
    Err(anyhow!(
        "/proc/self/status carries no Uid line, so the token file's owner cannot be verified"
    ))
}

#[cfg(unix)]
fn verify_owner(metadata: &std::fs::Metadata, path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let mode = metadata.mode() & 0o777;
    if mode != 0o600 {
        return Err(anyhow!(
            "the token file {} has mode {mode:o}, it must be 0600: run \
             `chmod 600 {}`",
            path.display(),
            path.display()
        ));
    }
    let owner = metadata.uid();
    let running = running_uid()?;
    if owner != running {
        return Err(anyhow!(
            "the token file {} is owned by uid {owner}, not by the running uid {running}",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_owner(_metadata: &std::fs::Metadata, path: &Path) -> Result<()> {
    Err(anyhow!(
        "the desk cannot verify the owner of the token file {} on this platform",
        path.display()
    ))
}

/// Unbiased bytes from the operating system, for proposal ids and confirm codes.
///
/// Read from `/dev/urandom` rather than from a clock: a code an attacker could
/// predict from the time is not a second factor, and the desk places real orders
/// behind it.
pub fn random_bytes(length: usize) -> Result<Vec<u8>> {
    let mut file = std::fs::File::open("/dev/urandom")
        .context("cannot open /dev/urandom, so no confirm code can be made unpredictable")?;
    let mut out = vec![0u8; length];
    file.read_exact(&mut out)
        .context("cannot read /dev/urandom")?;
    Ok(out)
}

/// A fresh opaque identifier.
pub fn new_id(prefix: &str) -> Result<String> {
    let bytes = random_bytes(12)?;
    Ok(format!("{prefix}-{}", hex(&bytes)))
}

/// A six digit confirm code.
pub fn new_confirm_code() -> Result<String> {
    let bytes = random_bytes(8)?;
    let array: [u8; 8] = bytes
        .as_slice()
        .try_into()
        .context("eight bytes make an array")?;
    Ok(format!("{:06}", u64::from_be_bytes(array) % 1_000_000))
}

pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// The policy, and the one table the policy type does not know
// ---------------------------------------------------------------------------

/// What the desk read out of the owner's policy file.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedPolicy {
    pub policy: CapitalPolicy,
    /// `[venues.bitvavo] operator_id`, the integer Bitvavo demands on every order.
    pub bitvavo_operator_id: Option<i64>,
}

/// Parse the policy, taking the desk's own `[venues]` table out first.
///
/// `CapitalPolicy` denies unknown fields on purpose, and it is not the desk's to
/// widen: the same file is read by `status`, `serve` and every command. The venue
/// table is therefore lifted out here, read, and removed before the policy type
/// sees the document.
pub fn load_policy(path: &Path) -> Result<LoadedPolicy> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read the policy file {}", path.display()))?;
    let mut document: toml::Value = toml::from_str(&text)
        .map_err(|error| anyhow!("cannot parse the policy file {}: {error}", path.display()))?;
    let operator_id = match document
        .get("venues")
        .and_then(|venues| venues.get("bitvavo"))
        .and_then(|entry| entry.get("operator_id"))
    {
        None => None,
        Some(toml::Value::Integer(value)) => Some(*value),
        Some(other) => {
            return Err(anyhow!(
                "[venues.bitvavo] operator_id must be an integer, got {other}"
            ))
        }
    };
    if let Some(table) = document.as_table_mut() {
        table.remove("venues");
    }
    let remainder = toml::to_string(&document)
        .map_err(|error| anyhow!("cannot re-read the policy file {}: {error}", path.display()))?;
    let policy = CapitalPolicy::from_toml(&remainder)
        .map_err(|error| anyhow!("cannot parse the policy file {}: {error}", path.display()))?;
    Ok(LoadedPolicy {
        policy,
        bitvavo_operator_id: operator_id,
    })
}

// ---------------------------------------------------------------------------
// The desk
// ---------------------------------------------------------------------------

/// A refusal the API answers with a status, a code and a message.
///
/// Every error body this service sends is `{"error":{"code","message"}}`, so the
/// refusal carries its own status and the route never has to guess one.
#[derive(Debug, Clone)]
pub struct DeskError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl DeskError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, "bad_request", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found", message)
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self::new(409, "conflict", message)
    }

    pub fn internal(message: impl std::fmt::Display) -> Self {
        Self::new(500, "internal", message.to_string())
    }

    /// The body the contract demands, whatever the status.
    pub fn value(&self) -> Value {
        json!({ "error": { "code": self.code, "message": self.message } })
    }
}

impl From<anyhow::Error> for DeskError {
    fn from(error: anyhow::Error) -> Self {
        Self::internal(error.to_string())
    }
}

impl std::fmt::Display for DeskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.code)
    }
}

/// What `lucina-trading desk` needs, already parsed from the command line.
#[derive(Debug, Clone)]
pub struct DeskConfig {
    pub policy_path: PathBuf,
    pub bind: String,
    pub token_file: PathBuf,
    pub secrets_dir: Option<PathBuf>,
    pub paths: Paths,
    /// The paper engine's state file, when the operator named one.
    pub paper_state: Option<PathBuf>,
    /// The paper engine's thinking log, when the operator named one.
    pub paper_log: Option<PathBuf>,
    pub allow_non_loopback: bool,
    pub json: bool,
}

/// A file sitting beside a directory: `<mybook>/../paper-auto-state.json`. The paper
/// engine keeps its state next to the archive rather than inside it, so a broken
/// archive never takes the engine's memory with it.
fn beside(directory: &Path, name: &str) -> PathBuf {
    directory
        .parent()
        .map(|parent| parent.join(name))
        .unwrap_or_else(|| PathBuf::from(name))
}

/// The state that outlives one request: the journal, the watchlist and the daily
/// bars the proposer has already proposed on.
struct Store {
    journal: Journal,
    watchlist: Vec<WatchlistItem>,
    last_bar: HashMap<String, NaiveDate>,
}

/// One desk process: the policy it enforces, the venues it may trade on, the
/// record it keeps and the token it demands.
pub struct Desk {
    policy: CapitalPolicy,
    engine: RiskEngine,
    token: Arc<Token>,
    venues: Venues,
    store: Arc<Mutex<Store>>,
    /// One placement at a time, across every connection and every proposal.
    placement: tokio::sync::Mutex<()>,
    bind_addr: SocketAddr,
    paths: Paths,
    /// The paper engine's state and thinking log, resolved once so `GET
    /// /api/paper-auto` never has to guess where they live.
    paper_state: PathBuf,
    paper_log: PathBuf,
}

impl Desk {
    /// Build the desk, refusing to start on anything the operator has not set up.
    pub fn new(config: &DeskConfig) -> Result<Self> {
        let token = Token::load(&config.token_file)?;
        let bind_addr = serve::authorize_bind(&config.bind, config.allow_non_loopback)
            .map_err(|error| anyhow!("desk: {error}"))?;
        let LoadedPolicy {
            policy,
            bitvavo_operator_id,
        } = load_policy(&config.policy_path)?;
        let engine = RiskEngine::new(policy.clone());
        let authorization = LiveAuthorization::from_engine(&engine).ok();
        let venues = venues::build(
            &policy,
            authorization,
            bitvavo_operator_id,
            config.secrets_dir.as_deref(),
        )?;
        Self::assemble(config, token, bind_addr, policy, engine, venues)
    }

    /// The same desk over venues a test already built, so a placement can be aimed
    /// at a local mock server and counted. Nothing outside `#[cfg(test)]` calls it.
    #[cfg(test)]
    pub fn new_mocked(config: &DeskConfig, venues: Venues) -> Result<Self> {
        let token = Token::load(&config.token_file)?;
        let bind_addr = serve::authorize_bind(&config.bind, config.allow_non_loopback)
            .map_err(|error| anyhow!("desk: {error}"))?;
        let LoadedPolicy { policy, .. } = load_policy(&config.policy_path)?;
        let engine = RiskEngine::new(policy.clone());
        Self::assemble(config, token, bind_addr, policy, engine, venues)
    }

    /// Everything the desk keeps after its policy, token, bind and venues are known.
    fn assemble(
        config: &DeskConfig,
        token: Token,
        bind_addr: SocketAddr,
        policy: CapitalPolicy,
        engine: RiskEngine,
        venues: Venues,
    ) -> Result<Self> {
        let journal_path = config.paths.journal_path();
        let journal = Journal::open(&journal_path)
            .with_context(|| format!("cannot open the journal {}", journal_path.display()))?;
        let watchlist = journal.load_watchlist()?;
        let mybook_root = config.paths.mybook().root().to_path_buf();
        Ok(Self {
            engine,
            policy,
            token: Arc::new(token),
            venues,
            store: Arc::new(Mutex::new(Store {
                journal,
                watchlist,
                last_bar: HashMap::new(),
            })),
            placement: tokio::sync::Mutex::new(()),
            bind_addr,
            paths: config.paths.clone(),
            paper_state: config
                .paper_state
                .clone()
                .unwrap_or_else(|| beside(&mybook_root, crate::paper_auto::STATE_FILE_NAME)),
            paper_log: config
                .paper_log
                .clone()
                .unwrap_or_else(|| beside(&mybook_root, crate::paper_auto::THINKING_LOG_NAME)),
        })
    }

    pub fn policy(&self) -> &CapitalPolicy {
        &self.policy
    }

    pub fn engine(&self) -> &RiskEngine {
        &self.engine
    }

    pub fn venues(&self) -> &Venues {
        &self.venues
    }

    pub fn paths(&self) -> &Paths {
        &self.paths
    }

    pub fn book(&self) -> lucina_trading_storage::MyBook {
        self.paths.mybook()
    }

    /// The paper engine's state file, read by `GET /api/paper-auto`.
    pub fn paper_state(&self) -> &Path {
        &self.paper_state
    }

    /// The paper engine's thinking log, whose last lines the same route answers.
    pub fn paper_log(&self) -> &Path {
        &self.paper_log
    }

    pub fn bind_addr(&self) -> SocketAddr {
        self.bind_addr
    }

    pub fn token(&self) -> &Token {
        &self.token
    }

    /// The mutex every placement takes, so two approvals can never place together.
    pub fn placement(&self) -> &tokio::sync::Mutex<()> {
        &self.placement
    }

    /// Run one journal operation inside a short critical section.
    ///
    /// The journal is a SQLite connection and `Journal` is not `Sync`, so it is
    /// shared behind a mutex. The section never spans an `.await`: a database that
    /// is slow must not hold up the runtime that answers every other request.
    ///
    /// The journal's own error becomes an `anyhow::Error` here, which every caller
    /// that answers over HTTP turns into a refusal with `DeskError::internal`.
    pub fn with_journal<T>(
        &self,
        work: impl FnOnce(&Journal) -> std::result::Result<T, JournalError>,
    ) -> Result<T> {
        let store = self
            .store
            .lock()
            .map_err(|_| anyhow!("the desk store is poisoned"))?;
        work(&store.journal).map_err(anyhow::Error::new)
    }

    /// The watchlist, in the order the owner wrote it.
    pub fn watchlist(&self) -> Vec<WatchlistItem> {
        self.store
            .lock()
            .map(|store| store.watchlist.clone())
            .unwrap_or_default()
    }

    /// Replace the watchlist, in the journal and in memory together.
    pub fn set_watchlist(&self, items: &[WatchlistItem]) -> Result<()> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow!("the desk store is poisoned"))?;
        store.journal.replace_watchlist(items)?;
        store.watchlist = items.to_vec();
        Ok(())
    }

    /// Record the daily bar the proposer has last proposed on, and say whether this
    /// one is new. The timer only proposes when it is.
    pub fn note_bar(&self, symbol: &str, day: NaiveDate) -> bool {
        let mut store = match self.store.lock() {
            Ok(store) => store,
            Err(_) => return false,
        };
        match store.last_bar.get(symbol) {
            Some(seen) if *seen == day => false,
            _ => {
                store.last_bar.insert(symbol.to_string(), day);
                true
            }
        }
    }
}

/// The proposer's timer. Every [`REFRESH_EVERY`] it lets the expired proposals go,
/// refreshes each watchlist item's bars through the ingest paths, and proposes on
/// the items whose daily bar is new — once per bar, never once per tick.
async fn timer(desk: Arc<Desk>) {
    loop {
        tokio::time::sleep(REFRESH_EVERY).await;
        if let Err(error) = proposals::tick(&desk, Utc::now()).await {
            eprintln!("warn: desk: the proposer tick failed: {error}");
        }
    }
}

/// `lucina-trading desk`: bind the surface and run until the process is stopped.
pub async fn run(config: DeskConfig) -> Result<Rendered> {
    let desk = Arc::new(Desk::new(&config)?);
    let listener = TcpListener::bind(desk.bind_addr())
        .await
        .with_context(|| format!("cannot bind {}", desk.bind_addr()))?;
    let bound = listener
        .local_addr()
        .context("the bound address cannot be read back")?;

    if !config.json {
        announce(&config, &desk, bound);
    }

    let surface = api::serve_http(listener, Arc::clone(&desk));
    let timer = timer(Arc::clone(&desk));
    tokio::select! {
        () = timer => {}
        served = surface => served?,
    }

    Ok(Rendered {
        value: json!({
            "command": "desk",
            "bind": bound.to_string(),
            "watchlist": desk.watchlist().len(),
        }),
        lines: vec![format!("stopped         desk on {bound}")],
    })
}

/// What the operator sees before the first request lands. Nothing here names a
/// key, a secret or a signature.
fn announce(config: &DeskConfig, desk: &Desk, bound: SocketAddr) {
    println!(
        "serving       the trading desk on {bound}: proposals the owner approves, orders the \
         owner confirms"
    );
    println!("policy        {}", config.policy_path.display());
    println!(
        "storage       journal {} · mybook {}",
        config.paths.journal_path().display(),
        if desk.book().check_health().available {
            "writable"
        } else {
            "unavailable"
        },
    );
    println!(
        "token         {} · {} bytes, mode 0600, owned by the running user",
        config.token_file.display(),
        desk.token().bytes().len()
    );
    for venue in desk.venues().all() {
        let note = match &venue.note {
            Some(note) => format!(" — {note}"),
            None => String::new(),
        };
        println!(
            "venue         {} · {}{note}",
            venue.name,
            venue.mode.as_str()
        );
    }
    println!(
        "watchlist     {} item(s) · at most {MAX_PLACED_PER_UTC_DAY} orders per UTC day",
        desk.watchlist().len()
    );
    for proposal in sending_proposals(desk) {
        println!(
            "sending       {} · {} · {} — the desk stopped while sending: check open orders",
            proposal.symbol, proposal.venue, proposal.side
        );
    }
    println!(
        "note          no route moves money between accounts; an approval places nothing until \
         the owner confirms with a code"
    );
}

/// The proposals the desk stopped on with an order in flight, read by the same query
/// the owner's page uses. They are announced and left alone: no path moves a
/// `sending` proposal on, so the owner reconciles each one from the open orders
/// instead of the desk sending it a second time.
fn sending_proposals(desk: &Desk) -> Vec<DeskProposal> {
    match proposals::list(desk, Some("sending"), proposals::PROPOSAL_PAGE) {
        Ok(found) => found,
        Err(error) => {
            eprintln!("warn: desk: the sending proposals could not be read: {error}");
            Vec::new()
        }
    }
}

/// Start of the current UTC day, the boundary the daily cap counts across.
pub fn start_of_utc_day(now: DateTime<Utc>) -> DateTime<Utc> {
    now.date_naive().and_time(NaiveTime::MIN).and_utc()
}

/// The moment `span` after `now`. The desk's spans are hours and minutes, so a
/// conversion that cannot represent them is a bug rather than a fallback.
pub fn later(now: DateTime<Utc>, span: Duration) -> DateTime<Utc> {
    let delta = chrono::TimeDelta::from_std(span)
        .expect("the desk's spans are hours and minutes, which a chrono delta holds");
    now + delta
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temporary directory")
    }

    /// A token file the desk will accept: regular, 0600, owned by us, long enough.
    fn good_token(directory: &Path) -> PathBuf {
        let path = directory.join("desk-token");
        std::fs::write(&path, "0123456789abcdef0123456789abcdef\n").expect("the token writes");
        set_mode(&path, 0o600);
        path
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
            .expect("the mode applies");
    }

    #[cfg(not(unix))]
    fn set_mode(_path: &Path, _mode: u32) {}

    #[test]
    fn the_token_file_is_read_when_it_is_regular_private_and_owned() {
        let scratch = dir();
        let token = Token::load(&good_token(scratch.path())).expect("the token loads");
        assert_eq!(token.bytes().len(), 32);
        assert!(token.accepts("0123456789abcdef0123456789abcdef"));
        assert!(token.accepts(" 0123456789abcdef0123456789abcdef "));
        assert!(!token.accepts("0123456789abcdef0123456789abcde"));
        assert!(!token.accepts(""));
    }

    #[test]
    fn a_missing_token_file_refuses_the_desk() {
        let scratch = dir();
        let missing = scratch.path().join("nope");
        let error = Token::load(&missing).expect_err("a missing file is refused");
        assert!(
            error.to_string().contains("token file"),
            "the refusal names the token file: {error}"
        );
    }

    #[test]
    fn a_directory_is_not_a_token_file() {
        let scratch = dir();
        let error = Token::load(scratch.path()).expect_err("a directory is refused");
        assert!(error.to_string().contains("not a regular file"));
    }

    /// A link to a good file is not a good file. The desk inspects the link
    /// itself, so a token cannot be moved or swapped somewhere else on the
    /// machine and still be read as the owner's.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_token_file_refuses_the_desk() {
        let scratch = dir();
        let real = good_token(scratch.path());
        let link = scratch.path().join("link-token");
        std::os::unix::fs::symlink(&real, &link).expect("the link is made");
        let error = Token::load(&link).expect_err("a symbolic link is refused");
        assert!(
            error.to_string().contains("not a regular file"),
            "the refusal says so: {error}"
        );
    }

    #[test]
    fn a_world_readable_token_file_refuses_the_desk() {
        let scratch = dir();
        let path = good_token(scratch.path());
        set_mode(&path, 0o644);
        let error = Token::load(&path).expect_err("mode 0644 is refused");
        assert!(error.to_string().contains("0600"), "{error}");
    }

    #[test]
    fn a_short_token_file_refuses_the_desk() {
        let scratch = dir();
        let path = scratch.path().join("short");
        std::fs::write(&path, "too short").expect("the file writes");
        set_mode(&path, 0o600);
        let error = Token::load(&path).expect_err("a short file is refused");
        assert!(
            error.to_string().contains(&TOKEN_MIN_BYTES.to_string()),
            "the refusal names the minimum: {error}"
        );
    }

    #[test]
    fn a_token_file_of_only_whitespace_refuses_the_desk() {
        let scratch = dir();
        let path = scratch.path().join("blank");
        std::fs::write(&path, " ".repeat(TOKEN_MIN_BYTES)).expect("the file writes");
        set_mode(&path, 0o600);
        let error = Token::load(&path).expect_err("whitespace is not a token");
        assert!(error.to_string().contains("whitespace"), "{error}");
    }

    #[test]
    fn the_comparison_takes_the_same_steps_for_a_near_miss() {
        let left = b"0123456789abcdef0123456789abcdef";
        // One byte differs in the middle and one in the last position: neither is
        // found sooner than the other, which is the point of the fold.
        let mut middle = left.to_vec();
        middle[8] ^= 0x01;
        let mut last = left.to_vec();
        last[31] ^= 0x01;
        assert!(!constant_time_eq(left, &middle));
        assert!(!constant_time_eq(left, &last));
        assert!(constant_time_eq(left, left));
        // A different length is reported without a short-circuit on the first byte.
        assert!(!constant_time_eq(left, &left[..31]));
        assert!(!constant_time_eq(b"", b"x"));
    }

    /// A length difference that is a multiple of 256 used to fold away once the
    /// difference was truncated to a byte. Padding the secret with NUL bytes is
    /// what pins it: the byte fold sees nothing there, so only the lengths can
    /// tell the two apart, and 32 against 288 truncates to zero.
    #[test]
    fn a_token_padded_by_a_multiple_of_256_bytes_is_refused() {
        let scratch = dir();
        let token = Token::load(&good_token(scratch.path())).expect("the token loads");
        let secret = std::str::from_utf8(token.bytes())
            .expect("the token is UTF-8")
            .to_string();
        assert_eq!(secret.len(), 32);

        let padded = format!("{secret}{}", "\0".repeat(256));
        assert_eq!(padded.len(), 32 + 256);
        assert!(!token.accepts(&padded), "a longer token is not the owner's");
        assert!(!constant_time_eq(secret.as_bytes(), padded.as_bytes()));
        assert!(!constant_time_eq(padded.as_bytes(), secret.as_bytes()));

        // Padding a reader can see is refused as well, and for the same reason.
        let visible = format!("{secret}{}", "z".repeat(256));
        assert!(!token.accepts(&visible));
        assert!(!constant_time_eq(secret.as_bytes(), visible.as_bytes()));
    }

    #[test]
    fn confirm_codes_are_six_digits_and_not_repeated() {
        let first = new_confirm_code().expect("a code is made");
        let second = new_confirm_code().expect("a code is made");
        assert_eq!(first.len(), 6);
        assert!(first.bytes().all(|byte| byte.is_ascii_digit()));
        assert_ne!(first, second);
    }

    #[test]
    fn the_policy_venues_table_is_read_and_then_set_aside() {
        let scratch = dir();
        let path = scratch.path().join("policy.toml");
        std::fs::write(
            &path,
            "base_currency = \"EUR\"\nexperimental_capital = 1000.0\n\
             [venues.bitvavo]\noperator_id = 4711\n",
        )
        .expect("the policy writes");
        let loaded = load_policy(&path).expect("the policy parses");
        assert_eq!(loaded.bitvavo_operator_id, Some(4711));
        assert_eq!(loaded.policy.base_currency(), Some("EUR"));
        assert_eq!(loaded.policy.experimental_capital, Some(1000.0));
    }

    #[test]
    fn a_policy_without_a_venues_table_still_parses() {
        let scratch = dir();
        let path = scratch.path().join("plain.toml");
        std::fs::write(&path, "base_currency = \"EUR\"\n").expect("the policy writes");
        let loaded = load_policy(&path).expect("the policy parses");
        assert_eq!(loaded.bitvavo_operator_id, None);
    }
}
