//! ShrestiDB Web Studio & Interactive GUI
//!
//! A self-contained, browser-based management studio and query console for ShrestiDB:
//! - Interactive SQL Console with query history and execution metrics
//! - Visual Schema & Catalog Explorer
//! - Real-time Learned Index vs B-Tree Benchmark & Visualizer
//! - Zero external runtime dependencies: runs directly on Tokio HTTP server

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tracing::error;
use uuid::Uuid;

use crate::execution::catalog::Catalog;
use crate::execution::QueryExecutor;
use crate::sql::parser::{SQLParser, SQLStatement};
use crate::VERSION;

// ── Session Store ─────────────────────────────────────────────────────────────

/// A single visitor's ephemeral, in-memory database session.
struct Session {
    executor: Arc<QueryExecutor>,
    last_seen: Instant,
}

/// Thread-safe map of session-id → ephemeral QueryExecutor.
/// Sessions are evicted after `ttl` of inactivity.
struct SessionStore {
    sessions: Mutex<HashMap<String, Session>>,
    ttl: Duration,
}

impl SessionStore {
    fn new(ttl: Duration) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            ttl,
        }
    }

    /// Return the executor for an existing session, or create a fresh one.
    fn get_or_create(&self, session_id: &str) -> Arc<QueryExecutor> {
        let mut map = self.sessions.lock();
        if let Some(s) = map.get_mut(session_id) {
            s.last_seen = Instant::now();
            return Arc::clone(&s.executor);
        }
        // New session — create a fresh in-memory executor and seed it.
        let executor = Arc::new(QueryExecutor::new(Catalog::new()));
        seed_demo_database(&executor);
        map.insert(
            session_id.to_string(),
            Session { executor: Arc::clone(&executor), last_seen: Instant::now() },
        );
        executor
    }

    /// Remove sessions that have been inactive longer than `ttl`.
    fn evict_expired(&self) {
        let now = Instant::now();
        let ttl = self.ttl;
        let mut map = self.sessions.lock();
        map.retain(|_, s| now.duration_since(s.last_seen) < ttl);
    }

}

/// Seed a fresh executor with demo tables so every new visitor has data
/// to explore immediately.
fn seed_demo_database(executor: &Arc<QueryExecutor>) {
    let stmts = [
        "CREATE TABLE accounts (id INT PRIMARY KEY, username TEXT, balance FLOAT)",
        "INSERT INTO accounts VALUES (1, 'alice', 5000.0)",
        "INSERT INTO accounts VALUES (2, 'bob', 3200.5)",
        "INSERT INTO accounts VALUES (3, 'carol', 8750.25)",
        "INSERT INTO accounts VALUES (4, 'dave', 1200.0)",
        "INSERT INTO accounts VALUES (5, 'eve', 9999.99)",
        "CREATE TABLE products (id INT PRIMARY KEY, name TEXT, price FLOAT, stock INT)",
        "INSERT INTO products VALUES (1, 'Widget Pro', 49.99, 150)",
        "INSERT INTO products VALUES (2, 'Gadget Plus', 129.0, 42)",
        "INSERT INTO products VALUES (3, 'Thingamajig', 9.99, 500)",
        "INSERT INTO products VALUES (4, 'Doohickey', 74.5, 88)",
        "CREATE TABLE orders (id INT PRIMARY KEY, account_id INT, product_id INT, quantity INT)",
        "INSERT INTO orders VALUES (1, 1, 2, 3)",
        "INSERT INTO orders VALUES (2, 3, 1, 10)",
        "INSERT INTO orders VALUES (3, 2, 3, 5)",
        "INSERT INTO orders VALUES (4, 1, 4, 1)",
        "INSERT INTO orders VALUES (5, 5, 2, 2)",
        "CREATE TABLE documents (id INT PRIMARY KEY, title TEXT, embedding VECTOR(3))",
        "INSERT INTO documents VALUES (1, 'Deep Learning Systems', '[0.95, 0.10, 0.05]')",
        "INSERT INTO documents VALUES (2, 'Database Kernel Internals', '[0.10, 0.90, 0.20]')",
        "INSERT INTO documents VALUES (3, 'Learned Index Structures', '[0.85, 0.20, 0.15]')",
    ];
    for sql in &stmts {
        if let Err(e) = executor.execute_sql(sql) {
            tracing::warn!("seed_demo_database: {sql} → {e}");
        }
    }
}

// ── HTTP API Types ────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct QueryRequest {
    sql: String,
}

#[derive(Serialize)]
struct QueryResponse {
    success: bool,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
    affected_rows: Option<usize>,
    duration_us: u128,
    error: Option<String>,
}

#[derive(Serialize)]
struct ColumnInfo {
    name: String,
    data_type: String,
    nullable: bool,
    primary_key: bool,
}

#[derive(Serialize)]
struct TableInfo {
    id: u32,
    name: String,
    columns: Vec<ColumnInfo>,
    approx_rows: usize,
}

#[derive(Serialize)]
struct StatusResponse {
    version: String,
    wal_path: String,
    table_count: usize,
    uptime_secs: u64,
}

#[derive(Deserialize)]
struct BenchmarkRequest {
    size: usize,
}

#[derive(Serialize)]
struct BenchmarkResponse {
    size: usize,
    pgm_build_ms: f64,
    btree_build_ms: f64,
    pgm_lookup_us: f64,
    btree_lookup_us: f64,
    speedup: f64,
    pgm_segments: usize,
}

// ── Rate Limiter ──────────────────────────────────────────────────────────────

/// In-memory sliding-window rate limiter per client IP address.
pub struct RateLimiter {
    /// Maps client IP -> list of request timestamps within the window
    records: Mutex<HashMap<IpAddr, Vec<Instant>>>,
    /// Max requests allowed per window
    limit: usize,
    /// Time window in seconds
    window_secs: u64,
}

impl RateLimiter {
    pub fn new(limit: usize, window_secs: u64) -> Self {
        Self {
            records: Mutex::new(HashMap::new()),
            limit,
            window_secs,
        }
    }

    /// Check if a request from `ip` is allowed. Returns `true` if allowed, `false` if rate-limited.
    pub fn check(&self, ip: IpAddr) -> bool {
        if self.limit == 0 {
            return true; // Rate limiting disabled
        }

        let now = Instant::now();
        let window_duration = std::time::Duration::from_secs(self.window_secs);
        let mut map = self.records.lock();

        let timestamps = map.entry(ip).or_default();
        // Prune timestamps older than window
        timestamps.retain(|&t| now.duration_since(t) <= window_duration);

        if timestamps.len() < self.limit {
            timestamps.push(now);
            true
        } else {
            false
        }
    }
}

// ── Studio Server ─────────────────────────────────────────────────────────────

pub struct StudioServer {
    /// Per-session ephemeral in-memory executors — each visitor is isolated.
    sessions: Arc<SessionStore>,
    /// Kept for display purposes only (shown in /api/status).
    wal_path: String,
    start_time: Instant,
    limiter: Arc<RateLimiter>,
    demo_mode: bool,
    distributed_demo: bool,
}

const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs><linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#0ea5e9"/></linearGradient></defs><rect width="32" height="32" rx="7" fill="#0f172a"/><ellipse cx="16" cy="8" rx="10" ry="3" fill="none" stroke="#334155" stroke-width="1.5"/><path d="M6 8v5c0 1.7 4.5 3 10 3s10-1.3 10-3V8" fill="none" stroke="#334155" stroke-width="1.5"/><path d="M6 13v5c0 1.7 4.5 3 10 3s10-1.3 10-3v-5" fill="none" stroke="#334155" stroke-width="1.5"/><path d="M17.5 4L9.5 16.5h5.5l-2 11.5 9.5-13.5h-5.5l3-10.5z" fill="url(#g)"/></svg>"##;

impl StudioServer {
    pub fn new(_executor: Arc<QueryExecutor>, wal_path: String) -> Self {
        // Rate limit: default to 60 requests/minute per IP (set SHRESTIDB_RATE_LIMIT=0 to disable)
        let rate_limit = std::env::var("SHRESTIDB_RATE_LIMIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(60);

        let demo_mode = std::env::var("SHRESTIDB_DEMO_MODE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        StudioServer {
            sessions: Arc::new(SessionStore::new(Duration::from_secs(1800))), // 30-min TTL
            wal_path,
            start_time: Instant::now(),
            limiter: Arc::new(RateLimiter::new(rate_limit, 60)),
            demo_mode,
            distributed_demo: false,
        }
    }

    pub fn with_distributed_demo(mut self) -> Self {
        self.distributed_demo = true;
        self
    }

    pub async fn run(self: Arc<Self>, port: u16) -> anyhow::Result<()> {
        let host = std::env::var("HOST")
            .or_else(|_| std::env::var("SHRESTIDB_HOST"))
            .unwrap_or_else(|_| "0.0.0.0".to_string());
        self.run_on(&host, port).await
    }

    pub async fn run_on(self: Arc<Self>, host: &str, port: u16) -> anyhow::Result<()> {
        let bind_target = format!("{host}:{port}");
        let listener = TcpListener::bind(&bind_target).await?;
        println!();
        if host == "0.0.0.0" {
            println!("🚀 ShrestiDB Web Studio listening on all interfaces (0.0.0.0:{port}):");
            println!("   Local:   http://localhost:{port}/  or  http://127.0.0.1:{port}/");
            println!("   Network: http://0.0.0.0:{port}/");
        } else {
            println!("🚀 ShrestiDB Web Studio is running at: http://{host}:{port}/");
        }
        println!("Press Ctrl+C to stop the web server.\n");

        // Periodically evict idle sessions every 5 minutes.
        let sessions_bg = Arc::clone(&self.sessions);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(300));
            loop {
                interval.tick().await;
                sessions_bg.evict_expired();
            }
        });

        loop {
            let (stream, remote_addr) = match listener.accept().await {
                Ok(conn) => conn,
                Err(e) => {
                    error!("Connection accept error: {e}");
                    continue;
                }
            };

            let server = Arc::clone(&self);
            tokio::spawn(async move {
                if let Err(e) = server.handle_connection(stream, remote_addr.ip()).await {
                    error!("HTTP handle error: {e}");
                }
            });
        }
    }

    async fn handle_connection(&self, mut stream: TcpStream, client_ip: IpAddr) -> anyhow::Result<()> {
        const MAX_HEADERS: usize = 16 * 1024;
        const MAX_BODY: usize = 1024 * 1024;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut buffer = [0u8; 8192];
        let mut request = Vec::new();
        let header_end = loop {
            if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
                .or_else(|| request.windows(2).position(|w| w == b"\n\n").map(|i| i + 2))
            {
                if end <= MAX_HEADERS {
                    break end;
                }
            }
            if request.len() >= MAX_HEADERS {
                send_response(&mut stream, "431 Request Header Fields Too Large", "text/plain", b"Request headers too large").await?;
                return Ok(());
            }
            let count = tokio::time::timeout_at(deadline, stream.read(&mut buffer)).await??;
            if count == 0 {
                return Ok(());
            }
            request.extend_from_slice(&buffer[..count]);
        };

        let request_str = String::from_utf8_lossy(&request[..header_end]);
        let mut lines = request_str.lines();
        let request_line = match lines.next() {
            Some(line) => line,
            None => return Ok(()),
        };

        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            return Ok(());
        }

        let method = parts[0];
        let path = parts[1];

        // Extract or issue a per-visitor session cookie
        let (session_id, is_new_session) = extract_session_cookie(&request_str)
            .map(|id| (id, false))
            .unwrap_or_else(|| (Uuid::new_v4().to_string(), true));
        let set_cookie = if is_new_session {
            Some(format!(
                "shresti_session={session_id}; Path=/; SameSite=Lax; Max-Age=3600"
            ))
        } else {
            None
        };
        let executor = self.sessions.get_or_create(&session_id);

        // Apply IP Rate Limiting to write and compute APIs (/api/query, /api/chat, /api/benchmark)
        if path.starts_with("/api/query") || path.starts_with("/api/chat") || path.starts_with("/api/benchmark") || path == "/api/pgm-demo" {
            if !self.limiter.check(client_ip) {
                let err_msg = serde_json::json!({
                    "success": false,
                    "error": "Rate limit exceeded (429 Too Many Requests). Please wait a moment before sending more queries.",
                    "response": "⚠️ **Rate limit exceeded**: Please wait a minute before sending more queries."
                });
                send_response(
                    &mut stream,
                    "429 Too Many Requests",
                    "application/json",
                    err_msg.to_string().as_bytes(),
                ).await?;
                return Ok(());
            }
        }

        let mut content_length = None;
        for (name, value) in lines.filter_map(|line| line.split_once(':')) {
            if name.eq_ignore_ascii_case("transfer-encoding") {
                send_response(&mut stream, "501 Not Implemented", "text/plain", b"Transfer-Encoding is not supported").await?;
                return Ok(());
            }
            if name.eq_ignore_ascii_case("content-length") {
                match value.trim().parse::<usize>() {
                    Ok(length) if content_length.is_none() => content_length = Some(length),
                    _ => {
                        send_response(&mut stream, "400 Bad Request", "text/plain", b"Invalid Content-Length").await?;
                        return Ok(());
                    }
                }
            }
        }
        let body_length = content_length.unwrap_or(0);
        if body_length > MAX_BODY {
            send_response(&mut stream, "413 Payload Too Large", "text/plain", b"Request body too large").await?;
            return Ok(());
        }
        // Keep the header buffer borrowed by method/path separate from the body.
        let buffered = (request.len() - header_end).min(body_length);
        let mut body_bytes = request[header_end..header_end + buffered].to_vec();
        body_bytes.resize(body_length, 0);
        tokio::time::timeout_at(deadline, stream.read_exact(&mut body_bytes[buffered..])).await??;
        let body_text = String::from_utf8_lossy(&body_bytes);
        let body = body_text.as_ref();

        match (method, path) {
            ("GET", "/") | ("GET", "/index.html") | ("HEAD", "/") | ("HEAD", "/index.html") => {
                let html = get_studio_html(&self.wal_path, self.demo_mode, self.distributed_demo);
                send_response_with_cookie(&mut stream, "200 OK", "text/html; charset=utf-8", html.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("GET", "/health") | ("GET", "/healthz") | ("HEAD", "/health") | ("HEAD", "/healthz") => {
                send_response(&mut stream, "200 OK", "text/plain", b"OK").await?;
            }
            ("GET", "/favicon.ico") | ("HEAD", "/favicon.ico") | ("GET", "/favicon.svg") | ("HEAD", "/favicon.svg") => {
                send_response(&mut stream, "200 OK", "image/svg+xml", FAVICON_SVG.as_bytes()).await?;
            }
            ("OPTIONS", _) => {
                send_response(&mut stream, "204 No Content", "text/plain", b"").await?;
            }
            ("GET", "/api/status") => {
                let status = {
                    let catalog = executor.catalog.read();
                    StatusResponse {
                        version: VERSION.to_string(),
                        wal_path: self.wal_path.clone(),
                        table_count: catalog.tables.len(),
                        uptime_secs: self.start_time.elapsed().as_secs(),
                    }
                };
                let json = serde_json::to_string(&status)?;
                send_response_with_cookie(&mut stream, "200 OK", "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("GET", "/api/ai/info") => {
                let config = crate::ai::LLMConfig::default();
                let client = crate::ai::LLMClient::new(config.clone());
                let info = serde_json::json!({
                    "endpoint": config.endpoint,
                    "model": config.model,
                    "provider": client.provider_name(),
                    "is_configured": client.is_configured(),
                });
                let json = serde_json::to_string(&info)?;
                send_response(&mut stream, "200 OK", "application/json", json.as_bytes()).await?;
            }
            ("GET", "/api/tables") => {
                let tables: Vec<TableInfo> = {
                    let catalog = executor.catalog.read();
                    let mut list = Vec::new();
                    for schema in catalog.tables.values() {
                        let approx_rows = executor.oltp.store.table(schema.table_id as u64).row_count();
                        let cols = schema
                            .columns
                            .iter()
                            .map(|c| ColumnInfo {
                                name: c.name.clone(),
                                data_type: format!("{:?}", c.data_type),
                                nullable: c.nullable,
                                primary_key: c.primary_key,
                            })
                            .collect();
                        list.push(TableInfo {
                            id: schema.table_id,
                            name: schema.name.clone(),
                            columns: cols,
                            approx_rows,
                        });
                    }
                    list.sort_by_key(|t| t.id);
                    list
                };
                let json = serde_json::to_string(&tables)?;
                send_response_with_cookie(&mut stream, "200 OK", "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("POST", "/api/query") => {
                let res = self.handle_query(&executor, body);
                let json = serde_json::to_string(&res)?;
                send_response_with_cookie(&mut stream, "200 OK", "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("POST", "/api/query/explain" | "/api/query/explain-analyze") => {
                let result = serde_json::from_str::<QueryRequest>(body)
                    .map_err(|e| format!("Invalid query request: {e}"))
                    .and_then(|req| {
                        if path == "/api/query/explain" {
                            let plan = executor.explain(&req.sql).map_err(|e| e.to_string())?;
                            return Ok(serde_json::json!({ "plan": plan }));
                        }
                        let plan = executor.plan_analyzed_select(&req.sql).map_err(|e| e.to_string())?;
                        let mut access_paths = Vec::new();
                        let start = Instant::now();
                        let rows = executor.execute_with_access_paths(&plan, |table, path, rows| {
                            access_paths.push(serde_json::json!({ "table": table, "path": path, "rows": rows }));
                        }).map_err(|e| e.to_string())?;
                        Ok(serde_json::json!({
                            "plan": plan,
                            "actual": { "rows": rows.len(), "duration_us": start.elapsed().as_micros(), "access_paths": access_paths }
                        }))
                    });
                let (status, payload) = match result {
                    Ok(payload) => ("200 OK", payload),
                    Err(error) => ("400 Bad Request", serde_json::json!({ "error": error })),
                };
                let json = serde_json::to_string(&payload)?;
                send_response_with_cookie(&mut stream, status, "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("POST", "/api/query/distributed-demo") if self.distributed_demo && client_ip.is_loopback() => {
                let (status, result) = match crate::distributed::demo::aggregate().await {
                    Ok(result) => ("200 OK", result),
                    Err(error) => ("503 Service Unavailable", serde_json::json!({
                        "error": format!("{error}. All workers must respond. No partial result was returned."),
                    })),
                };
                let json = serde_json::to_string(&result)?;
                send_response(&mut stream, status, "application/json", json.as_bytes()).await?;
            }
            ("POST", "/api/chat") => {
                let req: crate::ai::ChatRequest = match serde_json::from_str(body) {
                    Ok(r) => r,
                    Err(e) => {
                        let err_resp = crate::ai::ChatResponse {
                            response: format!("Invalid request payload: {e}"),
                            sql: None,
                            results: None,
                            suggestions: Vec::new(),
                            provider: "None".to_string(),
                        };
                        let json = serde_json::to_string(&err_resp)?;
                        send_response_with_cookie(&mut stream, "200 OK", "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
                        return Ok(());
                    }
                };
                let agent = crate::ai::AIAgent::new(Arc::clone(&executor));
                let resp = agent.process_message(&req).await;
                let json = serde_json::to_string(&resp)?;
                send_response_with_cookie(&mut stream, "200 OK", "application/json", json.as_bytes(), set_cookie.as_deref()).await?;
            }
            ("POST", "/api/benchmark") => {
                let req: BenchmarkRequest = serde_json::from_str(body).unwrap_or(BenchmarkRequest { size: 50000 });
                let res = run_quick_benchmark(req.size.clamp(1000, 200000));
                let json = serde_json::to_string(&res)?;
                send_response(&mut stream, "200 OK", "application/json", json.as_bytes()).await?;
            }
            ("POST", "/api/pgm-demo") => {
                #[derive(Deserialize)]
                struct Lookup {
                    clustered: bool,
                    key: u16,
                }
                let (status, payload) = match serde_json::from_str::<Lookup>(body) {
                    Ok(input) if input.key <= 1000 => {
                        use crate::index::pgm::PGMIndex;
                        let keys = (0..150).map(|i| {
                            if !input.clustered { i * 6 }
                            else if i < 50 { i * 2 }
                            else if i < 100 { 260 + (i - 50) * 8 }
                            else { 800 + (i - 100) * 2 }
                        }).map(f64::from).collect();
                        let index = PGMIndex::build(keys, 4);
                        let key = f64::from(input.key);
                        let predicted = index.find_segment(key).map(|segment| segment.predict_position(key));
                        let window = predicted.map(|pos| [
                            pos.saturating_sub(index.error_bound),
                            (pos + index.error_bound).min(index.keys.len() - 1),
                        ]);
                        let lines: Vec<_> = index.segments.iter().map(|s| [
                            [s.start_key, s.model.predict(s.start_key)],
                            [s.end_key, s.model.predict(s.end_key)],
                        ]).collect();
                        ("200 OK", serde_json::json!({
                            "keys": index.keys, "lines": lines, "predicted": predicted,
                            "window": window, "found": index.search(key),
                        }))
                    }
                    _ => ("400 Bad Request", serde_json::json!({"error": "Choose an integer key from 0 to 1000."})),
                };
                let json = serde_json::to_string(&payload)?;
                send_response(&mut stream, status, "application/json", json.as_bytes()).await?;
            }
            _ => {
                send_response(&mut stream, "404 Not Found", "text/plain", b"Not Found").await?;
            }
        }

        Ok(())
    }

    fn handle_query(&self, executor: &Arc<QueryExecutor>, body: &str) -> QueryResponse {
        let req: QueryRequest = match serde_json::from_str(body) {
            Ok(r) => r,
            Err(e) => {
                return QueryResponse {
                    success: false,
                    columns: Vec::new(),
                    rows: Vec::new(),
                    affected_rows: None,
                    duration_us: 0,
                    error: Some(format!("Invalid JSON request: {e}")),
                }
            }
        };

        let trimmed = req.sql.trim();
        if trimmed.is_empty() {
            return QueryResponse {
                success: true,
                columns: Vec::new(),
                rows: Vec::new(),
                affected_rows: None,
                duration_us: 0,
                error: None,
            };
        }

        // Demo Mode Protection: Prevent dropping or truncating tables in public sandbox
        if self.demo_mode {
            let upper = trimmed.to_uppercase();
            if upper.starts_with("DROP ") || upper.starts_with("TRUNCATE ") {
                return QueryResponse {
                    success: false,
                    columns: Vec::new(),
                    rows: Vec::new(),
                    affected_rows: None,
                    duration_us: 0,
                    error: Some("DDL mutations (DROP / TRUNCATE) are disabled in Demo Mode.".to_string()),
                };
            }
        }

        // Determine columns if SELECT
        let parsed_stmt = SQLParser::parse(trimmed).ok();
        let mut expected_columns = Vec::new();
        let mut is_dml = false;

        if let Some(ref stmt) = parsed_stmt {
            match stmt {
                SQLStatement::Select(select) => {
                    expected_columns = executor.resolve_select_columns(select);
                }
                SQLStatement::Insert(_) | SQLStatement::Update(_) | SQLStatement::Delete(_) => {
                    is_dml = true;
                }
                _ => {}
            }
        }

        let start = Instant::now();
        match executor.execute_sql(trimmed) {
            Ok(raw_rows) => {
                let duration_us = start.elapsed().as_micros();
                if is_dml {
                    let affected = raw_rows
                        .first()
                        .and_then(|r| r.first())
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(0);
                    QueryResponse {
                        success: true,
                        columns: Vec::new(),
                        rows: Vec::new(),
                        affected_rows: Some(affected),
                        duration_us,
                        error: None,
                    }
                } else {
                    // If columns couldn't be determined from AST, default to col_1, col_2...
                    if expected_columns.is_empty() && !raw_rows.is_empty() {
                        let count = raw_rows[0].len();
                        expected_columns = (1..=count).map(|i| format!("col_{i}")).collect();
                    }
                    QueryResponse {
                        success: true,
                        columns: expected_columns,
                        rows: raw_rows,
                        affected_rows: None,
                        duration_us,
                        error: None,
                    }
                }
            }
            Err(e) => {
                let duration_us = start.elapsed().as_micros();
                QueryResponse {
                    success: false,
                    columns: Vec::new(),
                    rows: Vec::new(),
                    affected_rows: None,
                    duration_us,
                    error: Some(e.to_string()),
                }
            }
        }
    }
}

/// Extract `shresti_session=<id>` from the HTTP `Cookie` header, if present.
fn extract_session_cookie(request: &str) -> Option<String> {
    for line in request.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("cookie:") {
            let cookie_val = line[7..].trim();
            for part in cookie_val.split(';') {
                let kv = part.trim();
                if let Some(id) = kv.strip_prefix("shresti_session=") {
                    let id = id.trim();
                    if !id.is_empty() {
                        return Some(id.to_string());
                    }
                }
            }
        }
    }
    None
}

async fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> anyhow::Result<()> {
    send_response_with_cookie(stream, status, content_type, body, None).await
}

async fn send_response_with_cookie(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    set_cookie: Option<&str>,
) -> anyhow::Result<()> {
    let cookie_header = match set_cookie {
        Some(c) => format!("Set-Cookie: {c}\r\n"),
        None => String::new(),
    };
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         {cookie_header}\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         \r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.flush().await?;
    Ok(())
}

// ── Live Benchmark Runner ─────────────────────────────────────────────────────

fn run_quick_benchmark(size: usize) -> BenchmarkResponse {
    use crate::index::btree::BTree;
    use crate::index::pgm::PGMIndex;

    let data: Vec<f64> = (0..size).map(|i| i as f64 * 1.5).collect();

    // PGM Build
    let t0 = Instant::now();
    let pgm = PGMIndex::build(data.clone(), 16);
    let pgm_build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pgm_segments = pgm.segments.len();

    // B-Tree Build
    let t1 = Instant::now();
    let mut btree = BTree::new(64);
    for (i, &key) in data.iter().enumerate() {
        let _ = btree.insert(key, i);
    }
    let btree_build_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // Search lookups (500 samples)
    let lookups = 500;
    let step = (size / lookups).max(1);

    let t2 = Instant::now();
    for i in (0..size).step_by(step) {
        let _ = pgm.search(data[i]);
    }
    let pgm_lookup_us = (t2.elapsed().as_secs_f64() * 1_000_000.0) / lookups as f64;

    let t3 = Instant::now();
    for i in (0..size).step_by(step) {
        let _ = btree.search(data[i]);
    }
    let btree_lookup_us = (t3.elapsed().as_secs_f64() * 1_000_000.0) / lookups as f64;

    let speedup = if pgm_lookup_us > 0.0 {
        btree_lookup_us / pgm_lookup_us
    } else {
        1.0
    };

    BenchmarkResponse {
        size,
        pgm_build_ms,
        btree_build_ms,
        pgm_lookup_us,
        btree_lookup_us,
        speedup,
        pgm_segments,
    }
}

// ── Embedded Web Studio UI ────────────────────────────────────────────────────

fn get_studio_html(wal_path: &str, demo_mode: bool, distributed_demo: bool) -> String {
    let cluster_visibility = if distributed_demo { "" } else { "hidden" };
    let mut html = format!(r##"<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ShrestiDB Studio</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.svg">
  <link rel="alternate icon" href="/favicon.ico">
  <style>
    :root {{
      --bg-dark: #0f172a;
      --bg-panel: #1e293b;
      --bg-card: #243248;
      --border: #334155;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --success: #34d399;
      --danger: #f87171;
      --code-bg: #090d16;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
    body {{ background: var(--bg-dark); color: var(--text-main); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
    
    /* Header */
    header {{ background: var(--bg-panel); border-bottom: 1px solid var(--border); padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem; color: var(--accent); }}
    .badge {{ background: rgba(56, 189, 248, 0.15); border: 1px solid var(--accent); color: var(--accent); padding: 3px 8px; border-radius: 9999px; font-size: 0.75rem; }}
    .header-info {{ display: flex; align-items: center; gap: 16px; font-size: 0.85rem; color: var(--text-muted); }}

    /* Layout */
    .workspace {{ display: flex; flex: 1; overflow: hidden; }}
    .sidebar {{ width: 280px; background: var(--bg-panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; }}
    .sidebar-header {{ padding: 12px 16px; border-bottom: 1px solid var(--border); font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); display: flex; justify-content: space-between; align-items: center; }}
    .table-list {{ flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 6px; }}
    .table-item {{ background: var(--bg-card); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; cursor: pointer; transition: all 0.15s; }}
    .table-item:hover {{ border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }}
    .table-item-name {{ font-weight: 600; font-size: 0.95rem; display: flex; justify-content: space-between; align-items: center; }}
    .table-item-meta {{ font-size: 0.75rem; color: var(--text-muted); margin-top: 4px; }}
    
    /* Main Area */
    .main {{ flex: 1; display: flex; flex-direction: column; overflow: hidden; background: var(--bg-dark); }}
    .tabs {{ display: flex; background: var(--bg-panel); border-bottom: 1px solid var(--border); padding: 0 16px; }}
    .tab {{ padding: 12px 18px; font-size: 0.9rem; font-weight: 600; color: var(--text-muted); cursor: pointer; border-bottom: 2px solid transparent; }}
    .tab.active {{ color: var(--accent); border-bottom-color: var(--accent); }}
    
    .tab-content {{ flex: 1; display: none; flex-direction: column; overflow: hidden; padding: 20px; gap: 16px; }}
    .tab-content.active {{ display: flex; }}
    #benchTab {{ min-height: 0; overflow-y: auto; }}
    #benchTab > * {{ flex-shrink: 0; }}
    .tab[hidden] {{ display: none; }}
    #clusterTab {{ min-height: 0; overflow-y: auto; }}
    .cluster-work:not(:empty) {{ padding-top: 16px; }}
    .cluster-root {{ display: grid; justify-items: center; }}
    .cluster-root > .plan-node {{ text-align: center; }}
    .cluster-branches {{ --branch-line: var(--text-muted); display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); width: 100%; list-style: none; position: relative; padding-top: 16px; }}
    .cluster-branches:not(:empty)::before {{ content: ''; position: absolute; left: 50%; top: 0; height: 16px; border-left: 1px solid var(--branch-line); }}
    .cluster-branches > li {{ position: relative; padding: 16px 4px 0; }}
    .cluster-branches > li::before {{ content: ''; position: absolute; top: 0; left: 0; right: 0; border-top: 1px solid var(--branch-line); }}
    .cluster-branches > li:first-child::before {{ left: 50%; }}
    .cluster-branches > li:last-child::before {{ right: 50%; }}
    .cluster-branches > li::after {{ content: ''; position: absolute; top: 0; left: 50%; height: 16px; border-left: 1px solid var(--branch-line); }}
    .cluster-branches > li:only-child::before {{ display: none; }}
    .cluster-branches .plan-node {{ width: 100%; }}
    @media (max-width: 680px) {{
      .cluster-root {{ justify-items: start; }}
      .cluster-branches {{ display: block; width: calc(100% - 12px); margin-left: 12px; padding: 0; border-left: 1px solid var(--branch-line); }}
      .cluster-branches:not(:empty)::before, .cluster-branches > li::after {{ display: none; }}
      .cluster-branches > li {{ padding: 10px 0 0 16px; }}
      .cluster-branches > li::before,
      .cluster-branches > li:first-child::before,
      .cluster-branches > li:last-child::before {{ top: 25px; left: 0; right: auto; width: 16px; }}
    }}

    /* SQL Editor */
    .editor-card {{ background: var(--bg-panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
    .editor-toolbar {{ display: flex; justify-content: space-between; align-items: center; }}
    .query-templates {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .template-btn {{ background: var(--bg-card); border: 1px solid var(--border); color: var(--text-muted); padding: 4px 10px; border-radius: 4px; font-size: 0.75rem; cursor: pointer; }}
    .template-btn:hover {{ color: var(--text-main); border-color: var(--accent); }}
    textarea.sql-input {{ width: 100%; height: 110px; background: var(--code-bg); border: 1px solid var(--border); border-radius: 6px; color: #e2e8f0; font-family: monospace; font-size: 0.95rem; padding: 12px; resize: vertical; outline: none; }}
    textarea.sql-input:focus {{ border-color: var(--accent); }}
    
    .btn {{ background: var(--accent); color: #000; font-weight: 600; padding: 8px 18px; border-radius: 6px; border: none; cursor: pointer; transition: background 0.15s; font-size: 0.9rem; display: inline-flex; align-items: center; gap: 6px; }}
    .btn:hover {{ background: var(--accent-hover); }}
    .query-actions {{ display: flex; flex-wrap: nowrap; align-items: center; gap: 8px; }}
    .query-actions .btn {{ white-space: nowrap; padding-inline: 12px; }}
    .plan-expand {{ width: 32px; height: 32px; padding: 0; justify-content: center; font-size: 1.1rem; line-height: 1; }}
    .plan-expand:disabled {{ opacity: 0.45; cursor: default; }}

    /* Results */
    .results-card {{ flex: 1; background: var(--bg-panel); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; overflow: hidden; }}
    #queryPlan[hidden] {{ display: none; }}
    .plan-dialog {{ width: min(960px, calc(100% - 24px)); height: calc(100% - 24px); max-height: none; margin: auto; padding: 0; color: inherit; background: var(--bg-panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
    .plan-dialog[open] {{ display: flex; flex-direction: column; }}
    .plan-dialog::backdrop {{ background: rgb(0 0 0 / 65%); }}
    .plan-dialog .table-container {{ min-height: 0; }}
    .plan-summary {{ padding: 0 14px; color: var(--text-muted); }}
    .plan-tree {{ padding: 0 14px 14px; overflow-x: auto; }}
    .sql-plan-root {{ min-width: min(100%, 640px); width: max-content; margin-inline: auto; }}
    .plan-node {{ width: fit-content; max-width: 100%; padding: 8px 12px; border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: 6px; overflow-wrap: anywhere; }}
    .plan-node-detail {{ margin-top: 3px; font-size: 0.85rem; }}
    .plan-inputs {{ list-style: none; margin: 0 0 0 10px; padding: 0 0 0 17px; border-left: 1px solid var(--border); }}
    .plan-inputs > li {{ position: relative; padding-top: 10px; }}
    .plan-inputs > li::before {{ content: ''; position: absolute; left: -17px; top: 25px; width: 17px; border-top: 1px solid var(--border); }}
    .results-header {{ padding: 10px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; font-size: 0.85rem; color: var(--text-muted); }}
    .status-badge {{ font-weight: 600; padding: 2px 8px; border-radius: 4px; }}
    .status-success {{ background: rgba(52, 211, 153, 0.15); color: var(--success); }}
    .status-error {{ background: rgba(248, 113, 113, 0.15); color: var(--danger); }}
    .table-container {{ flex: 1; overflow: auto; }}
    table.data-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    table.data-table th {{ background: var(--bg-card); position: sticky; top: 0; padding: 10px 14px; text-align: left; font-weight: 600; color: var(--text-muted); border-bottom: 1px solid var(--border); }}
    table.data-table td {{ padding: 10px 14px; border-bottom: 1px solid rgba(255,255,255,0.05); color: #cbd5e1; }}
    table.data-table tr:hover td {{ background: rgba(255, 255, 255, 0.03); }}
    .empty-state {{ padding: 40px; text-align: center; color: var(--text-muted); font-size: 0.95rem; }}

    /* Benchmark Tab */
    .benchmark-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 10px; }}
    .bench-card {{ background: var(--bg-panel); border: 1px solid var(--border); border-radius: 8px; padding: 20px; display: flex; flex-direction: column; gap: 12px; }}
    .metric-big {{ font-size: 2.2rem; font-weight: 800; color: var(--accent); }}
    .metric-sub {{ font-size: 0.85rem; color: var(--text-muted); }}
    .bench-bar {{ height: 12px; border-radius: 6px; background: rgba(255,255,255,0.1); overflow: hidden; margin-top: 6px; }}
    .bench-bar-fill {{ height: 100%; background: var(--accent); }}

    /* AI Studio Chat */
    .chat-layout {{ display: flex; flex-direction: column; height: 100%; gap: 14px; overflow: hidden; }}
    .chat-messages {{ flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; padding: 10px 4px; }}
    .chat-bubble {{ max-width: 85%; padding: 14px 18px; border-radius: 10px; font-size: 0.92rem; line-height: 1.5; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); white-space: pre-wrap; }}
    .chat-bubble.user {{ align-self: flex-end; background: rgba(56, 189, 248, 0.18); border: 1px solid var(--accent); color: var(--text-main); }}
    .chat-bubble.assistant {{ align-self: flex-start; background: var(--bg-panel); border: 1px solid var(--border); color: var(--text-main); width: 85%; }}
    .chat-sql-box {{ background: var(--code-bg); border: 1px solid var(--border); border-radius: 6px; padding: 12px; margin-top: 10px; font-family: monospace; font-size: 0.88rem; position: relative; color: #38bdf8; white-space: pre; overflow-x: auto; }}
    .chat-sql-btn {{ position: absolute; right: 8px; top: 8px; background: var(--bg-card); border: 1px solid var(--border); color: var(--accent); padding: 4px 10px; border-radius: 4px; font-size: 0.75rem; cursor: pointer; }}
    .chat-sql-btn:hover {{ background: var(--accent); color: #000; }}
    .chat-suggestions {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
    .chat-chip {{ background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.3); color: var(--accent); border-radius: 9999px; padding: 5px 12px; font-size: 0.78rem; cursor: pointer; transition: all 0.15s; }}
    .chat-chip:hover {{ background: var(--accent); color: #000; }}
    .chat-provider-badge {{ display: inline-flex; align-items: center; gap: 5px; font-size: 0.72rem; font-weight: 600; color: #38bdf8; background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 4px; padding: 2px 7px; margin-bottom: 8px; }}
    .chat-provider-badge.fallback {{ color: #fbbf24; background: rgba(251, 191, 36, 0.1); border-color: rgba(251, 191, 36, 0.25); }}
    .chat-input-bar {{ display: flex; gap: 10px; background: var(--bg-panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; align-items: flex-end; }}
    .chat-input {{ flex: 1; background: transparent; border: none; color: var(--text-main); font-size: 0.95rem; outline: none; resize: none; min-height: 24px; max-height: 160px; line-height: 1.45; font-family: inherit; }}
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <span>⚡ ShrestiDB Studio</span>
      <span class="badge">v{VERSION}</span>
    </div>
    <div class="header-info">
      <span>WAL: <strong>{wal_path}</strong></span>
      <span>Learned & Vector Engine: <strong>Active</strong></span>
    </div>
  </header>

  <div class="workspace">
    <!-- Left Sidebar: Tables -->
    <div class="sidebar">
      <div class="sidebar-header">
        <span>Catalog Tables</span>
        <button class="template-btn" onclick="loadTables()">↻ Refresh</button>
      </div>
      <div class="table-list" id="tableList">
        <div class="empty-state">Loading catalog...</div>
      </div>
    </div>

    <!-- Main Content -->
    <div class="main">
      <div class="tabs">
        <div class="tab active" onclick="switchTab('queryTab', this)">SQL Studio</div>
        <div class="tab" onclick="switchTab('aiTab', this)">✨ AI Studio Agent</div>
        <div class="tab" onclick="switchTab('benchTab', this)">Learned Index Benchmark</div>
        <div class="tab" {cluster_visibility} onclick="switchTab('clusterTab', this)">Distributed Query</div>
      </div>

      <!-- Tab 1: SQL Studio -->
      <div class="tab-content active" id="queryTab">
        <div class="editor-card">
          <div class="editor-toolbar">
            <div class="query-templates">
              <button class="template-btn" onclick="setQuery('SELECT * FROM accounts;')">All Accounts</button>
              <button class="template-btn" onclick="setQuery('SELECT id, title, embedding <=> \'[0.90, 0.15, 0.05]\' AS distance FROM documents ORDER BY distance LIMIT 3;')">Vector Search (&lt;=&gt;)</button>
              <button class="template-btn" onclick="setQuery('SELECT a.username, p.name, o.quantity FROM orders o JOIN accounts a ON o.account_id = a.id JOIN products p ON o.product_id = p.id;')">3-Table Join</button>
              <button class="template-btn" onclick="setQuery('SELECT count(*), sum(balance), avg(balance) FROM accounts WHERE balance > 2000;')">Aggregates + Filter</button>
              <button class="template-btn" onclick="setQuery('SELECT * FROM accounts WHERE id = 3;')">Indexed Lookup</button>
              <button class="template-btn" onclick="setQuery('SELECT * FROM accounts WHERE balance > 2000;')">Table Scan</button>
              <button class="template-btn" onclick="setQuery('INSERT INTO accounts VALUES (6, \'frank\', 6400.0);')">Insert Row</button>
              <button class="template-btn" onclick="setQuery('ANALYZE accounts;')">ANALYZE Stats</button>
            </div>
            <div class="query-actions">
              <button class="btn" id="explainButton" onclick="explainQuery()">Explain</button>
              <button class="btn" id="analyzeButton" onclick="explainQuery(true)" title="Run this SELECT and measure execution">Explain Analyze</button>
              <button class="btn" onclick="runQuery()" title="Run SQL (⌘/Ctrl+Enter)">▶ Run SQL</button>
            </div>
          </div>
          <textarea class="sql-input" id="sqlInput" placeholder="Enter SQL statements (e.g. SELECT * FROM accounts;)">SELECT * FROM accounts;</textarea>
          <p class="plan-summary" id="queryExampleGuide" role="status" hidden></p>
        </div>

        <section class="results-card" id="queryPlan" aria-label="Query Plan Inspector" hidden>
          <div class="results-header">
            <span>Query Plan Inspector</span>
            <button type="button" class="btn plan-expand" id="expandQueryPlan" aria-label="Expand query plan" title="Expand query plan" aria-haspopup="dialog" onclick="expandPlan()" disabled><span aria-hidden="true">⤢</span></button>
          </div>
          <div class="table-container" id="queryPlanContent">
            <p id="queryPlanOutput" class="plan-summary" role="status"></p>
            <div id="queryPlanTree" class="plan-tree"></div>
          </div>
        </section>
        <dialog class="plan-dialog" id="queryPlanDialog" aria-labelledby="queryPlanDialogTitle">
          <div class="results-header">
            <span id="queryPlanDialogTitle">Query Plan Inspector</span>
            <form method="dialog"><button class="btn" autofocus>Close</button></form>
          </div>
        </dialog>

        <div class="results-card">
          <div class="results-header">
            <span id="resultsCount">Results will appear here</span>
            <span id="resultsStatus" class="status-badge"></span>
          </div>
          <div class="table-container" id="resultsTableContainer">
            <div class="empty-state">No query executed yet. Click "Run SQL" to execute.</div>
          </div>
        </div>
      </div>

      <!-- Tab 2: AI Studio Agent -->
      <div class="tab-content" id="aiTab">
        <div class="chat-layout">
          <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 14px; background:var(--bg-panel); border:1px solid var(--border); border-radius:8px; font-size:0.82rem;">
            <span>🤖 Active Provider: <strong id="aiActiveBackend" style="color:var(--accent);">Detecting...</strong></span>
            <span id="aiBackendInfo" style="color:var(--text-muted); font-size:0.75rem;">Loading model details...</span>
          </div>
          <div class="chat-messages" id="chatMessages">
            <div class="chat-bubble assistant">
              <strong>✨ ShrestiDB AI Studio Agent</strong><br>
              Hello! I am your AI Database Assistant, powered directly by ShrestiDB's kernel with native <code>pgvector</code> similarity search and <code>HNSW</code> graph indexing.
              <br><br>
              I can write and execute SQL, search vector embeddings, inspect schemas, and explain execution plans. Try asking me something or click a prompt below!
              <div class="chat-suggestions">
                <span class="chat-chip" onclick="sendChatMessage('Show all tables in database')">📊 Show catalog schema</span>
                <span class="chat-chip" onclick="sendChatMessage('Find items similar to [1.0, 0.0, 0.0]')">🎯 Vector similarity search</span>
                <span class="chat-chip" onclick="sendChatMessage('Count total records')">🔢 Count rows</span>
              </div>
            </div>
          </div>

          <div class="chat-input-bar">
            <textarea class="chat-input" id="chatInput" rows="1" placeholder="Ask AI anything or enter multi-line SQL... (⏎ to send, Shift+⏎ for newline)"></textarea>
            <button class="btn" style="padding: 8px 16px; align-self: flex-end;" onclick="sendChatMessage()">Send ⏎</button>
          </div>
        </div>
      </div>

      <div class="tab-content" id="clusterTab">
        <section class="editor-card" style="padding:16px">
          <h3>Aggregate three shards</h3>
          <p>Three worker processes on one machine scan separate sample shards. Studio merges their partial aggregates.</p>
          <pre style="white-space:pre-wrap;padding:12px 0">SELECT COUNT(*), SUM(amount) FROM orders;</pre>
          <div class="query-actions">
            <button class="btn" id="clusterExplain" onclick="runDistributedDemo(false)">Explain</button>
            <button class="btn" id="clusterRun" onclick="runDistributedDemo(true)">Explain Analyze</button>
          </div>
          <div class="cluster-work" id="clusterWorkers"></div>
          <p id="clusterResult" role="status" style="padding-top:12px"></p>
        </section>
      </div>

      <!-- Tab 3: Learned Index Benchmark -->
      <div class="tab-content" id="benchTab">
        <section class="editor-card" style="padding:16px">
          <h3>Learned Index Visualizer</h3>
          <p>Compare fitted segments, then trace a lookup through the real PGM index.</p>
          <form id="pgmDemo" class="editor-toolbar" style="gap:12px; flex-wrap:wrap">
            <label>Key distribution
              <select id="pgmDistribution">
                <option value="clustered">Clustered</option>
                <option value="uniform">Uniform</option>
              </select>
            </label>
            <label>Key <input id="pgmKey" type="number" min="0" max="1000" value="420" required></label>
            <button class="btn">Look up key</button>
          </form>
          <canvas id="pgmChart" width="900" height="380" style="display:block;width:100%;height:auto" aria-label="Chart of keys against sorted positions, showing fitted segments and lookup results" role="img"></canvas>
          <p style="color:var(--text-muted)">Gray dots: keys · Blue lines: fitted segments · Amber: prediction and search window · Green: exact match</p>
          <p id="pgmResult" role="status"></p>
        </section>
        <div class="editor-card">
          <div class="editor-toolbar">
            <div>
              <h3 style="font-size:1.1rem; margin-bottom: 4px;">Real Learned Index (PGM) vs Standard B-Tree</h3>
              <p style="font-size:0.85rem; color: var(--text-muted);">Benchmarks lookup speed & memory on live generated dataset.</p>
            </div>
            <div style="display:flex; gap:10px; align-items:center;">
              <select id="benchSize" style="background:var(--bg-card); color:var(--text-main); border:1px solid var(--border); padding:6px 12px; border-radius:6px;">
                <option value="10000">10,000 Keys</option>
                <option value="50000" selected>50,000 Keys</option>
                <option value="100000">100,000 Keys</option>
              </select>
              <button class="btn" onclick="runBenchmark()">⚡ Run Benchmark</button>
            </div>
          </div>
        </div>

        <div class="benchmark-grid" id="benchResults" style="display:none;">
          <div class="bench-card">
            <h4>Learned PGM Index Lookup</h4>
            <div class="metric-big" id="pgmLookup">-</div>
            <div class="metric-sub" id="pgmSub">O(log S) search where S segments ≪ N</div>
            <div class="bench-bar"><div class="bench-bar-fill" id="pgmBar" style="width: 20%;"></div></div>
          </div>
          <div class="bench-card">
            <h4>Standard B-Tree Lookup</h4>
            <div class="metric-big" style="color:#cbd5e1;" id="btreeLookup">-</div>
            <div class="metric-sub" id="btreeSub">O(log N) tree traversal</div>
            <div class="bench-bar"><div class="bench-bar-fill" id="btreeBar" style="width: 80%; background:#94a3b8;"></div></div>
          </div>
          <div class="bench-card" style="grid-column: span 2;">
            <h4>Benchmark Summary</h4>
            <div style="font-size: 1.25rem; font-weight: 700; color: var(--success);" id="benchSpeedup">-</div>
            <div style="font-size: 0.85rem; color: var(--text-muted); margin-top: 6px;" id="benchDetails">-</div>
          </div>
        </div>
      </div>

    </div>
  </div>

  <script>
    // Tab switching
    function switchTab(tabId, el) {{
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      el.classList.add('active');
      document.getElementById(tabId).classList.add('active');
    }}

    function setQuery(sql) {{
      const guide = document.getElementById('queryExampleGuide');
      let hint = '';
      if (sql.startsWith('SELECT a.username, p.name, o.quantity')) {{
        hint = 'Explain: look for two Join nodes. Run SQL: each row pairs an order quantity with its customer and product.';
      }} else if (sql.startsWith('SELECT count(*), sum(balance), avg(balance)')) {{
        hint = 'Explain: look for Filter below Aggregate. Run SQL: one row gives the count, total, and average for balances above 2,000.';
      }} else if (sql.startsWith('SELECT id, title, embedding <=>')) {{
        hint = 'Explain: look for Sort and Limit. Run SQL: see up to three documents ranked by distance, closest first.';
      }}
      guide.textContent = hint;
      guide.hidden = !hint;
      document.getElementById('sqlInput').value = sql;
      document.getElementById('sqlInput').focus();
    }}

    // Load table list
    async function loadTables() {{
      const container = document.getElementById('tableList');
      try {{
        const res = await fetch('/api/tables');
        const tables = await res.json();
        if (tables.length === 0) {{
          container.innerHTML = '<div class="empty-state">No tables in catalog.<br><br>Run <code>CREATE TABLE ...</code> to add one.</div>';
          return;
        }}
        container.innerHTML = tables.map(t => `
          <div class="table-item" onclick="setQuery('SELECT * FROM ${{t.name}};')">
            <div class="table-item-name">
              <span>📊 ${{t.name}}</span>
              <span class="badge">${{t.approx_rows}} rows</span>
            </div>
            <div class="table-item-meta">${{t.columns.map(c => c.name + ': ' + c.data_type).join(', ')}}</div>
          </div>
        `).join('');
      }} catch (e) {{
        container.innerHTML = '<div class="empty-state" style="color:var(--danger)">Error loading tables</div>';
      }}
    }}

    function planCard(name, details) {{
      const card = document.createElement('div');
      card.className = 'plan-node';
      const title = document.createElement('strong');
      title.textContent = name;
      card.append(title);
      for (const detail of details.filter(Boolean)) {{
        const line = document.createElement('div');
        line.className = 'plan-node-detail';
        line.textContent = detail;
        card.append(line);
      }}
      return card;
    }}

    function renderPlanTree(tree, nodes) {{
      let upstream;
      for (const node of nodes) {{
        const [name, step] = Object.entries(node)[0];
        const detail = step.table_name || step.condition || step.predicate
          || step.keys?.map(([key, asc]) => key + (asc ? ' ASC' : ' DESC')).join(', ')
          || step.columns?.join(', ')
          || (step.limit != null ? `Limit ${{step.limit}}, offset ${{step.offset}}` : '');
        const rows = step.rows != null ? `Estimated rows: ${{step.rows}}`
          : step.left_rows != null ? `Estimated input rows: ${{step.left_rows}} × ${{step.right_rows}}` : '';
        const branch = document.createElement('div');
        branch.className = 'cluster-root';
        branch.append(planCard(name, [detail, rows]));
        const inputs = document.createElement('ul');
        inputs.className = 'cluster-branches';
        const right = name === 'Join'
          ? planCard('Right input', [step.right_table, `Estimated rows: ${{step.right_rows}}`])
          : null;
        for (const input of [upstream, right].filter(Boolean)) {{
          const item = document.createElement('li');
          item.append(input);
          inputs.append(item);
        }}
        if (inputs.childElementCount) branch.append(inputs);
        upstream = branch;
      }}
      if (upstream) {{
        upstream.classList.add('sql-plan-root');
        tree.replaceChildren(upstream);
      }}
    }}

    function expandPlan() {{
      const dialog = document.getElementById('queryPlanDialog');
      dialog.append(document.getElementById('queryPlanContent'));
      dialog.showModal();
    }}

    document.getElementById('queryPlanDialog').addEventListener('close', () => {{
      document.getElementById('queryPlan').append(document.getElementById('queryPlanContent'));
      document.getElementById('expandQueryPlan').focus();
    }});

    document.getElementById('sqlInput').addEventListener('input', () => {{
      document.getElementById('queryExampleGuide').hidden = true;
    }});

    async function explainQuery(analyze = false) {{
      const sql = document.getElementById('sqlInput').value.trim();
      const button = document.getElementById('explainButton');
      const analyzeButton = document.getElementById('analyzeButton');
      const output = document.getElementById('queryPlanOutput');
      const tree = document.getElementById('queryPlanTree');
      const expandButton = document.getElementById('expandQueryPlan');
      expandButton.disabled = true;
      tree.replaceChildren();
      document.getElementById('queryPlan').hidden = false;
      if (!sql) {{
        output.textContent = 'Enter a SELECT query to explain.';
        return;
      }}

      button.disabled = true;
      analyzeButton.disabled = true;
      output.textContent = analyze ? 'Running SELECT…' : 'Planning query…';
      try {{
        const res = await fetch(analyze ? '/api/query/explain-analyze' : '/api/query/explain', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ sql }})
        }});
        if (res.status === 429) throw new Error('Too many requests. Try again shortly.');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Could not explain the query.');
        const plan = data.plan;
        renderPlanTree(tree, plan.nodes);
        expandButton.disabled = false;
        output.textContent = `Query not executed · Estimated output rows: ${{plan.estimated_rows}} · Estimated cost: ${{plan.estimated_cost ?? 'unavailable'}}`;
        if (data.actual) {{
          const actual = data.actual;
          output.textContent = `Estimated rows: ${{plan.estimated_rows}} · Actual rows: ${{actual.rows}} · Execution: ${{(actual.duration_us / 1000).toFixed(3)}} ms`;
          const paths = document.createElement('section');
          paths.setAttribute('aria-label', 'Actual access paths');
          for (const access of actual.access_paths) {{
            paths.append(planCard(access.path, [access.table, `Rows returned by access path: ${{access.rows}}`]));
          }}
          tree.prepend(paths);
        }}
      }} catch (error) {{
        output.textContent = 'Explain failed: ' + error.message;
      }} finally {{
        button.disabled = false;
        analyzeButton.disabled = false;
      }}
    }}

    // Run SQL query
    async function runQuery() {{
      const sql = document.getElementById('sqlInput').value.trim();
      if (!sql) return;

      const countEl = document.getElementById('resultsCount');
      const statusEl = document.getElementById('resultsStatus');
      const container = document.getElementById('resultsTableContainer');

      countEl.innerText = "Executing query...";
      statusEl.className = "status-badge";
      statusEl.innerText = "";

      try {{
        const res = await fetch('/api/query', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ sql }})
        }});
        const data = await res.json();

        if (!data.success) {{
          statusEl.className = "status-badge status-error";
          statusEl.innerText = "ERROR";
          countEl.innerText = `Failed in ${{data.duration_us}}µs`;
          container.innerHTML = `<div class="empty-state" style="color:var(--danger); text-align:left; font-family:monospace;">${{data.error}}</div>`;
          return;
        }}

        statusEl.className = "status-badge status-success";
        statusEl.innerText = "SUCCESS";

        if (data.affected_rows !== null && data.affected_rows !== undefined) {{
          countEl.innerText = `Query OK, ${{data.affected_rows}} row(s) affected (took ${{data.duration_us}}µs)`;
          container.innerHTML = `<div class="empty-state" style="color:var(--success);">✓ Statement executed successfully (${{data.affected_rows}} row(s) affected).</div>`;
          loadTables();
          return;
        }}

        countEl.innerText = `${{data.rows.length}} row(s) returned (took ${{data.duration_us}}µs)`;

        if (data.rows.length === 0) {{
          container.innerHTML = '<div class="empty-state">Query returned 0 rows.</div>';
          return;
        }}

        let tableHtml = '<table class="data-table"><thead><tr>';
        data.columns.forEach(col => {{
          tableHtml += `<th>${{col}}</th>`;
        }});
        tableHtml += '</tr></thead><tbody>';

        data.rows.forEach(row => {{
          tableHtml += '<tr>';
          row.forEach(cell => {{
            tableHtml += `<td>${{cell}}</td>`;
          }});
          tableHtml += '</tr>';
        }});
        tableHtml += '</tbody></table>';

        container.innerHTML = tableHtml;
        loadTables();
      }} catch (err) {{
        statusEl.className = "status-badge status-error";
        statusEl.innerText = "NETWORK ERROR";
        countEl.innerText = err.message;
      }}
    }}

    // Benchmark runner
    async function runBenchmark() {{
      const size = parseInt(document.getElementById('benchSize').value);
      const grid = document.getElementById('benchResults');
      grid.style.display = 'grid';

      document.getElementById('pgmLookup').innerText = "Running...";
      document.getElementById('btreeLookup').innerText = "Running...";
      document.getElementById('benchSpeedup').innerText = "Calculating...";
      document.getElementById('benchDetails').innerText = "Generating dataset & measuring lookups...";

      try {{
        const res = await fetch('/api/benchmark', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ size }})
        }});
        const d = await res.json();

        document.getElementById('pgmLookup').innerText = `${{d.pgm_lookup_us.toFixed(2)}} µs`;
        document.getElementById('btreeLookup').innerText = `${{d.btree_lookup_us.toFixed(2)}} µs`;

        const pgmPct = Math.min(100, (d.pgm_lookup_us / (d.pgm_lookup_us + d.btree_lookup_us)) * 100);
        const btreePct = 100 - pgmPct;
        document.getElementById('pgmBar').style.width = `${{pgmPct}}%`;
        document.getElementById('btreeBar').style.width = `${{btreePct}}%`;

        document.getElementById('benchSpeedup').innerText = `🚀 Learned PGM is ${{d.speedup.toFixed(1)}}x Faster than B-Tree!`;
        document.getElementById('benchDetails').innerText = 
          `Indexed ${{d.size.toLocaleString()}} keys into ${{d.pgm_segments}} learned segments. PGM build: ${{d.pgm_build_ms.toFixed(1)}}ms | B-Tree build: ${{d.btree_build_ms.toFixed(1)}}ms.`;
      }} catch (e) {{
        document.getElementById('benchSpeedup').innerText = "Benchmark failed: " + e.message;
      }}
    }}

    // Hotkey: ⌘+Enter or Ctrl+Enter to execute
    document.getElementById('sqlInput').addEventListener('keydown', function(e) {{
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {{
        e.preventDefault();
        runQuery();
      }}
    }});

    // AI Chat Agent
    let chatHistory = [];
    let promptHistory = JSON.parse(localStorage.getItem('shrestidb_ai_history') || '[]');
    let historyIdx = -1;
    let savedCurrentInput = '';

    // Multiline Chat Input Auto-resize, Enter / Shift+Enter, and Up/Down History navigation
    const chatInputEl = document.getElementById('chatInput');
    chatInputEl.addEventListener('keydown', function(e) {{
      if (e.key === 'Enter' && !e.shiftKey) {{
        e.preventDefault();
        sendChatMessage();
        return;
      }}

      // Navigate prompt history with ArrowUp / ArrowDown
      if (e.key === 'ArrowUp') {{
        const isCaretAtTop = this.selectionStart === 0 && this.selectionEnd === 0;
        if (isCaretAtTop && promptHistory.length > 0) {{
          if (historyIdx === -1) {{
            savedCurrentInput = this.value;
            historyIdx = promptHistory.length - 1;
          }} else if (historyIdx > 0) {{
            historyIdx--;
          }}
          this.value = promptHistory[historyIdx] || '';
          this.style.height = 'auto';
          this.style.height = Math.min(this.scrollHeight, 160) + 'px';
          e.preventDefault();
          this.setSelectionRange(this.value.length, this.value.length);
        }}
      }} else if (e.key === 'ArrowDown') {{
        const isCaretAtEnd = this.selectionStart === this.value.length && this.selectionEnd === this.value.length;
        if (isCaretAtEnd && historyIdx !== -1) {{
          if (historyIdx < promptHistory.length - 1) {{
            historyIdx++;
            this.value = promptHistory[historyIdx];
          }} else {{
            historyIdx = -1;
            this.value = savedCurrentInput;
          }}
          this.style.height = 'auto';
          this.style.height = Math.min(this.scrollHeight, 160) + 'px';
          e.preventDefault();
          this.setSelectionRange(this.value.length, this.value.length);
        }}
      }}
    }});
    chatInputEl.addEventListener('input', function() {{
      if (historyIdx === -1) {{
        savedCurrentInput = this.value;
      }}
      this.style.height = 'auto';
      this.style.height = Math.min(this.scrollHeight, 160) + 'px';
    }});

    async function sendChatMessage(customText) {{
      const input = document.getElementById('chatInput');
      const text = customText || input.value.trim();
      if (!text) return;

      // Save to prompt history (avoid consecutive duplicates)
      if (promptHistory.length === 0 || promptHistory[promptHistory.length - 1] !== text) {{
        promptHistory.push(text);
        if (promptHistory.length > 100) promptHistory.shift();
        try {{ localStorage.setItem('shrestidb_ai_history', JSON.stringify(promptHistory)); }} catch(e) {{}}
      }}
      historyIdx = -1;
      savedCurrentInput = '';

      if (!customText) {{
        input.value = '';
        input.style.height = 'auto';
      }}

      const container = document.getElementById('chatMessages');

      const userBubble = document.createElement('div');
      userBubble.className = 'chat-bubble user';
      userBubble.innerText = text;
      container.appendChild(userBubble);
      container.scrollTop = container.scrollHeight;

      const thinkingBubble = document.createElement('div');
      thinkingBubble.className = 'chat-bubble assistant';
      thinkingBubble.innerHTML = '<span style="color:var(--text-muted)">Thinking & generating SQL...</span>';
      container.appendChild(thinkingBubble);
      container.scrollTop = container.scrollHeight;

      try {{
        const res = await fetch('/api/chat', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ message: text, history: chatHistory }})
        }});
        const data = await res.json();

        chatHistory.push({{ role: 'user', content: text }});
        chatHistory.push({{ role: 'assistant', content: data.response }});

        let isOffline = data.provider && (data.provider.includes('Offline') || data.provider.includes('Unconfigured') || data.provider.includes('Fallback'));
        let badgeClass = isOffline ? 'chat-provider-badge fallback' : 'chat-provider-badge';
        let badgeIcon = isOffline ? '⚠️' : '⚡';
        let providerHtml = data.provider ? `<div class="${{badgeClass}}">${{badgeIcon}} ${{data.provider}}</div>` : '';

        let html = `${{providerHtml}}<div>${{data.response.replace(/\n/g, '<br>')}}</div>`;
        if (data.sql) {{
          // Use a data attribute to safely carry the SQL — avoids escaping bugs in onclick strings
          html += `
            <div class="chat-sql-box">
              <button class="chat-sql-btn js-open-in-editor">Open in SQL Editor</button>
              <code>${{data.sql}}</code>
            </div>
          `;
        }}
        if (data.results && data.results.success && data.results.rows.length > 0) {{
          html += '<div style="margin-top:10px; max-height:180px; overflow:auto;"><table class="data-table"><thead><tr>';
          data.results.columns.forEach(c => {{ html += `<th>${{c}}</th>`; }});
          html += '</tr></thead><tbody>';
          data.results.rows.slice(0, 5).forEach(r => {{
            html += '<tr>' + r.map(cell => `<td>${{cell}}</td>`).join('') + '</tr>';
          }});
          html += '</tbody></table></div>';
          html += `<div style="font-size:0.75rem; color:var(--text-muted); margin-top:6px;">⚡ Query returned ${{data.results.rows.length}} row(s) in ${{data.results.duration_us}}µs</div>`;
        }}
        if (data.suggestions && data.suggestions.length > 0) {{
          html += '<div class="chat-suggestions">';
          data.suggestions.forEach(s => {{
            html += `<button class="chat-chip js-suggestion" data-msg="${{s.replace(/"/g, '&quot;')}}">${{s}}</button>`;
          }});
          html += '</div>';
        }}

        thinkingBubble.innerHTML = html;

        // Wire up "Open in SQL Editor" safely with a real event listener (not an inline onclick string)
        const openBtn = thinkingBubble.querySelector('.js-open-in-editor');
        if (openBtn && data.sql) {{
          openBtn.addEventListener('click', function() {{
            setQuery(data.sql);
            switchTab('queryTab', document.querySelectorAll('.tab')[0]);
          }});
        }}
        // Wire up suggestion chips the same safe way
        thinkingBubble.querySelectorAll('.js-suggestion').forEach(function(chip) {{
          chip.addEventListener('click', function() {{
            sendChatMessage(chip.dataset.msg);
          }});
        }});

        container.scrollTop = container.scrollHeight;
        loadTables();
      }} catch (err) {{
        thinkingBubble.innerHTML = `<span style="color:var(--danger)">AI Chat Error: ${{err.message}}</span>`;
      }}
    }}

    // AI Provider info loader
    async function loadAiInfo() {{
      try {{
        const res = await fetch('/api/ai/info');
        const d = await res.json();
        const activeEl = document.getElementById('aiActiveBackend');
        const infoEl = document.getElementById('aiBackendInfo');
        if (activeEl && infoEl) {{
          activeEl.innerText = `${{d.provider}} (${{d.model}})`;
          infoEl.innerText = `Endpoint: ${{d.endpoint}}`;
        }}
      }} catch (e) {{}}
    }}

    // Initial load
    loadTables();
    loadAiInfo();
    async function runDistributedDemo(analyze) {{
      const button = document.getElementById('clusterRun');
      const explain = document.getElementById('clusterExplain');
      const workers = document.getElementById('clusterWorkers');
      const result = document.getElementById('clusterResult');
      workers.replaceChildren();
      const root = document.createElement('div');
      root.className = 'cluster-root';
      const merge = planCard('Coordinator merge', ['Combine partial COUNT and SUM']);
      const branches = document.createElement('ul');
      branches.className = 'cluster-branches';
      branches.setAttribute('aria-label', 'Worker inputs');
      root.append(merge, branches);
      workers.append(root);
      const addWorker = (id, details) => {{
        const item = document.createElement('li');
        item.append(planCard('Worker ' + id, ['Scan shard → partial aggregate', ...details]));
        branches.append(item);
      }};
      if (!analyze) {{
        for (const id of {cluster_workers}) addWorker(id, []);
        result.textContent = 'Plan only. No workers contacted.';
        return;
      }}
      button.disabled = true;
      explain.disabled = true;
      result.textContent = 'Waiting for all workers…';
      try {{
        const response = await fetch('/api/query/distributed-demo', {{ method: 'POST' }});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Distributed query failed.');
        for (const worker of data.workers) {{
          addWorker(worker.worker, [
            `Rows read: ${{worker.rows_read}}`,
            `Partial count: ${{worker.count}} · Partial sum: ${{worker.sum}}`,
            `Execution: ${{worker.execution_us}} µs`
          ]);
        }}
        result.textContent = `Merged count: ${{data.count}} · Merged sum: ${{data.sum}} · Coordinator elapsed: ${{data.elapsed_us}} µs`;
      }} catch (error) {{
        result.textContent = error.message;
      }} finally {{
        button.disabled = false;
        explain.disabled = false;
      }}
    }}

    const pgmForm = document.getElementById('pgmDemo');
    const pgmChart = document.getElementById('pgmChart');
    function drawPgm(data, key) {{
      const ctx = pgmChart.getContext('2d');
      const x = value => 75 + value / 1000 * 795;
      const y = rank => 328 - rank / (data.keys.length - 1) * 290;
      ctx.clearRect(0, 0, pgmChart.width, pgmChart.height);
      ctx.font = '17px system-ui';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('Sorted position', 20, 24);
      ctx.fillText('Key', 455, 372);
      ctx.strokeStyle = '#64748b';
      ctx.strokeRect(75, 38, 795, 290);
      for (const tick of [0, 250, 500, 750, 1000]) ctx.fillText(tick, x(tick) - 10, 351);
      for (const rank of [0, 50, 100, 149]) ctx.fillText(rank, 32, y(rank) + 5);
      if (data.window) {{
        const [low, high] = data.window;
        ctx.fillStyle = 'rgba(251,191,36,0.18)';
        ctx.fillRect(75, y(high), 795, Math.max(2, y(low) - y(high)));
      }}
      const dot = (keyValue, rank, radius, color) => {{
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x(keyValue), y(rank), radius, 0, 2 * Math.PI);
        ctx.fill();
      }};
      data.keys.forEach((value, rank) => dot(value, rank, 2, '#94a3b8'));
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      for (const [[k1, r1], [k2, r2]] of data.lines) {{
        ctx.beginPath();
        ctx.moveTo(x(k1), y(r1));
        ctx.lineTo(x(k2), y(r2));
        ctx.stroke();
      }}
      if (data.predicted != null) dot(key, data.predicted, 7, '#fbbf24');
      if (data.found != null) dot(key, data.found, 4, '#4ade80');
    }}

    pgmForm.addEventListener('submit', async event => {{
      event.preventDefault();
      const button = pgmForm.querySelector('button');
      const result = document.getElementById('pgmResult');
      button.disabled = true;
      result.textContent = 'Looking up key…';
      const key = document.getElementById('pgmKey').valueAsNumber;
      try {{
        const response = await fetch('/api/pgm-demo', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ key, clustered: document.getElementById('pgmDistribution').value === 'clustered' }})
        }});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Lookup failed.');
        drawPgm(data, key);
        const fit = `${{data.keys.length}} keys · ${{data.lines.length}} fitted segment(s)`;
        result.textContent = data.window
          ? `${{fit}} · Key ${{key}} · Predicted position ${{data.predicted}} · Window ${{data.window.join('–')}} · ${{data.found == null ? 'No exact match' : 'Found at position ' + data.found}}`
          : `${{fit}} · Key ${{key}} falls outside the fitted segments; no search window or exact match.`;
      }} catch (error) {{
        result.textContent = error.message;
      }} finally {{
        button.disabled = false;
      }}
    }});
  </script>
</body>
</html>
"##, wal_path = wal_path, VERSION = VERSION, cluster_workers = serde_json::json!(crate::distributed::demo::WORKERS));

    if demo_mode {
        html = html.replace(
            r#"<span class="badge">v"#,
            r#"<span class="badge" style="background:rgba(245,158,11,0.2);border-color:#f59e0b;color:#f59e0b;">PUBLIC DEMO</span> <span class="badge">v"#
        );
    }
    html
}
