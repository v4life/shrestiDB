//! ShrestiDB Web Studio binary
//!
//! Launches the local Web Studio & Query GUI for ShrestiDB.

use std::sync::Arc;
use shrestidb::execution::QueryExecutor;
use shrestidb::studio::StudioServer;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if let Some(worker) = args.peek().and_then(|arg| arg.strip_prefix("--worker=")) {
        return shrestidb::distributed::demo::run_worker(worker.parse()?).await;
    }
    let mut distributed_demo = false;
    let mut wal_path = "shrestidb.wal".to_string();
    let mut host = std::env::var("HOST")
        .or_else(|_| std::env::var("SHRESTIDB_HOST"))
        .unwrap_or_else(|_| "0.0.0.0".to_string());
    let mut port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080u16);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--distributed-demo" => distributed_demo = true,
            "-h" | "--host" => {
                if let Some(h) = args.next() {
                    host = h;
                }
            }
            "-p" | "--port" => {
                if let Some(p) = args.next() {
                    port = p.parse().unwrap_or(8080);
                }
            }
            "-w" | "--wal" => {
                if let Some(w) = args.next() {
                    wal_path = w;
                }
            }
            s if s.starts_with("--host=") => {
                host = s.trim_start_matches("--host=").to_string();
            }
            s if s.starts_with("--port=") => {
                port = s.trim_start_matches("--port=").parse().unwrap_or(8080);
            }
            s if s.starts_with("--wal=") => {
                wal_path = s.trim_start_matches("--wal=").to_string();
            }
            s if !s.starts_with('-') => {
                wal_path = s.to_string();
            }
            _ => {}
        }
    }

    println!("Initializing ShrestiDB engine...");
    let executor = Arc::new(QueryExecutor::open(&wal_path)?);
    let mut studio = StudioServer::new(executor, wal_path);
    if distributed_demo {
        host = "127.0.0.1".to_string();
        studio = studio.with_distributed_demo();
    }
    let studio = Arc::new(studio);

    studio.run_on(&host, port).await?;

    Ok(())
}
