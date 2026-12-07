//! Loopback-only scatter/gather demo over independently owned sample shards.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;

use crate::execution::{catalog::Catalog, QueryExecutor};

pub const QUERY: &str = "SELECT COUNT(*), SUM(amount) FROM orders";
pub const WORKERS: [u8; 3] = [1, 2, 3];
const TIMEOUT: Duration = Duration::from_secs(3);
const MAX_REPLY: u64 = 1024;

fn address(worker: u8) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 9170 + u16::from(worker)))
}

#[derive(Serialize, Deserialize)]
struct Partial {
    worker: u8,
    rows_read: usize,
    count: u64,
    sum: f64,
    execution_us: u128,
}

pub async fn run_worker(worker: u8) -> Result<()> {
    let values = match worker {
        1 => "(1, 30), (3, 70), (5, 120)",
        2 => "(2, 40), (4, 90), (6, 150)",
        3 => "(7, 50), (8, 110), (9, 140)",
        _ => bail!("Worker must be 1, 2, or 3"),
    };
    let executor = QueryExecutor::new(Catalog::new());
    executor.execute_sql("CREATE TABLE orders (id INT PRIMARY KEY, amount INT)")?;
    executor.execute_sql(&format!("INSERT INTO orders VALUES {values}"))?;
    let plan = executor.explain(QUERY)?;
    let listener = TcpListener::bind(address(worker)).await?;
    println!("Worker {worker} ready on {}", listener.local_addr()?);
    loop {
        let (mut stream, _) = listener.accept().await?;
        let result = timeout(TIMEOUT, async {
            // A single command byte selects the built-in read-only aggregate.
            if stream.read_u8().await? != 1 {
                bail!("Unknown demo command");
            }
            let start = Instant::now();
            let mut rows_read = 0;
            let rows = executor.execute_with_access_paths(&plan, |_, _, rows| rows_read += rows)?;
            let execution_us = start.elapsed().as_micros();
            let row = rows.first().filter(|row| row.len() == 2).context("Expected COUNT and SUM")?;
            let reply = Partial {
                worker,
                rows_read,
                count: row[0].parse()?,
                sum: row[1].parse()?,
                execution_us,
            };
            stream.write_all(&serde_json::to_vec(&reply)?).await?;
            stream.shutdown().await?;
            Ok::<_, anyhow::Error>(())
        }).await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!("Worker {worker}: {error}"),
            Err(_) => eprintln!("Worker {worker}: request timed out"),
        }
    }
}

async fn fetch_partial(worker: u8) -> Result<Partial> {
    async {
        let mut stream = TcpStream::connect(address(worker)).await?;
        stream.write_u8(1).await?;
        let mut reply = Vec::new();
        stream.take(MAX_REPLY + 1).read_to_end(&mut reply).await?;
        if reply.len() as u64 > MAX_REPLY {
            bail!("reply too large");
        }
        let partial: Partial = serde_json::from_slice(&reply)?;
        if partial.worker != worker {
            bail!("unexpected worker ID");
        }
        Ok(partial)
    }.await.with_context(|| format!("Worker {worker} did not return a valid result"))
}

pub async fn aggregate() -> Result<serde_json::Value> {
    let start = Instant::now();
    let mut pending = tokio::task::JoinSet::new();
    for worker in WORKERS {
        pending.spawn(async move {
            timeout(TIMEOUT, fetch_partial(worker)).await
                .with_context(|| format!("Worker {worker} timed out"))?
        });
    }
    let mut workers = Vec::with_capacity(WORKERS.len());
    while let Some(reply) = pending.join_next().await {
        workers.push(reply??);
    }
    workers.sort_by_key(|reply| reply.worker);
    let count = workers.iter().try_fold(0u64, |total, reply| {
        total.checked_add(reply.count).context("COUNT overflow")
    })?;
    let sum: f64 = workers.iter().map(|reply| reply.sum).sum();
    if !sum.is_finite() {
        bail!("SUM is not finite");
    }
    Ok(serde_json::json!({
        "count": count, "sum": sum, "elapsed_us": start.elapsed().as_micros(),
        "workers": workers,
    }))
}
