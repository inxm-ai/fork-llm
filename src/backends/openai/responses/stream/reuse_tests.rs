//! A finished Responses stream leaves its connection reusable: an upstream
//! that keeps connections alive counts how many it had to accept.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::chat::StreamChunk;

use super::drain::BODY_DRAIN_LIMIT;
use super::{create_responses_stream_chunks, create_responses_stream_responses};

const CALLS: usize = 4;
/// Long enough for the background read to hand the connection back.
const BETWEEN_CALLS: Duration = Duration::from_millis(300);
/// The last-chunk marker comes this long after the terminal event.
const LATE: BodyEnd = BodyEnd::After(Duration::from_millis(100));

const COMPLETED: &str = concat!(
    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n",
);
const FAILED: &str = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"server_error\",\"message\":\"The model failed\"}}}\n\n";

/// When the upstream ends the body, after the terminal event.
#[derive(Clone, Copy)]
enum BodyEnd {
    After(Duration),
    Never,
}

/// How the upstream answers a request.
#[derive(Clone, Copy)]
struct Answer {
    events: &'static str,
    /// How long the model takes before it answers.
    after: Duration,
    body_end: BodyEnd,
}

impl Answer {
    fn at_once(events: &'static str, body_end: BodyEnd) -> Self {
        Self {
            events,
            after: Duration::ZERO,
            body_end,
        }
    }
}

async fn read_request(conn: &mut TcpStream) -> bool {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        match conn.read(&mut chunk).await {
            Ok(n) if n > 0 => buf.extend_from_slice(&chunk[..n]),
            _ => return false,
        }
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            return true;
        }
    }
}

/// Answers every request on the connection with the events as one chunk, and
/// the last-chunk marker in a later write, as a real server sends it. A body
/// that never ends reports when the client closes the connection.
async fn serve(mut conn: TcpStream, answer: Answer, closed: mpsc::UnboundedSender<()>) {
    while read_request(&mut conn).await {
        tokio::time::sleep(answer.after).await;
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{}\r\n",
            answer.events.len(),
            answer.events
        );
        if conn.write_all(head.as_bytes()).await.is_err() {
            return;
        }
        match answer.body_end {
            BodyEnd::After(pause) => tokio::time::sleep(pause).await,
            BodyEnd::Never => {
                // Nothing more is sent to it: the read returns when it closes.
                let _ = conn.read(&mut [0u8; 1]).await;
                let _ = closed.send(());
                return;
            }
        }
        if conn.write_all(b"0\r\n\r\n").await.is_err() {
            return;
        }
    }
}

struct Upstream {
    addr: SocketAddr,
    accepted: Arc<AtomicUsize>,
    closed: mpsc::UnboundedReceiver<()>,
    client: reqwest::Client,
}

impl Upstream {
    async fn start(answer: Answer) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let count = accepted.clone();
        let (closed_tx, closed) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok((conn, _)) = listener.accept().await {
                count.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(serve(conn, answer, closed_tx.clone()));
            }
        });
        Self {
            addr,
            accepted,
            closed,
            client: reqwest::Client::new(),
        }
    }

    async fn call(&self) -> reqwest::Response {
        self.client
            .post(format!("http://{}/responses", self.addr))
            .send()
            .await
            .unwrap()
    }

    fn connections(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }
}

#[tokio::test]
async fn response_streams_read_to_the_end_reuse_their_connection() {
    let upstream = Upstream::start(Answer::at_once(COMPLETED, LATE)).await;
    for _ in 0..CALLS {
        let mut stream = create_responses_stream_responses(upstream.call().await, false);
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
        tokio::time::sleep(BETWEEN_CALLS).await;
    }
    assert_eq!(upstream.connections(), 1);
}

#[tokio::test]
async fn chunk_streams_read_to_the_end_reuse_their_connection() {
    let upstream = Upstream::start(Answer::at_once(COMPLETED, LATE)).await;
    for _ in 0..CALLS {
        let mut stream = create_responses_stream_chunks(upstream.call().await);
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
        tokio::time::sleep(BETWEEN_CALLS).await;
    }
    assert_eq!(upstream.connections(), 1);
}

#[tokio::test]
async fn a_chunk_stream_dropped_at_done_reuses_its_connection() {
    let upstream = Upstream::start(Answer::at_once(COMPLETED, LATE)).await;
    for _ in 0..CALLS {
        let mut stream = create_responses_stream_chunks(upstream.call().await);
        loop {
            let item = stream.next().await.expect("the stream ends with Done");
            if matches!(item.unwrap(), StreamChunk::Done { .. }) {
                break;
            }
        }
        drop(stream);
        tokio::time::sleep(BETWEEN_CALLS).await;
    }
    assert_eq!(upstream.connections(), 1);
}

#[tokio::test]
async fn a_response_stream_dropped_at_its_failure_reuses_its_connection() {
    let upstream = Upstream::start(Answer::at_once(FAILED, LATE)).await;
    for _ in 0..CALLS {
        let mut stream = create_responses_stream_responses(upstream.call().await, false);
        loop {
            let item = stream.next().await.expect("the stream names its failure");
            if item.is_err() {
                break;
            }
        }
        drop(stream);
        tokio::time::sleep(BETWEEN_CALLS).await;
    }
    assert_eq!(upstream.connections(), 1);
}

/// Calls that follow each other faster than the body ends overlap its read
/// and need more than one connection, but not one each.
#[tokio::test]
async fn back_to_back_calls_share_a_few_connections() {
    const BACK_TO_BACK_CALLS: usize = 12;
    // The body ends two answers later, so up to three calls overlap.
    const AT_MOST: usize = 4;
    let upstream = Upstream::start(Answer {
        events: COMPLETED,
        after: Duration::from_millis(50),
        body_end: LATE,
    })
    .await;
    for _ in 0..BACK_TO_BACK_CALLS {
        let mut stream = create_responses_stream_chunks(upstream.call().await);
        loop {
            let item = stream.next().await.expect("the stream ends with Done");
            if matches!(item.unwrap(), StreamChunk::Done { .. }) {
                break;
            }
        }
    }
    assert!(
        upstream.connections() <= AT_MOST,
        "{BACK_TO_BACK_CALLS} calls took {} connections",
        upstream.connections()
    );
}

#[tokio::test]
async fn a_body_that_stays_open_holds_neither_the_stream_nor_the_connection() {
    let mut upstream = Upstream::start(Answer::at_once(COMPLETED, BodyEnd::Never)).await;
    let mut stream = create_responses_stream_responses(upstream.call().await, false);
    let read_to_the_end = async {
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(1), read_to_the_end)
        .await
        .expect("the stream ends at its terminal event");

    // The client lives on, so only the read giving up closes the connection.
    let still_reading = BODY_DRAIN_LIMIT / 2;
    assert!(
        tokio::time::timeout(still_reading, upstream.closed.recv())
            .await
            .is_err(),
        "the rest of the body is waited for"
    );
    tokio::time::timeout(BODY_DRAIN_LIMIT, upstream.closed.recv())
        .await
        .expect("a body that stays open is given up");
}
