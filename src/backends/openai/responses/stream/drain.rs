//! What is left of a Responses stream's HTTP body after its terminal event.

use std::time::Duration;

use bytes::Bytes;
use futures::stream::{Stream, StreamExt};

/// How long the rest of the body may take before the connection is given up.
pub(super) const BODY_DRAIN_LIMIT: Duration = Duration::from_secs(2);

/// Reads the rest of the body in the background, so the HTTP client can reuse
/// the connection: a body dropped unread closes it. The caller's stream has
/// ended and does not wait. Outside a Tokio runtime the body is dropped.
pub(super) fn drain_for_reuse<S>(mut upstream: S)
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static,
{
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    runtime.spawn(async move {
        let rest_of_body = async { while let Some(Ok(_)) = upstream.next().await {} };
        let _ = tokio::time::timeout(BODY_DRAIN_LIMIT, rest_of_body).await;
    });
}
