use std::future::Future;
use std::time::Duration;

use tokio::time::sleep;

use crate::{error::LLMError, LLMProvider};

use super::config::ResilienceConfig;

const REQUEST_TIMEOUT: u16 = 408;
const TOO_MANY_REQUESTS: u16 = 429;

/// Resilient wrapper that retries transient failures using exponential backoff.
pub struct ResilientLLM {
    pub(super) inner: Box<dyn LLMProvider>,
    pub(super) cfg: ResilienceConfig,
}

impl ResilientLLM {
    /// Creates a new resilient wrapper around an existing provider.
    pub fn new(inner: Box<dyn LLMProvider>, cfg: ResilienceConfig) -> Self {
        Self { inner, cfg }
    }

    pub(super) async fn retry<F, Fut, T>(&self, mut op: F) -> Result<T, LLMError>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T, LLMError>>,
    {
        let mut attempts_left = self.cfg.max_attempts;
        let mut idx = 0usize;
        let mut last_err: Option<LLMError> = None;

        while attempts_left > 0 {
            match op().await {
                Ok(value) => return Ok(value),
                Err(err) => {
                    if attempts_left == 1 || !Self::is_retryable(&err) {
                        return Err(err);
                    }
                    // A provider that said how long to wait gets at least
                    // that long; a wait beyond the retry budget is its
                    // answer, handed back as it is.
                    let asked = Self::retry_after(&err);
                    if asked.is_some_and(|wait| wait > Duration::from_millis(self.cfg.max_delay_ms))
                    {
                        return Err(err);
                    }
                    last_err = Some(err);
                    self.backoff_sleep(idx, asked).await;
                    attempts_left -= 1;
                    idx += 1;
                }
            }
        }

        Err(LLMError::RetryExceeded {
            attempts: self.cfg.max_attempts,
            last_error: last_err.map(|e| e.to_string()).unwrap_or_default(),
        })
    }

    fn is_retryable(err: &LLMError) -> bool {
        match err {
            LLMError::HttpError(_) => true,
            LLMError::ProviderError(_) => true,
            LLMError::ResponseFormatError { .. } => true,
            LLMError::UpstreamStatus { status, .. } => {
                *status == REQUEST_TIMEOUT || *status == TOO_MANY_REQUESTS || *status >= 500
            }
            LLMError::JsonError(_) => true,
            LLMError::Generic(_) => true,
            LLMError::RetryExceeded { .. } => false,
            LLMError::AuthError(_) => false,
            LLMError::InvalidRequest(_) => false,
            LLMError::ToolConfigError(_) => false,
        }
    }

    fn retry_after(err: &LLMError) -> Option<Duration> {
        match err {
            LLMError::UpstreamStatus { rate_limit, .. } => rate_limit.retry_after,
            _ => None,
        }
    }

    /// Sleeps the backoff for `attempt_index`, and at least `at_least`.
    async fn backoff_sleep(&self, attempt_index: usize, at_least: Option<Duration>) {
        let mut delay = self
            .cfg
            .base_delay_ms
            .saturating_mul(1u64 << attempt_index.min(16));
        delay = delay.min(self.cfg.max_delay_ms);
        if self.cfg.jitter {
            let span = (delay / 2).max(1);
            let jitter = ((attempt_index as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1))
                % span;
            delay = delay.saturating_sub(jitter);
        }
        sleep(Duration::from_millis(delay).max(at_least.unwrap_or(Duration::ZERO))).await;
    }
}

impl LLMProvider for ResilientLLM {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RateLimitInfo;
    use crate::resilient_llm::config::ResilienceConfig;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn wrapper() -> ResilientLLM {
        // Never called: `retry` only runs the operation it is given.
        let inner = crate::builder::LLMBuilder::new()
            .backend(crate::builder::LLMBackend::OpenAI)
            .api_key("unused")
            .build()
            .unwrap();
        ResilientLLM::new(
            inner,
            ResilienceConfig {
                max_attempts: 3,
                base_delay_ms: 1,
                max_delay_ms: 1_000,
                jitter: false,
            },
        )
    }

    fn rate_limited(retry_after: Duration) -> LLMError {
        LLMError::UpstreamStatus {
            status: 429,
            message: "Azure OpenAI API returned error status: 429".into(),
            body: String::new(),
            rate_limit: Box::new(RateLimitInfo {
                retry_after: Some(retry_after),
                ..RateLimitInfo::default()
            }),
        }
    }

    #[tokio::test]
    async fn a_short_retry_after_is_waited_out() {
        let calls = AtomicUsize::new(0);
        let started = std::time::Instant::now();
        let result = wrapper()
            .retry(|| async {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(rate_limited(Duration::from_millis(150)))
                } else {
                    Ok(())
                }
            })
            .await;
        assert!(result.is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(started.elapsed() >= Duration::from_millis(150));
    }

    #[tokio::test]
    async fn a_retry_after_beyond_the_budget_is_returned_at_once() {
        let calls = AtomicUsize::new(0);
        let result: Result<(), _> = wrapper()
            .retry(|| async {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(rate_limited(Duration::from_secs(20)))
            })
            .await;
        assert!(matches!(
            result,
            Err(LLMError::UpstreamStatus { status: 429, .. })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
