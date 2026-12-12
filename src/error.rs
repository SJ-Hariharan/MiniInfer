//! Error type for the runtime. Library code returns `MiError`; the CLI wraps it in `anyhow`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MiError {
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("invalid model configuration: {0}")]
    Config(String),
    #[error("invalid weights: {0}")]
    Weights(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error(
        "context limit exceeded: need {needed} positions but the session was created with max_ctx {max_ctx}"
    )]
    ContextFull { needed: usize, max_ctx: usize },
    #[error("memory budget exceeded: {0}")]
    OutOfMemory(String),
    #[error("kv cache error: {0}")]
    Cache(String),
    #[error("numerical error: {0}")]
    Numerical(String),
    #[error("device error: {0}")]
    Device(String),
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, MiError>;
