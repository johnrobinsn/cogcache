use thiserror::Error;

#[derive(Debug, Error)]
pub enum CogCacheError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Embedder error: {0}")]
    Embedder(String),

    #[error("Download error: {0}")]
    Download(String),

    #[error("Invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, CogCacheError>;
