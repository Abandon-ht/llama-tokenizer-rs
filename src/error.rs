use std::fmt;

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    InvalidVocabulary(String),
    UnsupportedTokenizerType(String),
    MissingFile(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Io(e) => write!(f, "IO error: {}", e),
            TokenizerError::Json(e) => write!(f, "JSON error: {}", e),
            TokenizerError::InvalidVocabulary(s) => write!(f, "Invalid vocabulary: {}", s),
            TokenizerError::UnsupportedTokenizerType(s) => {
                write!(f, "Unsupported tokenizer type: {}", s)
            }
            TokenizerError::MissingFile(s) => write!(f, "Missing file: {}", s),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        TokenizerError::Io(e)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        TokenizerError::Json(e)
    }
}
