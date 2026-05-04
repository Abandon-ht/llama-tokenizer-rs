use crate::error::TokenizerError;
use std::collections::HashMap;

pub type TokenId = i32;

pub const TOKEN_NULL: TokenId = -1;

#[derive(Debug, Clone)]
pub struct TokenData {
    pub text: String,
    pub score: f32,
    pub attr: TokenAttr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAttr {
    Unknown,
    Unused,
    Normal,
    Control,
    UserDefined,
    Byte,
    Normalized,
}

#[derive(Debug, Clone)]
pub struct Vocabulary {
    pub token_to_id: HashMap<String, TokenId>,
    pub id_to_token: Vec<TokenData>,
    pub bpe_ranks: HashMap<(String, String), i32>,
    pub special_bos_id: TokenId,
    pub special_eos_id: TokenId,
    pub special_unk_id: TokenId,
    pub special_pad_id: TokenId,
    pub add_space_prefix: bool,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl Vocabulary {
    pub fn new() -> Self {
        Self {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            bpe_ranks: HashMap::new(),
            special_bos_id: TOKEN_NULL,
            special_eos_id: TOKEN_NULL,
            special_unk_id: TOKEN_NULL,
            special_pad_id: TOKEN_NULL,
            add_space_prefix: false,
            add_bos: false,
            add_eos: false,
        }
    }

    pub fn text_to_token(&self, text: &str) -> TokenId {
        self.token_to_id.get(text).copied().unwrap_or(TOKEN_NULL)
    }

    pub fn n_tokens(&self) -> u32 {
        self.id_to_token.len() as u32
    }

    pub fn token_to_byte(&self, id: TokenId) -> Option<u8> {
        if let Some(data) = self.id_to_token.get(id as usize) {
            if data.attr == TokenAttr::Byte {
                // Try <0xXX> format
                if data.text.len() == 6
                    && data.text.starts_with("<0x")
                    && data.text.ends_with('>')
                {
                    if let Ok(val) = u8::from_str_radix(&data.text[3..5], 16) {
                        return Some(val);
                    }
                }
                // Try GPT-2 byte encoding format
                if let Some(b) = crate::unicode::unicode_utf8_to_byte(&data.text) {
                    return Some(b);
                }
            }
        }
        None
    }

    pub fn byte_to_token(&self, byte: u8, use_byte_fallback: bool) -> TokenId {
        if use_byte_fallback {
            let byte_str = crate::unicode::unicode_byte_to_utf8(byte);
            if let Some(&id) = self.token_to_id.get(&byte_str) {
                return id;
            }
        }
        // Try <0xXX> format (SPM style)
        let hex = format!("<0x{:02X}>", byte);
        if let Some(&id) = self.token_to_id.get(&hex) {
            return id;
        }
        // Try <0xXX> lowercase hex
        let hex_lower = format!("<0x{:02x}>", byte);
        if let Some(&id) = self.token_to_id.get(&hex_lower) {
            return id;
        }
        // Try raw byte
        if let Some(&id) = self.token_to_id.get(&(byte as char).to_string()) {
            return id;
        }
        TOKEN_NULL
    }

    pub fn find_bpe_rank(&self, left: &str, right: &str) -> i32 {
        self.bpe_ranks
            .get(&(left.to_string(), right.to_string()))
            .copied()
            .unwrap_or(-1)
    }

    pub fn add_token(&mut self, text: String, score: f32, attr: TokenAttr) -> TokenId {
        let id = self.id_to_token.len() as TokenId;
        self.id_to_token.push(TokenData {
            text: text.clone(),
            score,
            attr,
        });
        self.token_to_id.insert(text, id);
        id
    }

    /// Load vocabulary from GPT-2 style files: vocab.json + merges.txt
    pub fn from_gpt2_files(vocab_path: &str, merges_path: &str) -> Result<Self, TokenizerError> {
        let vocab_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(vocab_path)?)?;
        let mut vocab = Vocabulary::new();

        if let Some(obj) = vocab_json.as_object() {
            for (token, id_val) in obj {
                let id = id_val.as_i64().unwrap_or(-1) as TokenId;
                // Expand vocab vector if needed
                while vocab.id_to_token.len() <= id as usize {
                    vocab.id_to_token.push(TokenData {
                        text: String::new(),
                        score: 0.0,
                        attr: TokenAttr::Normal,
                    });
                }
                vocab.id_to_token[id as usize] = TokenData {
                    text: token.clone(),
                    score: 0.0,
                    attr: TokenAttr::Normal,
                };
                vocab.token_to_id.insert(token.clone(), id);
            }
        }

        // Load merges
        let merges_content = std::fs::read_to_string(merges_path)?;
        let mut rank = 0;
        for line in merges_content.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 2 {
                vocab.bpe_ranks.insert(
                    (parts[0].to_string(), parts[1].to_string()),
                    rank,
                );
                rank += 1;
            }
        }

        Ok(vocab)
    }

    /// Load vocabulary from a HuggingFace tokenizer.json file.
    pub fn from_tokenizer_json(path: &str) -> Result<Self, TokenizerError> {
        let content = std::fs::read_to_string(path)?;
        let json: serde_json::Value = serde_json::from_str(&content)?;
        let mut vocab = Vocabulary::new();

        let model = json
            .get("model")
            .ok_or_else(|| TokenizerError::InvalidVocabulary("missing model section".into()))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| TokenizerError::InvalidVocabulary("missing vocab".into()))?;

        // Collect tokens and sort by id to maintain order
        let mut tokens: Vec<(String, i64)> = vocab_obj
            .iter()
            .filter_map(|(k, v)| v.as_i64().map(|id| (k.clone(), id)))
            .collect();
        tokens.sort_by_key(|(_, id)| *id);

        for (token, id) in tokens {
            let id = id as TokenId;
            while vocab.id_to_token.len() <= id as usize {
                vocab.id_to_token.push(TokenData {
                    text: String::new(),
                    score: 0.0,
                    attr: TokenAttr::Normal,
                });
            }
            vocab.id_to_token[id as usize] = TokenData {
                text: token.clone(),
                score: 0.0,
                attr: TokenAttr::Normal,
            };
            vocab.token_to_id.insert(token, id);
        }

        // Load merges if BPE
        if let Some(merges) = model.get("merges").and_then(|m| m.as_array()) {
            for (rank, merge) in merges.iter().enumerate() {
                if let Some(s) = merge.as_str() {
                    let parts: Vec<&str> = s.split_whitespace().collect();
                    if parts.len() == 2 {
                        vocab.bpe_ranks.insert(
                            (parts[0].to_string(), parts[1].to_string()),
                            rank as i32,
                        );
                    }
                }
            }
        }

        // Try to detect special tokens from added_tokens or post_processor
        if let Some(added) = json.get("added_tokens").and_then(|a| a.as_array()) {
            for tok in added {
                if let (Some(id), Some(content)) = (
                    tok.get("id").and_then(|i| i.as_i64()).map(|i| i as TokenId),
                    tok.get("content").and_then(|c| c.as_str()),
                ) {
                    match content {
                        "<|endoftext|>" | "</s>" | "<|eot_id|>" => vocab.special_eos_id = id,
                        "<|startoftext|>" | "<s>" | "<|begin_of_text|>" => {
                            vocab.special_bos_id = id
                        }
                        "<pad>" | "<|pad|>" => vocab.special_pad_id = id,
                        "<unk>" | "<|unk|>" => vocab.special_unk_id = id,
                        _ => {}
                    }
                }
            }
        }

        Ok(vocab)
    }
}
