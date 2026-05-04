pub mod bpe;
pub mod error;
pub mod pretokenize;
pub mod spm;
pub mod unicode;
pub mod vocab;

use crate::bpe::{BpePreType, BpeTokenizer};
use crate::error::TokenizerError;
use crate::spm::SpmTokenizer;
use crate::vocab::{TokenId, Vocabulary, TOKEN_NULL};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerType {
    Bpe,
    Spm,
}

pub struct Tokenizer {
    vocab: Vocabulary,
    tokenizer_type: TokenizerType,
    bpe: Option<BpeTokenizer>,
    spm: Option<SpmTokenizer>,
}

impl Tokenizer {
    pub fn new_bpe(vocab: Vocabulary, pre_type: BpePreType) -> Result<Self, TokenizerError> {
        let bpe = match pre_type {
            BpePreType::Gpt2 => BpeTokenizer::new_gpt2(),
            BpePreType::Llama3 => BpeTokenizer::new_llama3(),
        };
        Ok(Self {
            vocab,
            tokenizer_type: TokenizerType::Bpe,
            bpe: Some(bpe),
            spm: None,
        })
    }

    pub fn new_spm(vocab: Vocabulary) -> Self {
        Self {
            vocab,
            tokenizer_type: TokenizerType::Spm,
            bpe: None,
            spm: Some(SpmTokenizer::new()),
        }
    }

    /// Load from HuggingFace tokenizer.json
    pub fn from_tokenizer_json(path: &str) -> Result<Self, TokenizerError> {
        let vocab = Vocabulary::from_tokenizer_json(path)?;
        let tokenizer_type = if vocab.bpe_ranks.is_empty() {
            TokenizerType::Spm
        } else {
            TokenizerType::Bpe
        };

        match tokenizer_type {
            TokenizerType::Bpe => Self::new_bpe(vocab, BpePreType::Gpt2),
            TokenizerType::Spm => Ok(Self::new_spm(vocab)),
        }
    }

    /// Load from GPT-2 style vocab.json + merges.txt
    pub fn from_gpt2_files(vocab_path: &str, merges_path: &str) -> Result<Self, TokenizerError> {
        let vocab = Vocabulary::from_gpt2_files(vocab_path, merges_path)?;
        Self::new_bpe(vocab, BpePreType::Gpt2)
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Vec<TokenId> {
        let mut tokens = match self.tokenizer_type {
            TokenizerType::Bpe => {
                if let Some(ref bpe) = self.bpe {
                    bpe.tokenize(text, &self.vocab)
                } else {
                    Vec::new()
                }
            }
            TokenizerType::Spm => {
                if let Some(ref spm) = self.spm {
                    spm.tokenize(text, &self.vocab)
                } else {
                    Vec::new()
                }
            }
        };

        if add_special {
            if self.vocab.add_bos && self.vocab.special_bos_id != TOKEN_NULL {
                tokens.insert(0, self.vocab.special_bos_id);
            }
            if self.vocab.add_eos && self.vocab.special_eos_id != TOKEN_NULL {
                tokens.push(self.vocab.special_eos_id);
            }
        }

        tokens
    }

    pub fn detokenize(&self, tokens: &[TokenId]) -> String {
        match self.tokenizer_type {
            TokenizerType::Bpe => {
                if let Some(ref bpe) = self.bpe {
                    bpe.detokenize(tokens, &self.vocab)
                } else {
                    String::new()
                }
            }
            TokenizerType::Spm => {
                if let Some(ref spm) = self.spm {
                    spm.detokenize(tokens, &self.vocab)
                } else {
                    String::new()
                }
            }
        }
    }

    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    pub fn vocab_mut(&mut self) -> &mut Vocabulary {
        &mut self.vocab
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_bpe_vocab() -> Vocabulary {
        let mut vocab = Vocabulary::new();
        // GPT-2 byte encoder chars for common bytes
        for b in 0..=255u8 {
            let s = unicode::unicode_byte_to_utf8(b);
            vocab.add_token(s, 0.0, vocab::TokenAttr::Normal);
        }
        // Add some merged tokens (using byte-encoded strings)
        let he = unicode::unicode_byte_to_utf8(b'h') + &unicode::unicode_byte_to_utf8(b'e');
        let hel = he.clone() + &unicode::unicode_byte_to_utf8(b'l');
        let hell = hel.clone() + &unicode::unicode_byte_to_utf8(b'l');
        let hello = hell.clone() + &unicode::unicode_byte_to_utf8(b'o');
        let sp_w = unicode::unicode_byte_to_utf8(b' ') + &unicode::unicode_byte_to_utf8(b'w');
        let sp_wo = sp_w.clone() + &unicode::unicode_byte_to_utf8(b'o');
        let sp_wor = sp_wo.clone() + &unicode::unicode_byte_to_utf8(b'r');
        let sp_worl = sp_wor.clone() + &unicode::unicode_byte_to_utf8(b'l');
        let sp_world = sp_worl.clone() + &unicode::unicode_byte_to_utf8(b'd');

        vocab.add_token(he.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(hel.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(hell.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(hello.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(sp_w.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(sp_wo.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(sp_wor.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(sp_worl.clone(), 0.0, vocab::TokenAttr::Normal);
        vocab.add_token(sp_world.clone(), 0.0, vocab::TokenAttr::Normal);

        let pairs = [
            (unicode::unicode_byte_to_utf8(b'h'), unicode::unicode_byte_to_utf8(b'e')),
            (he, unicode::unicode_byte_to_utf8(b'l')),
            (hel, unicode::unicode_byte_to_utf8(b'l')),
            (hell, unicode::unicode_byte_to_utf8(b'o')),
            (unicode::unicode_byte_to_utf8(b' '), unicode::unicode_byte_to_utf8(b'w')),
            (sp_w, unicode::unicode_byte_to_utf8(b'o')),
            (sp_wo, unicode::unicode_byte_to_utf8(b'r')),
            (sp_wor, unicode::unicode_byte_to_utf8(b'l')),
            (sp_worl, unicode::unicode_byte_to_utf8(b'd')),
        ];
        for (rank, (a, b)) in pairs.iter().enumerate() {
            vocab.bpe_ranks.insert((a.clone(), b.clone()), rank as i32);
        }
        vocab
    }

    #[test]
    fn test_gpt2_byte_encode_decode() {
        let text = "hello world";
        let encoded = unicode::gpt2_byte_encode(text);
        let decoded = unicode::gpt2_byte_decode(&encoded);
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_bpe_tokenize_basic() {
        let vocab = build_test_bpe_vocab();
        let bpe = BpeTokenizer::new_gpt2();
        let tokens = bpe.tokenize("hello world", &vocab);
        assert!(!tokens.is_empty());
        let detok = bpe.detokenize(&tokens, &vocab);
        assert_eq!(detok, "hello world");
    }

    #[test]
    fn test_spm_tokenize_basic() {
        let mut vocab = Vocabulary::new();
        vocab.add_token("h".to_string(), -1.0, vocab::TokenAttr::Normal);
        vocab.add_token("e".to_string(), -1.0, vocab::TokenAttr::Normal);
        vocab.add_token("l".to_string(), -1.0, vocab::TokenAttr::Normal);
        vocab.add_token("o".to_string(), -1.0, vocab::TokenAttr::Normal);
        vocab.add_token("he".to_string(), 2.0, vocab::TokenAttr::Normal);
        vocab.add_token("hel".to_string(), 3.0, vocab::TokenAttr::Normal);
        vocab.add_token("hell".to_string(), 4.0, vocab::TokenAttr::Normal);
        vocab.add_token("hello".to_string(), 5.0, vocab::TokenAttr::Normal);

        let spm = SpmTokenizer::new();
        let tokens = spm.tokenize("hello", &vocab);
        assert!(!tokens.is_empty());
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0], vocab.text_to_token("hello"));
    }

    #[test]
    fn test_unicode_len_utf8() {
        assert_eq!(unicode::unicode_len_utf8(b'a'), 1);
        assert_eq!(unicode::unicode_len_utf8(0xC0), 2);
        assert_eq!(unicode::unicode_len_utf8(0xE0), 3);
        assert_eq!(unicode::unicode_len_utf8(0xF0), 4);
    }

    #[test]
    fn test_pretokenize_gpt2() {
        let words = pretokenize::split_gpt2("Hello world!  This is a test.");
        assert!(!words.is_empty());
        let joined: String = words.concat();
        assert_eq!(joined, "Hello world!  This is a test.");
    }

    #[test]
    fn test_pretokenize_llama3() {
        let words = pretokenize::split_llama3("Hello world! 1234567\n\nTest's");
        assert!(!words.is_empty());
        let joined: String = words.concat();
        assert_eq!(joined, "Hello world! 1234567\n\nTest's");
    }
}
