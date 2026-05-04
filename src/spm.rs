use crate::unicode;
use crate::vocab::{TokenId, Vocabulary, TOKEN_NULL};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, BTreeMap};

/// A symbol in the doubly-linked list used during SPM merge.
#[derive(Debug, Clone)]
struct Symbol {
    prev: i32,
    next: i32,
    text: String,
}

#[derive(Debug, Clone)]
struct Bigram {
    left: i32,
    right: i32,
    score: f32,
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher score = higher priority
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// SPM (SentencePiece-style) tokenizer.
pub struct SpmTokenizer;

impl SpmTokenizer {
    pub fn new() -> Self {
        Self
    }

    fn push_bigram(
        work_queue: &mut BinaryHeap<Bigram>,
        rev_merge: &mut BTreeMap<String, (i32, i32)>,
        vocab: &Vocabulary,
        symbols: &[Symbol],
        left: i32,
        right: i32,
    ) {
        if left == -1 || right == -1 {
            return;
        }
        let combined = symbols[left as usize].text.clone() + &symbols[right as usize].text;
        let token = vocab.text_to_token(&combined);
        if token == TOKEN_NULL {
            return;
        }
        if token >= vocab.n_tokens() as i32 {
            return;
        }
        if let Some(data) = vocab.id_to_token.get(token as usize) {
            work_queue.push(Bigram {
                left,
                right,
                score: data.score,
                size: combined.len(),
            });
            rev_merge.insert(combined, (left, right));
        }
    }

    pub fn tokenize(&self, text: &str, vocab: &Vocabulary) -> Vec<TokenId> {
        let mut symbols: Vec<Symbol> = Vec::new();
        let mut offset = 0;
        let mut index = 0;

        while offset < text.len() {
            let char_len = unicode::unicode_len_utf8(text.as_bytes()[offset]);
            let char_len = char_len.min(text.len() - offset);
            symbols.push(Symbol {
                prev: index as i32 - 1,
                next: if offset + char_len == text.len() {
                    -1
                } else {
                    index as i32 + 1
                },
                text: text[offset..offset + char_len].to_string(),
            });
            offset += char_len;
            index += 1;
        }

        let mut work_queue: BinaryHeap<Bigram> = BinaryHeap::new();
        let mut rev_merge: BTreeMap<String, (i32, i32)> = BTreeMap::new();

        for i in 1..symbols.len() {
            Self::push_bigram(
                &mut work_queue,
                &mut rev_merge,
                vocab,
                &symbols,
                i as i32 - 1,
                i as i32,
            );
        }

        while let Some(bigram) = work_queue.pop() {
            let left_idx = bigram.left as usize;
            let right_idx = bigram.right as usize;
            if symbols[left_idx].text.is_empty()
                || symbols[right_idx].text.is_empty()
                || symbols[left_idx].text.len() + symbols[right_idx].text.len() != bigram.size
            {
                continue;
            }

            let right_text = symbols[right_idx].text.clone();
            symbols[left_idx].text += &right_text;
            let next = symbols[right_idx].next;
            symbols[left_idx].next = next;
            if next >= 0 {
                symbols[next as usize].prev = bigram.left;
            }
            symbols[right_idx].text.clear();

            Self::push_bigram(
                &mut work_queue,
                &mut rev_merge,
                vocab,
                &symbols,
                symbols[left_idx].prev,
                bigram.left,
            );
            Self::push_bigram(
                &mut work_queue,
                &mut rev_merge,
                vocab,
                &symbols,
                bigram.left,
                symbols[left_idx].next,
            );
        }

        let mut output = Vec::new();
        let mut i = 0i32;
        while i != -1 {
            Self::resegment(&symbols[i as usize], &symbols, &rev_merge, vocab, &mut output);
            i = symbols[i as usize].next;
        }
        output
    }

    fn resegment(
        symbol: &Symbol,
        symbols: &[Symbol],
        rev_merge: &BTreeMap<String, (i32, i32)>,
        vocab: &Vocabulary,
        output: &mut Vec<TokenId>,
    ) {
        let token = vocab.text_to_token(&symbol.text);
        if token != TOKEN_NULL {
            output.push(token);
            return;
        }

        if let Some(&(left, right)) = rev_merge.get(&symbol.text) {
            Self::resegment(&symbols[left as usize], symbols, rev_merge, vocab, output);
            Self::resegment(&symbols[right as usize], symbols, rev_merge, vocab, output);
            return;
        }

        for b in symbol.text.bytes() {
            let byte_token = vocab.byte_to_token(b, false);
            if byte_token != TOKEN_NULL {
                output.push(byte_token);
            }
        }
    }

    pub fn detokenize(&self, tokens: &[TokenId], vocab: &Vocabulary) -> String {
        let mut result = String::new();
        for &token in tokens {
            if let Some(data) = vocab.id_to_token.get(token as usize) {
                if data.text.starts_with('\u{2581}') {
                    result.push(' ');
                    result.push_str(&data.text['\u{2581}'.len_utf8()..]);
                } else {
                    result.push_str(&data.text);
                }
            }
        }
        result
    }
}
