use crate::pretokenize;
use crate::unicode;
use crate::vocab::{TokenId, Vocabulary, TOKEN_NULL};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A symbol in the doubly-linked list used during BPE merge.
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
    rank: i32,
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.left == other.left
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
        // Min-heap: lower rank = higher priority
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpePreType {
    Gpt2,
    Llama3,
}

/// BPE tokenizer supporting GPT-2 and Llama-3 style pre-tokenization.
pub struct BpeTokenizer {
    pre_type: BpePreType,
    byte_encode: bool,
    ignore_merges: bool,
}

impl BpeTokenizer {
    pub fn new_gpt2() -> Self {
        Self {
            pre_type: BpePreType::Gpt2,
            byte_encode: true,
            ignore_merges: false,
        }
    }

    pub fn new_llama3() -> Self {
        Self {
            pre_type: BpePreType::Llama3,
            byte_encode: true,
            ignore_merges: false,
        }
    }

    pub fn set_ignore_merges(&mut self, v: bool) {
        self.ignore_merges = v;
    }

    fn split_words(&self, text: &str) -> Vec<String> {
        match self.pre_type {
            BpePreType::Gpt2 => pretokenize::split_gpt2(text),
            BpePreType::Llama3 => pretokenize::split_llama3(text),
        }
    }

    fn push_bigram(work_queue: &mut BinaryHeap<Bigram>, vocab: &Vocabulary, symbols: &[Symbol], left: i32, right: i32) {
        if left == -1 || right == -1 {
            return;
        }
        let left_token = &symbols[left as usize].text;
        let right_token = &symbols[right as usize].text;
        let rank = vocab.find_bpe_rank(left_token, right_token);
        if rank >= 0 {
            work_queue.push(Bigram {
                left,
                right,
                rank,
                size: left_token.len() + right_token.len(),
            });
        }
    }

    pub fn tokenize(&self, text: &str, vocab: &Vocabulary) -> Vec<TokenId> {
        let words = self.split_words(text);
        let mut output = Vec::new();
        let mut symbols_final: Vec<Symbol> = Vec::new();
        let mut final_prev_index: i32 = -1;

        for word in &words {
            let word_to_process = if self.byte_encode {
                unicode::gpt2_byte_encode(word)
            } else {
                word.clone()
            };

            let mut symbols: Vec<Symbol> = Vec::new();
            let mut offset = 0;
            let mut index = 0;

            if self.ignore_merges && vocab.text_to_token(&word_to_process) != TOKEN_NULL {
                symbols.push(Symbol {
                    prev: -1,
                    next: -1,
                    text: word_to_process.clone(),
                });
                offset = word_to_process.len();
            }

            while offset < word_to_process.len() {
                let char_len = unicode::unicode_len_utf8(word_to_process.as_bytes()[offset]);
                let char_len = char_len.min(word_to_process.len() - offset);
                let ch = &word_to_process[offset..offset + char_len];
                symbols.push(Symbol {
                    prev: index as i32 - 1,
                    next: if offset + char_len == word_to_process.len() {
                        -1
                    } else {
                        index as i32 + 1
                    },
                    text: ch.to_string(),
                });
                offset += char_len;
                index += 1;
            }

            let mut work_queue: BinaryHeap<Bigram> = BinaryHeap::new();

            for i in 1..symbols.len() {
                Self::push_bigram(&mut work_queue, vocab, &symbols, i as i32 - 1, i as i32);
            }

            while let Some(bigram) = work_queue.pop() {
                let left_idx = bigram.left as usize;
                let right_idx = bigram.right as usize;
                if symbols[left_idx].text.is_empty() || symbols[right_idx].text.is_empty() {
                    continue;
                }
                let combined = symbols[left_idx].text.clone() + &symbols[right_idx].text;
                if combined.len() != bigram.size {
                    continue;
                }

                symbols[left_idx].text = combined;
                let next = symbols[right_idx].next;
                symbols[left_idx].next = next;
                if next >= 0 {
                    symbols[next as usize].prev = bigram.left;
                }
                symbols[right_idx].text.clear();

                Self::push_bigram(&mut work_queue, vocab, &symbols, symbols[left_idx].prev, bigram.left);
                Self::push_bigram(&mut work_queue, vocab, &symbols, bigram.left, symbols[left_idx].next);
            }

            for sym in &symbols {
                if !sym.text.is_empty() {
                    let mut s = sym.clone();
                    s.prev = final_prev_index;
                    s.next = -1;
                    if final_prev_index != -1 {
                        symbols_final[final_prev_index as usize].next = symbols_final.len() as i32;
                    }
                    final_prev_index = symbols_final.len() as i32;
                    symbols_final.push(s);
                }
            }
        }

        if !symbols_final.is_empty() {
            let mut i = 0i32;
            while i != -1 {
                let sym = &symbols_final[i as usize];
                let token = vocab.text_to_token(&sym.text);
                if token == TOKEN_NULL {
                    for b in sym.text.bytes() {
                        let byte_token = if self.byte_encode {
                            vocab.text_to_token(&unicode::unicode_byte_to_utf8(b))
                        } else {
                            let hex = format!("<0x{:02X}>", b);
                            vocab.text_to_token(&hex)
                        };
                        if byte_token != TOKEN_NULL {
                            output.push(byte_token);
                        }
                    }
                } else {
                    output.push(token);
                }
                i = sym.next;
            }
        }

        output
    }

    pub fn detokenize(&self, tokens: &[TokenId], vocab: &Vocabulary) -> String {
        let mut result = String::new();
        for &token in tokens {
            if let Some(data) = vocab.id_to_token.get(token as usize) {
                if self.byte_encode {
                    result.push_str(&unicode::gpt2_byte_decode(&data.text));
                } else {
                    result.push_str(&data.text);
                }
            }
        }
        result
    }
}
