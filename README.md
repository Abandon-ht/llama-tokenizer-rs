# llama-tokenizer-rs

A Rust port of the [llama.cpp](https://github.com/ggml-org/llama.cpp) tokenizer, supporting both **BPE** (GPT-2 / Llama-3 style) and **SentencePiece (SPM)** (original LLaMA style) tokenization.

## Features

- **BPE Tokenizer** — GPT-2 and Llama-3 pre-tokenization with greedy merge by rank
- **SPM Tokenizer** — SentencePiece-style byte-level BPE with score-based merging and byte fallback
- **GPT-2 Byte Encoder** — Full byte-to-Unicode mapping compatible with OpenAI's GPT-2 tokenizer
- **Vocabulary Loaders** — Load from HuggingFace `tokenizer.json` or GPT-2 `vocab.json` + `merges.txt`
- **No unsafe code** — Pure Rust implementation with standard library collections

## Quick Start

### Add to your project

```toml
[dependencies]
llama-tokenizer-rs = { path = "path/to/llama-tokenizer-rs" }
```

### Tokenize from code

```rust
use llama_rust::Tokenizer;

// Load from HuggingFace tokenizer.json
let tokenizer = Tokenizer::from_tokenizer_json("tokenizer.json")?;

// Tokenize text
let tokens = tokenizer.tokenize("Hello world!", true);
println!("Tokens: {:?}", tokens);

// Detokenize back to text
let text = tokenizer.detokenize(&tokens);
println!("Text: {}", text);
```

### Load GPT-2 format

```rust
use llama_rust::Tokenizer;

let tokenizer = Tokenizer::from_gpt2_files("vocab.json", "merges.txt")?;
let tokens = tokenizer.tokenize("Hello world!", false);
```

### Build BPE or SPM manually

```rust
use llama_rust::{Tokenizer, bpe::BpePreType};
use llama_rust::vocab::Vocabulary;

// BPE with GPT-2 pre-tokenizer
let vocab = Vocabulary::from_tokenizer_json("tokenizer.json")?;
let tokenizer = Tokenizer::new_bpe(vocab, BpePreType::Gpt2)?;

// SPM
let vocab = Vocabulary::from_tokenizer_json("tokenizer.json")?;
let tokenizer = Tokenizer::new_spm(vocab);
```

## CLI Usage

The project includes a small command-line tool for quick testing:

```bash
# Show vocabulary info
cargo run -- info tokenizer.json

# Tokenize text
cargo run -- tokenize tokenizer.json "Hello world!"

# Detokenize IDs
cargo run -- detokenize tokenizer.json 15496 995 0
```

## Running Tests

```bash
cargo test
```

## Project Structure

| File | Description |
|------|-------------|
| `src/bpe.rs` | BPE tokenizer with priority-queue merging |
| `src/spm.rs` | SPM tokenizer with score-based merging and resegmentation |
| `src/pretokenize.rs` | GPT-2 / Llama-3 pre-tokenization (hand-written, no regex look-around) |
| `src/unicode.rs` | UTF-8 utilities and GPT-2 byte encoder/decoder |
| `src/vocab.rs` | Vocabulary data structures and loaders |
| `src/lib.rs` | Unified `Tokenizer` API |

## License

Licensed under the [MIT](LICENSE-MIT) license.
