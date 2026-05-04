use llama_rust::{Tokenizer, vocab::Vocabulary};
use std::env;

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  llama-rust tokenize  <tokenizer.json> <text>");
    eprintln!("  llama-rust detokenize <tokenizer.json> <token_ids...>");
    eprintln!("  llama-rust info <tokenizer.json>");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        print_usage();
        return;
    }

    let cmd = &args[1];
    let path = &args[2];

    match cmd.as_str() {
        "tokenize" => {
            if args.len() < 4 {
                print_usage();
                return;
            }
            let text = &args[3];
            let tokenizer = match Tokenizer::from_tokenizer_json(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("Error loading tokenizer: {}", e);
                    return;
                }
            };
            let tokens = tokenizer.tokenize(text, false);
            println!("Tokens: {:?}", tokens);
            println!("Token count: {}", tokens.len());

            // Show token texts
            for (i, &tok) in tokens.iter().enumerate() {
                if let Some(data) = tokenizer.vocab().id_to_token.get(tok as usize) {
                    println!("  [{}] {} -> '{}'", i, tok, data.text.replace('\n', "\\n"));
                }
            }
        }
        "detokenize" => {
            if args.len() < 4 {
                print_usage();
                return;
            }
            let tokenizer = match Tokenizer::from_tokenizer_json(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("Error loading tokenizer: {}", e);
                    return;
                }
            };
            let tokens: Vec<i32> = args[3..]
                .iter()
                .filter_map(|s| s.parse().ok())
                .collect();
            let text = tokenizer.detokenize(&tokens);
            println!("Text: '{}'", text);
        }
        "info" => {
            let vocab = match Vocabulary::from_tokenizer_json(path) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Error loading vocabulary: {}", e);
                    return;
                }
            };
            println!("Vocabulary size: {}", vocab.n_tokens());
            println!("BPE merges: {}", vocab.bpe_ranks.len());
            println!("BOS token: {:?}", vocab.special_bos_id);
            println!("EOS token: {:?}", vocab.special_eos_id);
            println!("UNK token: {:?}", vocab.special_unk_id);
            println!("PAD token: {:?}", vocab.special_pad_id);
        }
        _ => print_usage(),
    }
}
