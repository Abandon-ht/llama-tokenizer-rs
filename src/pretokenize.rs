/// Custom pre-tokenization implementations matching llama.cpp behavior.
/// Rust's `regex` crate does not support look-around, so we implement
/// GPT-2 and Llama-3 split logic manually over Unicode codepoints.

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_whitespace(c: char) -> bool {
    c.is_whitespace()
}

/// GPT-2 style pre-tokenization:
/// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
pub fn split_gpt2(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut pos = 0;
    let n = chars.len();

    while pos < n {
        let start = pos;
        let c = chars[pos];

        // 's|'t|'re|'ve|'m|'ll|'d
        if c == '\'' && pos + 1 < n {
            let next = chars[pos + 1];
            if next == 's' || next == 't' || next == 'm' || next == 'd' {
                words.push(chars[start..pos + 2].iter().collect());
                pos += 2;
                continue;
            }
            if pos + 2 < n {
                let next2 = chars[pos + 2];
                if (next == 'r' && next2 == 'e')
                    || (next == 'v' && next2 == 'e')
                    || (next == 'l' && next2 == 'l')
                {
                    words.push(chars[start..pos + 3].iter().collect());
                    pos += 3;
                    continue;
                }
            }
        }

        let flags2 = if c == ' ' && pos + 1 < n {
            chars[pos + 1]
        } else {
            c
        };

        // <space>?\p{L}+
        if is_letter(flags2) {
            if c == ' ' {
                pos += 1;
            }
            while pos < n && is_letter(chars[pos]) {
                pos += 1;
            }
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // <space>?\p{N}+
        if is_number(flags2) {
            if c == ' ' {
                pos += 1;
            }
            while pos < n && is_number(chars[pos]) {
                pos += 1;
            }
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // <space>?[^\s\p{L}\p{N}]+
        if !is_whitespace(flags2) && !is_letter(flags2) && !is_number(flags2) {
            if c == ' ' {
                pos += 1;
            }
            while pos < n {
                let ch = chars[pos];
                if is_whitespace(ch) || is_letter(ch) || is_number(ch) {
                    break;
                }
                pos += 1;
            }
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // count whitespaces
        let mut num_ws = 0;
        while pos + num_ws < n && is_whitespace(chars[pos + num_ws]) {
            num_ws += 1;
        }

        // \s+(?!\S)  -> more than one whitespace NOT followed by non-whitespace
        // Actually in llama.cpp: if num_whitespaces > 1 && next char exists (is not out of range)
        // This means "at least 2 whitespaces that are followed by something (not end of string)"
        // Wait, let me re-read: `(?!\S)` means "not followed by non-whitespace", i.e., followed by whitespace or end.
        // In llama.cpp code: `if (num_whitespaces > 1 && _get_cpt(pos+num_whitespaces) != OUT_OF_RANGE)`
        // This seems to mean: if there are 2+ whitespaces AND there is a next char (not end of string)
        // Actually no, the logic in llama.cpp is slightly different from pure regex.
        // The C++ code says: if >1 whitespace and the char after whitespace is NOT out of range,
        // then emit num_whitespaces - 1 as a token, leaving 1 whitespace for the next pattern.
        if num_ws > 1 && pos + num_ws < n {
            pos += num_ws - 1;
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // \s+
        if num_ws > 0 {
            pos += num_ws;
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // fallback: single char
        pos += 1;
        words.push(chars[start..pos].iter().collect());
    }

    words
}

/// Llama-3 style pre-tokenization:
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
pub fn split_llama3(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut pos = 0;
    let n = chars.len();

    while pos < n {
        let start = pos;
        let c = chars[pos];

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && pos + 1 < n {
            let next = chars[pos + 1].to_ascii_lowercase();
            if next == 's' || next == 't' || next == 'm' || next == 'd' {
                words.push(chars[start..pos + 2].iter().collect());
                pos += 2;
                continue;
            }
            if pos + 2 < n {
                let next2 = chars[pos + 2].to_ascii_lowercase();
                if (next == 'r' && next2 == 'e')
                    || (next == 'v' && next2 == 'e')
                    || (next == 'l' && next2 == 'l')
                {
                    words.push(chars[start..pos + 3].iter().collect());
                    pos += 3;
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if c != '\r' && c != '\n' && !is_number(c) {
            let check = if is_letter(c) || (pos + 1 < n && is_letter(chars[pos + 1])) {
                true
            } else {
                false
            };
            if check {
                if !is_letter(c) && pos + 1 < n {
                    pos += 1; // skip the optional non-letter prefix
                }
                while pos < n && is_letter(chars[pos]) {
                    pos += 1;
                }
                words.push(chars[start..pos].iter().collect());
                continue;
            }
        }

        // \p{N}{1,3}
        if is_number(c) {
            let mut ini = pos;
            while pos < n && is_number(chars[pos]) {
                if pos - ini >= 3 {
                    words.push(chars[ini..pos].iter().collect());
                    ini = pos;
                }
                pos += 1;
            }
            words.push(chars[ini..pos].iter().collect());
            continue;
        }

        // ?[^\s\p{L}\p{N}]+[\r\n]*
        let flags2 = if c == ' ' && pos + 1 < n {
            chars[pos + 1]
        } else {
            c
        };
        if !is_whitespace(flags2) && !is_letter(flags2) && !is_number(flags2) && flags2 != '\0' {
            if c == ' ' {
                pos += 1;
            }
            while pos < n {
                let ch = chars[pos];
                if is_whitespace(ch) || is_letter(ch) || is_number(ch) {
                    break;
                }
                pos += 1;
            }
            while pos < n && (chars[pos] == '\r' || chars[pos] == '\n') {
                pos += 1;
            }
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // \s*[\r\n]+
        let mut num_ws = 0;
        let mut last_rn_end = 0;
        while pos + num_ws < n && is_whitespace(chars[pos + num_ws]) {
            let ch = chars[pos + num_ws];
            if ch == '\r' || ch == '\n' {
                last_rn_end = pos + num_ws + 1;
            }
            num_ws += 1;
        }
        if last_rn_end > 0 {
            pos = last_rn_end;
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // \s+(?!\S)
        if num_ws > 1 && pos + num_ws < n {
            pos += num_ws - 1;
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        // \s+
        if num_ws > 0 {
            pos += num_ws;
            words.push(chars[start..pos].iter().collect());
            continue;
        }

        pos += 1;
        words.push(chars[start..pos].iter().collect());
    }

    words
}
