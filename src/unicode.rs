use std::sync::LazyLock;

/// Return the UTF-8 byte length given the first byte.
pub fn unicode_len_utf8(src: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[(src >> 4) as usize]
}

/// Convert a single Unicode codepoint to a UTF-8 string.
pub fn unicode_cpt_to_utf8(cpt: u32) -> String {
    char::from_u32(cpt).map(|c| c.to_string()).unwrap_or_default()
}

/// Decode UTF-8 bytes into Unicode codepoints.
pub fn unicode_cpts_from_utf8(text: &str) -> Vec<u32> {
    text.chars().map(|c| c as u32).collect()
}

static BYTE_MAP: LazyLock<Vec<String>> = LazyLock::new(|| {
    let mut map = vec![String::new(); 256];
    for ch in 0x21..=0x7E {
        map[ch as usize] = unicode_cpt_to_utf8(ch as u32);
    }
    for ch in 0xA1..=0xAC {
        map[ch as usize] = unicode_cpt_to_utf8(ch as u32);
    }
    for ch in 0xAE..=0xFF {
        map[ch as usize] = unicode_cpt_to_utf8(ch as u32);
    }
    let mut n = 0;
    for ch in 0..256u16 {
        if map[ch as usize].is_empty() {
            map[ch as usize] = unicode_cpt_to_utf8(256 + n);
            n += 1;
        }
    }
    map
});

/// GPT-2 byte encoder: map each byte (0-255) to a specific Unicode codepoint.
pub fn unicode_byte_to_utf8(byte: u8) -> String {
    BYTE_MAP[byte as usize].clone()
}

/// Reverse of unicode_byte_to_utf8: map a UTF-8 string back to its byte value.
pub fn unicode_utf8_to_byte(s: &str) -> Option<u8> {
    if s.len() == 1 {
        let b = s.as_bytes()[0];
        if (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b) {
            return Some(b);
        }
    }
    for i in 0..=255u8 {
        if BYTE_MAP[i as usize] == s {
            return Some(i);
        }
    }
    None
}

/// Encode a string using the GPT-2 byte encoder (for BPE tokenizers).
pub fn gpt2_byte_encode(text: &str) -> String {
    text.bytes().map(unicode_byte_to_utf8).collect::<String>()
}

/// Decode a string using the GPT-2 byte encoder (for BPE tokenizers).
pub fn gpt2_byte_decode(text: &str) -> String {
    let mut result = String::new();
    for c in text.chars() {
        let s = c.to_string();
        if let Some(b) = unicode_utf8_to_byte(&s) {
            result.push(b as char);
        } else {
            result.push_str(&s);
        }
    }
    result
}
