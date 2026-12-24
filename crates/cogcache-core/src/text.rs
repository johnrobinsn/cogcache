use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{HashMap, HashSet};

static STOPWORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "what", "which", "who", "whom", "where", "when", "why", "how", "all",
        "any", "both", "each", "few", "more", "most", "other", "some", "such", "only", "own",
        "same", "than", "too", "very", "can", "will", "just", "should", "now", "into", "over",
        "after", "before", "between", "about", "above", "below", "under", "again", "further",
        "then", "once", "here", "there", "your", "their", "our", "his", "her", "its", "they",
        "them", "you", "she", "him", "been", "being", "does", "did", "doing", "would", "could",
        "might", "must", "shall", "also", "still", "even", "back", "well", "way", "because",
        "through", "during", "while", "since", "until", "without", "within", "along", "across",
        "please", "tell", "give", "find", "list", "show", "reply", "answer", "question", "based",
        "provided", "context", "excerpts", "text", "document", "using", "only", "exact", "single",
    ]
    .into_iter()
    .collect()
});

static WORD_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{1,}").unwrap());
static FTS_SPLIT_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^A-Za-z0-9_-]+").unwrap());
static SENTENCE_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^.!?]+[.!?]?\s*").unwrap());
static CODE_ID_QUERY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?:\b[A-Z]{2,}[_-][A-Z0-9_]+\b|\b[A-Z]{4,}\b|\b\d{4,}\b|[a-z0-9_-]+/[a-z0-9_.-]+|\b[a-z]+_[a-z0-9_]+\b|[0-9a-f]{8}-[0-9a-f]{4})",
    )
    .unwrap()
});
static LOG_BOILERPLATE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\bINFO\b.*\bstatus=ok\b").unwrap());
static VAR_ASSIGN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:VAR\s+)?([A-Za-z][A-Za-z0-9_]{1,32})\s*(?:=|:=|->|is)\s*(?:VAR\s+)?([A-Za-z0-9_.-]{2,40})\b").unwrap()
});

pub fn is_stopword(w: &str) -> bool {
    STOPWORDS.contains(w)
}

pub fn is_log_boilerplate(text: &str) -> bool {
    LOG_BOILERPLATE_RE.is_match(text) && !text.contains("FATAL") && !text.contains("ERROR")
}

/// Deterministic 128-bit normalized content hash (double FNV-1a over trimmed, whitespace-collapsed text).
/// Used for zero-dependency L3 chunk deduplication.
pub fn normalize_content_hash(text: &str) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let mut prev_ws = true;
    for b in text.trim().bytes() {
        let is_ws = b.is_ascii_whitespace();
        let nb = if is_ws {
            if prev_ws {
                continue;
            }
            prev_ws = true;
            b' '
        } else {
            prev_ws = false;
            b.to_ascii_lowercase()
        };
        h1 ^= nb as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x100000001b3);
        h2 ^= (nb as u64).wrapping_add(0x9e3779b97f4a7c15);
    }
    format!("{:016x}{:016x}", h1, h2)
}

pub fn extract_content_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for m in WORD_RE.find_iter(text) {
        let lw = m.as_str().to_lowercase();
        if lw.len() >= 2 && !STOPWORDS.contains(lw.as_str()) && seen.insert(lw.clone()) {
            out.push(lw);
        }
    }
    out
}

pub fn extract_var_links(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for cap in VAR_ASSIGN_RE.captures_iter(text) {
        for idx in [1usize, 2usize] {
            if let Some(m) = cap.get(idx) {
                let lw = m.as_str().to_lowercase();
                if lw.len() >= 2 && !STOPWORDS.contains(lw.as_str()) {
                    out.push(lw);
                }
            }
        }
    }
    out
}

/// Split terms on non-FTS5 characters (like ':') so FTS5 queries never fail on punctuation.
pub fn safe_fts_or_query(
    terms: &[String],
    df: Option<&HashMap<String, usize>>,
    max_terms: usize,
) -> String {
    let mut clean: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for t in terms {
        for sub in FTS_SPLIT_RE.split(t) {
            let s = sub.trim_matches(|c| c == '_' || c == '-');
            if s.len() >= 2 && !STOPWORDS.contains(s) && seen.insert(s.to_string()) {
                clean.push(s.to_string());
            }
        }
    }
    if clean.is_empty() {
        return String::new();
    }
    if let Some(df_map) = df {
        clean.sort_by_key(|w| df_map.get(w).copied().unwrap_or(0));
    }
    clean
        .into_iter()
        .take(max_terms)
        .map(|w| format!("\"{}\"", w))
        .collect::<Vec<_>>()
        .join(" OR ")
}

/// Query-adaptive RRF weighting: tilt to FTS5 on codes/IDs/numbers, dense on prose.
pub fn query_fusion_weights(query: &str) -> (f64, f64) {
    let id_hits = CODE_ID_QUERY_RE.find_iter(query).count();
    if id_hits >= 2 {
        (1.8, 0.9)
    } else if id_hits == 1 {
        (1.3, 1.3)
    } else {
        (0.85, 1.85)
    }
}

/// Matryoshka truncate -> L2 renorm -> symmetric int8 quantization ([-127, 127]) for sqlite-vec.
pub fn quantize_int8(vec: &[f32], dim: usize) -> Vec<i8> {
    let n = vec.len().min(dim);
    let mut slice = vec[..n].to_vec();
    if slice.len() < dim {
        slice.resize(dim, 0.0);
    }
    let norm = slice.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt().max(1e-6) as f32;
    let mut max_abs: f32 = 1e-6;
    for v in &mut slice {
        *v /= norm;
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    slice
        .into_iter()
        .map(|v| (v / max_abs * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

pub fn i8_slice_as_u8(v: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 have identical size and alignment (1).
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

/// Fine sentence/line-aware chunker with optional contextual header prefixing.
pub fn fine_chunk_text(
    text: &str,
    chunk_chars: usize,
    overlap_chars: usize,
    header: &str,
) -> Vec<(String, i64)> {
    let prefix = if header.is_empty() {
        String::new()
    } else {
        format!("{} ", header)
    };
    let eff_max = chunk_chars.saturating_sub(prefix.len()).max(120);
    let mut chunks: Vec<(String, i64)> = Vec::new();
    let mut buf: Vec<String> = Vec::new();
    let mut buf_len: usize = 0;
    let mut cur_pos: usize = 0;
    let mut start_pos: usize = 0;

    let flush = |buf: &mut Vec<String>,
                 buf_len: &mut usize,
                 chunks: &mut Vec<(String, i64)>,
                 start_pos: usize| {
        if !buf.is_empty() {
            chunks.push((format!("{}{}", prefix, buf.join("\n")), start_pos as i64));
            buf.clear();
            *buf_len = 0;
        }
    };

    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() {
            cur_pos += line.len() + 1;
            continue;
        }
        if s.len() > eff_max {
            flush(&mut buf, &mut buf_len, &mut chunks, start_pos);
            let mut sub_buf: Vec<String> = Vec::new();
            let mut sub_len: usize = 0;
            let mut sub_off = cur_pos;
            for m in SENTENCE_RE.find_iter(s) {
                let p = m.as_str().trim();
                if p.is_empty() {
                    continue;
                }
                if p.len() > eff_max {
                    if !sub_buf.is_empty() {
                        chunks.push((format!("{}{}", prefix, sub_buf.join(" ")), sub_off as i64));
                        sub_buf.clear();
                        sub_len = 0;
                    }
                    let chars: Vec<char> = p.chars().collect();
                    let step = eff_max.saturating_sub(overlap_chars).max(80);
                    let mut i = 0;
                    while i < chars.len() {
                        let end = (i + eff_max).min(chars.len());
                        let seg: String = chars[i..end].iter().collect();
                        let seg = seg.trim();
                        if !seg.is_empty() {
                            chunks.push((format!("{}{}", prefix, seg), (sub_off + i) as i64));
                        }
                        if end == chars.len() {
                            break;
                        }
                        i += step;
                    }
                } else if sub_len + p.len() + 1 > eff_max && !sub_buf.is_empty() {
                    chunks.push((format!("{}{}", prefix, sub_buf.join(" ")), sub_off as i64));
                    sub_buf.clear();
                    sub_buf.push(p.to_string());
                    sub_len = p.len();
                    sub_off = cur_pos;
                } else {
                    sub_buf.push(p.to_string());
                    sub_len += p.len() + 1;
                }
            }
            if !sub_buf.is_empty() {
                chunks.push((format!("{}{}", prefix, sub_buf.join(" ")), sub_off as i64));
            }
            cur_pos += line.len() + 1;
            start_pos = cur_pos;
            continue;
        }

        if buf_len + s.len() + 1 > eff_max && !buf.is_empty() {
            chunks.push((format!("{}{}", prefix, buf.join("\n")), start_pos as i64));
            if overlap_chars > 0 && buf.last().map(|l| l.len()).unwrap_or(usize::MAX) <= overlap_chars * 2 {
                let prev = buf.pop().unwrap();
                buf.clear();
                buf_len = prev.len() + s.len() + 1;
                buf.push(prev);
                buf.push(s.to_string());
            } else {
                buf.clear();
                buf.push(s.to_string());
                buf_len = s.len();
            }
            start_pos = cur_pos;
        } else {
            if buf.is_empty() {
                start_pos = cur_pos;
            }
            buf.push(s.to_string());
            buf_len += s.len() + 1;
        }
        cur_pos += line.len() + 1;
    }

    flush(&mut buf, &mut buf_len, &mut chunks, start_pos);
    chunks
}
