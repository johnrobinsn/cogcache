use crate::error::Result;
use crate::store::{CogCacheStore, NoteOptions, SearchOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

/// Configuration for [`CogCacheToolKit`], controlling exposed LLM tools and L1 safety guardrails.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolKitConfig {
    /// Expose working-note tools (`save_note`, `get_note`, `archive_note`) alongside `search` & `expand`.
    pub include_notes: bool,
    /// Automatically expand the top unseen search hit by ±N neighboring chunks (`0` disables auto-expand).
    pub auto_expand_top: usize,
    /// Hard character cap on each tool return string to protect the L1 KV budget.
    pub max_tool_chars: usize,
    /// Maximum `top_k` accepted by `search` (silently clamped).
    pub max_top_k: usize,
    /// Maximum `before`/`after` chunk radius accepted by `expand` (silently clamped).
    pub max_expand_radius: usize,
    /// Retrieval mode passed to [`CogCacheStore::search`] (`"hybrid"`, `"bm25"`, `"dense"`).
    pub search_mode: String,
    /// Maximum snippet characters per hit line in `search`.
    pub snippet_chars: usize,
    /// Optional harness-enforced `source_prefix` scope (prevents tool calls from reading outside this prefix).
    pub source_prefix: Option<String>,
    /// Optional per-toolkit `recency_weight` override (`None` uses the store's default).
    pub recency_weight: Option<f64>,
    /// Max active working notes rendered into [`CogCacheToolKit::system_prompt`].
    pub max_prompt_notes: usize,
}

impl Default for ToolKitConfig {
    fn default() -> Self {
        Self {
            include_notes: false,
            auto_expand_top: 1,
            max_tool_chars: 4_000,
            max_top_k: 8,
            max_expand_radius: 6,
            search_mode: "hybrid".to_string(),
            snippet_chars: 320,
            source_prefix: None,
            recency_weight: None,
            max_prompt_notes: 16,
        }
    }
}

/// Telemetry counters for a [`CogCacheToolKit`] instance.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolKitStats {
    pub turn_seq: i64,
    pub seen_cids: usize,
    pub total_calls: usize,
    pub search_calls: usize,
    pub expand_calls: usize,
    pub note_calls: usize,
}

struct ToolKitState {
    seen_cids: HashSet<i64>,
    turn_seq: i64,
    total_calls: usize,
    search_calls: usize,
    expand_calls: usize,
    note_calls: usize,
}

/// Framework-agnostic LLM tool-calling adapter over [`CogCacheStore`].
///
/// Packages battle-tested schemas (`openai`, `anthropic`, `mcp`), prompt instructions,
/// and guarded tool execution (`[cid=X/N | already shown]` dedup marking, auto-expand on top unseen hit,
/// `cid` bounds self-correction, L1 char clamping, and automatic turn numbering for working notes).
pub struct CogCacheToolKit {
    store: Arc<CogCacheStore>,
    cfg: ToolKitConfig,
    state: Mutex<ToolKitState>,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(16);
    let prefix: String = s.chars().take(keep).collect();
    format!("{}...\n[truncated]", prefix.trim_end())
}

fn clamp_snippet(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let prefix: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{}...", prefix.trim_end())
}

fn extract_int(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}

impl CogCacheToolKit {
    pub fn new(store: Arc<CogCacheStore>, cfg: ToolKitConfig) -> Self {
        Self {
            store,
            cfg,
            state: Mutex::new(ToolKitState {
                seen_cids: HashSet::new(),
                turn_seq: 1,
                total_calls: 0,
                search_calls: 0,
                expand_calls: 0,
                note_calls: 0,
            }),
        }
    }

    pub fn config(&self) -> &ToolKitConfig {
        &self.cfg
    }

    /// Clear per-turn `seen_cids` and advance `turn_seq` by 1. Call between user turns.
    pub fn next_turn(&self) -> i64 {
        let mut st = self.state.lock().unwrap();
        st.seen_cids.clear();
        st.turn_seq += 1;
        st.turn_seq
    }

    /// Clear `seen_cids` without changing `turn_seq`.
    pub fn reset_seen(&self) {
        self.state.lock().unwrap().seen_cids.clear();
    }

    /// Explicitly set the current `turn_seq` (used for `save_note` `updated_seq`).
    pub fn set_turn(&self, turn_seq: i64) {
        self.state.lock().unwrap().turn_seq = turn_seq;
    }

    pub fn stats(&self) -> ToolKitStats {
        let st = self.state.lock().unwrap();
        ToolKitStats {
            turn_seq: st.turn_seq,
            seen_cids: st.seen_cids.len(),
            total_calls: st.total_calls,
            search_calls: st.search_calls,
            expand_calls: st.expand_calls,
            note_calls: st.note_calls,
        }
    }

    /// Return the raw tool descriptors `(name, description, json_schema_parameters)`.
    fn tool_specs(&self) -> Vec<(&'static str, String, Value)> {
        let max_k = self.cfg.max_top_k.max(1);
        let max_r = self.cfg.max_expand_radius.max(1);
        let mut specs = vec![
            (
                "search",
                "Search paged virtual memory using hybrid keyword + semantic search. Returns matching chunk IDs ([cid=N/total]) and excerpts (plus surrounding context for the top new hit).".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Focused query with entities, symbols, dates, or concepts."
                        },
                        "top_k": {
                            "type": "integer",
                            "description": format!("Number of hits to return (1-{max_k}, default 5).")
                        },
                        "source_prefix": {
                            "type": "string",
                            "description": "Optional source prefix filter (e.g. a file path or turn prefix)."
                        }
                    },
                    "required": ["query"]
                }),
            ),
            (
                "expand",
                "Read contiguous chunks immediately before and after a specific chunk ID (cid) from paged memory to inspect surrounding turns, dates, or code lines.".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "cid": {
                            "type": "integer",
                            "description": "Integer chunk ID (cid) returned by search() or the outline."
                        },
                        "before": {
                            "type": "integer",
                            "description": format!("Preceding chunks to include (0-{max_r}, default 2).")
                        },
                        "after": {
                            "type": "integer",
                            "description": format!("Following chunks to include (0-{max_r}, default 2).")
                        }
                    },
                    "required": ["cid"]
                }),
            ),
        ];

        if self.cfg.include_notes {
            specs.push((
                "save_note",
                "Create or update a canonical working note (exempt from FIFO eviction). Reuse an existing key to supersede outdated facts.".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Short unique slug (e.g. 'deploy-port', 'auth-plan')."
                        },
                        "title": {
                            "type": "string",
                            "description": "Concise one-line title."
                        },
                        "body": {
                            "type": "string",
                            "description": "Current canonical facts, decisions, or constraints."
                        },
                        "priority": {
                            "type": "string",
                            "enum": ["p0", "p1", "p2"],
                            "description": "p0=critical, p1=normal (default), p2=low."
                        },
                        "constraints": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Optional short key=value invariants shown in the prompt header."
                        }
                    },
                    "required": ["key", "title", "body"]
                }),
            ));
            specs.push((
                "get_note",
                "Read the full body of a working note by key (or pass an empty key to list active notes).".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Note key from Working Notes, or empty string to list active notes."
                        }
                    },
                    "required": ["key"]
                }),
            ));
            specs.push((
                "archive_note",
                "Mark a working note as 'superseded' or 'archived' so it no longer clutters active context while remaining searchable.".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Note key to archive or supersede."
                        },
                        "status": {
                            "type": "string",
                            "enum": ["superseded", "archived"],
                            "description": "Lifecycle status (default 'superseded')."
                        }
                    },
                    "required": ["key"]
                }),
            ));
        }

        specs
    }

    /// Generate tool schema JSON array for `"openai"` (default; also vLLM/llama-server/Ollama),
    /// `"anthropic"`, or `"mcp"` (`"raw"`).
    pub fn schemas(&self, format: &str) -> Result<Value> {
        let fmt = format.trim().to_ascii_lowercase();
        let specs = self.tool_specs();
        let items: Vec<Value> = match fmt.as_str() {
            "" | "openai" => specs
                .into_iter()
                .map(|(name, desc, params)| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": desc,
                            "parameters": params
                        }
                    })
                })
                .collect(),
            "anthropic" => specs
                .into_iter()
                .map(|(name, desc, params)| {
                    json!({
                        "name": name,
                        "description": desc,
                        "input_schema": params
                    })
                })
                .collect(),
            "mcp" | "raw" => specs
                .into_iter()
                .map(|(name, desc, params)| {
                    json!({
                        "name": name,
                        "description": desc,
                        "inputSchema": params
                    })
                })
                .collect(),
            other => {
                return Err(crate::error::CogCacheError::InvalidArg(format!(
                    "unsupported schema format '{other}': expected 'openai', 'anthropic', or 'mcp'"
                )));
            }
        };
        Ok(Value::Array(items))
    }

    pub fn schemas_json(&self, format: &str) -> Result<String> {
        Ok(serde_json::to_string(&self.schemas(format)?)?)
    }

    /// Build a compact, token-efficient system prompt fragment describing the available tools,
    /// live valid `cid` range, active working notes, and optional outline note.
    pub fn system_prompt(
        &self,
        include_notes: bool,
        include_outline: bool,
        outline_key: Option<&str>,
    ) -> Result<String> {
        let st = self.store.stats()?;
        let max_cid = (st.next_cid - 1).max(0);
        let mut sections: Vec<String> = Vec::new();

        let mut instr = String::from(
            "You have CogCache virtual memory over long history and documents.\n\
             Use `search(query)` to locate relevant chunks and `expand(cid, before, after)` to read surrounding context.",
        );
        if self.cfg.include_notes {
            instr.push_str(
                "\nUse `save_note`, `get_note`, and `archive_note` to maintain canonical working notes across turns.",
            );
        }
        if max_cid > 0 {
            instr.push_str(&format!(
                "\nValid chunk IDs (cid) are integers in 1..{max_cid} (higher cid = more recent)."
            ));
        } else {
            instr.push_str("\nPaged memory currently has 0 chunks.");
        }
        sections.push(instr);

        if include_notes && st.notes > 0 {
            let rendered = self
                .store
                .render_notes(true, Some(self.cfg.max_prompt_notes))?;
            if !rendered.contains("(none)") {
                sections.push(rendered);
            }
        }

        if include_outline {
            let okey = outline_key
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .unwrap_or("outline");
            if let Some(note) = self.store.get_note(okey)? {
                if !note.body.trim().is_empty() {
                    sections.push(truncate_chars(&note.body, self.cfg.max_tool_chars));
                }
            }
        }

        Ok(sections.join("\n\n"))
    }

    /// Execute a tool call given its name and JSON arguments string.
    ///
    /// Invalid JSON or out-of-range arguments return a self-correcting error string (not `Err`)
    /// so the caller can feed it straight back to the LLM without crashing the agent loop.
    pub fn call(&self, name: &str, args_json: &str) -> Result<String> {
        let trimmed = args_json.trim();
        let val: Value = if trimmed.is_empty() {
            json!({})
        } else {
            match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    return Ok(format!(
                        "Error: invalid JSON arguments for tool '{name}': {e}. Please pass a valid JSON object."
                    ));
                }
            }
        };
        self.call_value(name, &val)
    }

    /// Execute a tool call given its name and parsed JSON object value.
    pub fn call_value(&self, name: &str, args: &Value) -> Result<String> {
        if !args.is_object() {
            return Ok(format!(
                "Error: arguments for tool '{name}' must be a JSON object."
            ));
        }
        match name.trim() {
            "search" => self.handle_search(args),
            "expand" => self.handle_expand(args),
            "save_note" if self.cfg.include_notes => self.handle_save_note(args),
            "get_note" if self.cfg.include_notes => self.handle_get_note(args),
            "archive_note" if self.cfg.include_notes => self.handle_archive_note(args),
            other => {
                let avail = if self.cfg.include_notes {
                    "search, expand, save_note, get_note, archive_note"
                } else {
                    "search, expand"
                };
                Ok(format!(
                    "Error: unknown tool '{other}'. Available tools: {avail}."
                ))
            }
        }
    }

    fn handle_search(&self, args: &Value) -> Result<String> {
        {
            let mut st = self.state.lock().unwrap();
            st.total_calls += 1;
            st.search_calls += 1;
        }
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if query.is_empty() {
            return Ok("Error: 'query' must be a non-empty string.".to_string());
        }

        let max_k = self.cfg.max_top_k.max(1);
        let top_k = (extract_int(args.get("top_k"), 5).max(1) as usize).min(max_k);
        let req_prefix = args
            .get("source_prefix")
            .and_then(|v| v.as_str())
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());

        let eff_prefix: Option<&str> = match (self.cfg.source_prefix.as_deref(), req_prefix) {
            (Some(base), Some(sub)) => {
                if sub.starts_with(base) {
                    Some(sub)
                } else {
                    return Ok(format!(
                        "Error: source_prefix '{sub}' is outside allowed scope '{base}'."
                    ));
                }
            }
            (Some(base), None) => Some(base),
            (None, Some(sub)) => Some(sub),
            (None, None) => None,
        };

        let store_stats = self.store.stats()?;
        let max_cid = (store_stats.next_cid - 1).max(0);
        let hits = self.store.search(
            query,
            SearchOptions {
                top_k: top_k + 2,
                source_prefix: eff_prefix,
                window: 0,
                max_chars: None,
                recency_weight: self.cfg.recency_weight,
                mode: &self.cfg.search_mode,
                best_last: false,
                multihop: false,
                snippet_chars: self.cfg.snippet_chars,
            },
        )?;

        if hits.is_empty() {
            return Ok(format!(
                "search('{query}'): (no matches in 1..{max_cid}). Try broader keywords or different terms."
            ));
        }

        let mut lines: Vec<String> = Vec::with_capacity(top_k);
        let mut top_new: Option<i64> = None;
        {
            let mut st = self.state.lock().unwrap();
            for h in &hits {
                if st.seen_cids.contains(&h.cid) {
                    let short = clamp_snippet(&h.snippet, 140);
                    lines.push(format!(
                        "- [cid={}/{max_cid} | already shown] {short}",
                        h.cid
                    ));
                } else {
                    lines.push(format!(
                        "- [cid={}/{max_cid} | {}] {}",
                        h.cid, h.source, h.snippet
                    ));
                    st.seen_cids.insert(h.cid);
                    if top_new.is_none() {
                        top_new = Some(h.cid);
                    }
                }
                if lines.len() >= top_k {
                    break;
                }
            }
        }

        let mut out = format!("search('{query}'):\n{}", lines.join("\n"));

        if self.cfg.auto_expand_top > 0 {
            if let Some(cid) = top_new {
                let used = out.chars().count();
                let remaining = self.cfg.max_tool_chars.saturating_sub(used + 64);
                if remaining >= 256 {
                    let rad = self.cfg.auto_expand_top.min(self.cfg.max_expand_radius);
                    let nb = self.store.expand(cid, rad, rad, remaining)?;
                    {
                        let mut st = self.state.lock().unwrap();
                        for ch in &nb.chunks {
                            st.seen_cids.insert(ch.cid);
                        }
                    }
                    if !nb.text.is_empty() {
                        out.push_str(&format!(
                            "\n\n[Expanded cid {}..{} of {max_cid}]\n{}",
                            nb.cid_lo, nb.cid_hi, nb.text
                        ));
                    }
                }
            }
        }

        Ok(truncate_chars(&out, self.cfg.max_tool_chars))
    }

    fn handle_expand(&self, args: &Value) -> Result<String> {
        {
            let mut st = self.state.lock().unwrap();
            st.total_calls += 1;
            st.expand_calls += 1;
        }
        let max_cid = (self.store.stats()?.next_cid - 1).max(0);
        if max_cid == 0 {
            return Ok("Error: memory is currently empty; no chunks available to expand.".to_string());
        }

        let cid = extract_int(args.get("cid"), -1);
        if cid < 1 || cid > max_cid {
            return Ok(format!(
                "Error: cid={cid} is out of valid range 1..{max_cid}. Call search() first to find valid chunk IDs."
            ));
        }

        let max_r = self.cfg.max_expand_radius;
        let bef = (extract_int(args.get("before"), 2).max(0) as usize).min(max_r);
        let aft = (extract_int(args.get("after"), 2).max(0) as usize).min(max_r);

        let nb = self
            .store
            .expand(cid, bef, aft, self.cfg.max_tool_chars.saturating_sub(64).max(256))?;

        // Enforce harness source_prefix scope on expand as well if configured
        if let Some(base) = self.cfg.source_prefix.as_deref() {
            let scoped_parts: Vec<String> = nb
                .chunks
                .iter()
                .filter(|ch| ch.source.starts_with(base))
                .map(|ch| format!("[cid={}] {}", ch.cid, ch.text))
                .collect();
            if scoped_parts.is_empty() {
                return Ok(format!(
                    "Error: cid={cid} is outside allowed scope '{base}'."
                ));
            }
            {
                let mut st = self.state.lock().unwrap();
                for ch in nb.chunks.iter().filter(|ch| ch.source.starts_with(base)) {
                    st.seen_cids.insert(ch.cid);
                }
            }
            let out = format!(
                "[Chunks cid {}..{} of {max_cid}]\n{}",
                nb.cid_lo,
                nb.cid_hi,
                scoped_parts.join("\n")
            );
            return Ok(truncate_chars(&out, self.cfg.max_tool_chars));
        }

        {
            let mut st = self.state.lock().unwrap();
            for ch in &nb.chunks {
                st.seen_cids.insert(ch.cid);
            }
        }
        let out = format!(
            "[Chunks cid {}..{} of {max_cid}]\n{}",
            nb.cid_lo, nb.cid_hi, nb.text
        );
        Ok(truncate_chars(&out, self.cfg.max_tool_chars))
    }

    fn handle_save_note(&self, args: &Value) -> Result<String> {
        let turn_seq = {
            let mut st = self.state.lock().unwrap();
            st.total_calls += 1;
            st.note_calls += 1;
            st.turn_seq
        };
        let key = args
            .get("key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let title = args
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let body = args
            .get("body")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if key.is_empty() || title.is_empty() {
            return Ok("Error: 'key' and 'title' must be non-empty strings.".to_string());
        }
        let priority = match args
            .get("priority")
            .and_then(|v| v.as_str())
            .unwrap_or("p1")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "p0" => "p0",
            "p2" => "p2",
            _ => "p1",
        };
        let constraints: Vec<String> = args
            .get("constraints")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        self.store.set_note(
            key,
            title,
            body,
            NoteOptions {
                constraints: &constraints,
                priority,
                status: "active",
                updated_seq: turn_seq,
            },
        )?;
        Ok(format!("Saved note `{key}` [{priority}|active]: {title}"))
    }

    fn handle_get_note(&self, args: &Value) -> Result<String> {
        {
            let mut st = self.state.lock().unwrap();
            st.total_calls += 1;
            st.note_calls += 1;
        }
        let key = args
            .get("key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if key.is_empty() {
            let md = self
                .store
                .render_notes(true, Some(self.cfg.max_prompt_notes))?;
            return Ok(truncate_chars(&md, self.cfg.max_tool_chars));
        }
        match self.store.get_note(key)? {
            Some(n) => {
                let mut out = format!("### [{}|{}] `{}`: {}\n", n.priority, n.status, n.key, n.title);
                if !n.constraints.is_empty() {
                    out.push_str(&format!("Constraints: {}\n", n.constraints.join("; ")));
                }
                out.push_str(&n.body);
                Ok(truncate_chars(&out, self.cfg.max_tool_chars))
            }
            None => {
                let active = self.store.search_notes("", true, Some(12))?;
                if active.is_empty() {
                    Ok(format!("Note `{key}` not found. No active notes exist yet."))
                } else {
                    let keys: Vec<&str> = active.iter().map(|n| n.key.as_str()).collect();
                    Ok(format!(
                        "Note `{key}` not found. Active notes: {}",
                        keys.join(", ")
                    ))
                }
            }
        }
    }

    fn handle_archive_note(&self, args: &Value) -> Result<String> {
        {
            let mut st = self.state.lock().unwrap();
            st.total_calls += 1;
            st.note_calls += 1;
        }
        let key = args
            .get("key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if key.is_empty() {
            return Ok("Error: 'key' must be a non-empty string.".to_string());
        }
        let status = match args
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("superseded")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "archived" => "archived",
            _ => "superseded",
        };
        if self.store.set_note_status(key, status)? {
            Ok(format!("Marked note `{key}` as {status}."))
        } else {
            Ok(format!("Note `{key}` not found."))
        }
    }
}
