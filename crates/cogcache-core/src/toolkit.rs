use crate::error::Result;
use crate::store::{CogCacheStore, NoteOptions, SearchOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

fn default_tool_prefix() -> String {
    "memory_".to_string()
}

/// Configuration for [`CogCacheToolKit`], controlling exposed LLM tools and L1 safety guardrails.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolKitConfig {
    /// Prefix prepended to all exposed tool names (default `"memory_"` → `memory_search`,
    /// `memory_expand`, `memory_save_note`, `memory_get_note`, `memory_archive_note`).
    /// Prevents name collisions with `grep` / `web_search` in multi-tool coding agents.
    /// Set to `""` to expose unprefixed names (`search`, `expand`, ...).
    #[serde(default = "default_tool_prefix")]
    pub tool_prefix: String,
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
            tool_prefix: default_tool_prefix(),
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

    fn tool_name(&self, base: &str) -> String {
        let p = self.cfg.tool_prefix.trim();
        if p.is_empty() {
            base.to_string()
        } else {
            format!("{p}{base}")
        }
    }

    fn strip_tool_prefix<'a>(&self, name: &'a str) -> Option<&'a str> {
        let trimmed = name.trim();
        let p = self.cfg.tool_prefix.trim();
        if p.is_empty() {
            Some(trimmed)
        } else {
            trimmed.strip_prefix(p)
        }
    }

    /// Return the exact list of tool names exposed by this toolkit (with `tool_prefix` applied).
    pub fn tool_names(&self) -> Vec<String> {
        let mut names = vec![self.tool_name("search"), self.tool_name("expand")];
        if self.cfg.include_notes {
            names.push(self.tool_name("save_note"));
            names.push(self.tool_name("get_note"));
            names.push(self.tool_name("archive_note"));
        }
        names
    }

    /// Return `true` if `name` matches one of the currently enabled tools on this toolkit.
    pub fn handles_tool(&self, name: &str) -> bool {
        match self.strip_tool_prefix(name) {
            Some("search" | "expand") => true,
            Some("save_note" | "get_note" | "archive_note") => self.cfg.include_notes,
            _ => false,
        }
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
    fn tool_specs(&self) -> Vec<(String, String, Value)> {
        let max_k = self.cfg.max_top_k.max(1);
        let max_r = self.cfg.max_expand_radius.max(1);
        let search_name = self.tool_name("search");
        let expand_name = self.tool_name("expand");
        let mut specs = vec![
            (
                search_name.clone(),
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
                expand_name,
                "Read contiguous chunks immediately before and after a specific chunk ID (cid) from paged memory to inspect surrounding turns, dates, or code lines.".to_string(),
                json!({
                    "type": "object",
                    "properties": {
                        "cid": {
                            "type": "integer",
                            "description": format!("Integer chunk ID (cid) returned by {search_name}() or the outline.")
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
                self.tool_name("save_note"),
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
                self.tool_name("get_note"),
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
                self.tool_name("archive_note"),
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

        let search_name = self.tool_name("search");
        let expand_name = self.tool_name("expand");
        let mut instr = format!(
            "You have CogCache virtual memory over long history and documents.\n\
             Use `{search_name}(query)` to locate relevant chunks and `{expand_name}(cid, before, after)` to read surrounding context."
        );
        if self.cfg.include_notes {
            let save_name = self.tool_name("save_note");
            let get_name = self.tool_name("get_note");
            let archive_name = self.tool_name("archive_note");
            instr.push_str(&format!(
                "\nUse `{save_name}`, `{get_name}`, and `{archive_name}` to maintain canonical working notes across turns."
            ));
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
        match self.strip_tool_prefix(name) {
            Some("search") => self.handle_search(args),
            Some("expand") => self.handle_expand(args),
            Some("save_note") if self.cfg.include_notes => self.handle_save_note(args),
            Some("get_note") if self.cfg.include_notes => self.handle_get_note(args),
            Some("archive_note") if self.cfg.include_notes => self.handle_archive_note(args),
            _ => {
                let avail = self.tool_names().join(", ");
                Ok(format!(
                    "Error: unknown tool '{}'. Available tools: {avail}.",
                    name.trim()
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

        let search_name = self.tool_name("search");
        if hits.is_empty() {
            return Ok(format!(
                "{search_name}('{query}'): (no matches in 1..{max_cid}). Try broader keywords or different terms."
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

        let mut out = format!("{search_name}('{query}'):\n{}", lines.join("\n"));

        if self.cfg.auto_expand_top > 0 {
            if let Some(cid) = top_new {
                let used = out.chars().count();
                let remaining = self.cfg.max_tool_chars.saturating_sub(used + 64);
                if remaining >= 256 {
                    let rad = self.cfg.auto_expand_top.min(self.cfg.max_expand_radius);
                    let nb = self.store.expand(cid, rad, rad, remaining)?;
                    let (expanded_lo, expanded_hi, expanded_text) =
                        if let Some(base) = eff_prefix {
                            let scoped: Vec<_> = nb
                                .chunks
                                .iter()
                                .filter(|ch| ch.source.starts_with(base))
                                .collect();
                            let mut st = self.state.lock().unwrap();
                            for ch in &scoped {
                                st.seen_cids.insert(ch.cid);
                            }
                            let lo = scoped.first().map(|c| c.cid).unwrap_or(nb.cid_lo);
                            let hi = scoped.last().map(|c| c.cid).unwrap_or(nb.cid_hi);
                            let body = scoped
                                .iter()
                                .map(|ch| format!("[cid={}] {}", ch.cid, ch.text))
                                .collect::<Vec<_>>()
                                .join("\n");
                            (lo, hi, body)
                        } else {
                            let mut st = self.state.lock().unwrap();
                            for ch in &nb.chunks {
                                st.seen_cids.insert(ch.cid);
                            }
                            (nb.cid_lo, nb.cid_hi, nb.text)
                        };
                    if !expanded_text.is_empty() {
                        out.push_str(&format!(
                            "\n\n[Expanded cid {expanded_lo}..{expanded_hi} of {max_cid}]\n{expanded_text}"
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
            let search_name = self.tool_name("search");
            return Ok(format!(
                "Error: cid={cid} is out of valid range 1..{max_cid}. Call {search_name}() first to find valid chunk IDs."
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
            let scoped: Vec<_> = nb
                .chunks
                .iter()
                .filter(|ch| ch.source.starts_with(base))
                .collect();
            if scoped.is_empty() {
                return Ok(format!(
                    "Error: cid={cid} is outside allowed scope '{base}'."
                ));
            }
            let scoped_lo = scoped.first().map(|c| c.cid).unwrap_or(nb.cid_lo);
            let scoped_hi = scoped.last().map(|c| c.cid).unwrap_or(nb.cid_hi);
            let scoped_parts: Vec<String> = scoped
                .iter()
                .map(|ch| format!("[cid={}] {}", ch.cid, ch.text))
                .collect();
            {
                let mut st = self.state.lock().unwrap();
                for ch in &scoped {
                    st.seen_cids.insert(ch.cid);
                }
            }
            let out = format!(
                "[Chunks cid {scoped_lo}..{scoped_hi} of {max_cid}]\n{}",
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
