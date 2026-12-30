#ifndef COGCACHE_H
#define COGCACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CogCacheHandle CogCacheHandle;
typedef struct CogCacheEmbedderHandle CogCacheEmbedderHandle;
typedef struct CogCacheToolKitHandle CogCacheToolKitHandle;

/**
 * Return a handle to the process-wide shared CPU ONNX EmbeddingGemma-2 embedder
 * (auto-downloads from HuggingFace on first call; 0 MB GPU VRAM).
 * Free the returned handle with cogcache_embedder_close().
 */
CogCacheEmbedderHandle* cogcache_embedder_default(void);

/**
 * Load a custom-configured CPU ONNX EmbeddingGemma-2 embedder.
 * - hf_repo: NULL for default ("johnrobinsn/cogcache-embeddinggemma-2-onnx").
 * - local_dir: Optional local directory containing tokenizer.json + onnx/model_q4.onnx (NULL to use HF cache).
 * - hf_token: Optional HuggingFace token (NULL to read HF_TOKEN env or ~/.cache/huggingface/token).
 * Returns NULL on error (inspect cogcache_last_error()).
 */
CogCacheEmbedderHandle* cogcache_embedder_open_onnx(
    const char* hf_repo,
    const char* local_dir,
    const char* hf_token,
    int32_t intra_threads
);

void cogcache_embedder_close(CogCacheEmbedderHandle* embedder);

/**
 * Open a CogCache store.
 * - db_path: NULL or ":memory:" for ephemeral in-RAM context; file path for disk-backed SQLite.
 * - max_mb: Soft FIFO cap in MiB (<= 0 disables eviction; triggers at 1.10x, trims to 0.95x).
 * - recency_weight: RRF recency boost (0.0 for static docs/code; 0.15-0.25 for live agents).
 * - enable_bg_eviction: Spawn low-priority background FIFO eviction thread.
 * - embedder: Shared ONNX embedder handle (from cogcache_embedder_default() or cogcache_embedder_open_onnx(), or NULL for BM25-only mode).
 */
CogCacheHandle* cogcache_open(
    const char* db_path,
    double max_mb,
    double recency_weight,
    bool enable_bg_eviction,
    const CogCacheEmbedderHandle* embedder
);

void cogcache_close(CogCacheHandle* cc);

/** Ingest text into paged memory (chunked + deduped + zlib + FTS5 + optional sqlite-vec int8[768]). Returns chunk count or -1. */
int32_t cogcache_ingest(
    CogCacheHandle* cc,
    const char* text,
    const char* source,
    const char* header,
    bool pinned,
    bool embed,
    const char* thread_id
);

/**
 * Unified hybrid/bm25/dense search returning a newly allocated JSON array of SearchHit objects
 * (free with cogcache_free_string).
 * - source_prefix: Optional source prefix filter (NULL for all sources).
 * - window: 0 for single-chunk hits; >0 to expand ±window neighbor chunks and merge overlapping spans.
 * - max_chars: <= 0 for unlimited; >0 to budget total returned text chars.
 * - recency_weight: < 0.0 to use the store default; >= 0.0 to override per query.
 * - mode: "hybrid" (default if NULL), "bm25", or "dense".
 * - best_last: If true, order hits ascending by score (best match last).
 * - multihop: If true, follow linked identifiers across a second BM25 hop.
 * - snippet_chars: <= 0 defaults to 280.
 */
char* cogcache_search_json(
    CogCacheHandle* cc,
    const char* query,
    int32_t top_k,
    const char* source_prefix,
    int32_t window,
    int32_t max_chars,
    double recency_weight,
    const char* mode,
    bool best_last,
    bool multihop,
    int32_t snippet_chars
);

/** Expand contiguous chunks around `cid`; returns newly allocated JSON object string (free with cogcache_free_string). */
char* cogcache_expand_json(
    CogCacheHandle* cc,
    int64_t cid,
    int32_t before,
    int32_t after,
    int32_t max_chars
);

/** Create or update a canonical working note (exempt from FIFO eviction). Returns 0 on success, -1 on error. */
int32_t cogcache_set_note(
    CogCacheHandle* cc,
    const char* key,
    const char* title,
    const char* body,
    const char* constraints_json,
    const char* priority,
    const char* status,
    int64_t updated_seq
);

/** Fetch a single working note by key as JSON (free with cogcache_free_string). Returns NULL if not found or on error. */
char* cogcache_get_note_json(CogCacheHandle* cc, const char* key);

/**
 * Search working notes (or list all matching notes when `query` is NULL or empty).
 * - limit: <= 0 for no limit.
 * Returns a newly allocated JSON array string (free with cogcache_free_string).
 */
char* cogcache_search_notes_json(
    CogCacheHandle* cc,
    const char* query,
    bool active_only,
    int32_t limit
);

/** Update a note's status ("active", "pinned", "archived", "superseded"). Returns 1 if updated, 0 if not found, -1 on error. */
int32_t cogcache_set_note_status(CogCacheHandle* cc, const char* key, const char* status);

/** Delete a working note by key. Returns 1 if deleted, 0 if not found, -1 on error. */
int32_t cogcache_delete_note(CogCacheHandle* cc, const char* key);

/** Render compact Markdown summary of working notes (`max_items <= 0` renders all). Free with cogcache_free_string(). */
char* cogcache_render_notes(CogCacheHandle* cc, bool active_only, int32_t max_items);

/** Build & pin a zero-LLM-cost structural outline note; returns newly allocated string (free with cogcache_free_string). */
char* cogcache_build_outline_note(
    CogCacheHandle* cc,
    const char* key,
    const char* title,
    int32_t max_entries
);

/** Trigger amortized FIFO eviction if above high watermark. Returns evicted row count or -1 on error. */
int32_t cogcache_evict(CogCacheHandle* cc, int32_t batch_rows);

/** Force a WAL checkpoint on disk-backed stores (no-op for :memory:). Returns 0 on success, -1 on error. */
int32_t cogcache_checkpoint_wal(CogCacheHandle* cc);

/** Return JSON stats snapshot (free with cogcache_free_string). */
char* cogcache_stats_json(CogCacheHandle* cc);

/** Serialize the entire :memory: or on-disk DB into a portable byte buffer (free with cogcache_free_bytes). */
int32_t cogcache_serialize(CogCacheHandle* cc, uint8_t** out_buf, size_t* out_len);

/** Restore an ephemeral :memory: store from a snapshot buffer. */
CogCacheHandle* cogcache_deserialize(
    const uint8_t* buf,
    size_t len,
    double max_mb,
    double recency_weight,
    const CogCacheEmbedderHandle* embedder
);

/**
 * Create a framework-agnostic LLM tool-calling adapter over an open CogCacheHandle
 * using the default `"memory_"` tool prefix (`memory_search`, `memory_expand`, ...).
 * - include_notes: If true, exposes memory_save_note / memory_get_note / memory_archive_note as well.
 * - auto_expand_top: Automatically expand the top unseen hit in search by ±N chunks (0 disables).
 * - max_tool_chars: <= 0 defaults to 4000.
 */
CogCacheToolKitHandle* cogcache_toolkit_new(
    const CogCacheHandle* cc,
    bool include_notes,
    int32_t auto_expand_top,
    int32_t max_tool_chars
);

/**
 * Same as cogcache_toolkit_new() with an explicit tool_prefix (NULL uses default `"memory_"`, `""` disables prefix).
 */
CogCacheToolKitHandle* cogcache_toolkit_new_with_prefix(
    const CogCacheHandle* cc,
    bool include_notes,
    int32_t auto_expand_top,
    int32_t max_tool_chars,
    const char* tool_prefix
);

void cogcache_toolkit_close(CogCacheToolKitHandle* tk);

/** Return true if tool_name matches an enabled tool on this toolkit. */
bool cogcache_toolkit_handles_tool(const CogCacheToolKitHandle* tk, const char* tool_name);

/** Return JSON array of tool schemas for format ("openai", "anthropic", or "mcp"). Free with cogcache_free_string(). */
char* cogcache_toolkit_schemas_json(const CogCacheToolKitHandle* tk, const char* format);

/** Render compact system prompt instructions, active notes, and optional outline. Free with cogcache_free_string(). */
char* cogcache_toolkit_system_prompt(
    const CogCacheToolKitHandle* tk,
    bool include_notes,
    bool include_outline,
    const char* outline_key
);

/** Execute a guarded LLM tool call given tool name and JSON arguments string. Free with cogcache_free_string(). */
char* cogcache_toolkit_call(
    CogCacheToolKitHandle* tk,
    const char* tool_name,
    const char* args_json
);

/** Clear per-turn seen_cids and advance turn_seq by 1. Returns new turn_seq (or -1 on null handle). */
int64_t cogcache_toolkit_next_turn(CogCacheToolKitHandle* tk);

/** Clear seen_cids without changing turn_seq. */
void cogcache_toolkit_reset_seen(CogCacheToolKitHandle* tk);

/** Last thread-local error message (caller must NOT free). */
const char* cogcache_last_error(void);

void cogcache_free_string(char* s);
void cogcache_free_bytes(uint8_t* buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* COGCACHE_H */
