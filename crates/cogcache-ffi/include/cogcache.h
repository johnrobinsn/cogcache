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

/**
 * Load CPU ONNX EmbeddingGemma-2 (downloads automatically from HuggingFace on first call).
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
 * Open a CogCache L1-L3 store.
 * - db_path: NULL or ":memory:" for ephemeral in-RAM context; file path for disk-backed SQLite.
 * - l3_max_mb: Soft FIFO cap in MiB (<= 0 disables eviction; triggers at 1.10x, trims to 0.95x).
 * - enable_bg_eviction: Spawn low-priority background FIFO eviction thread.
 * - embedder: Optional shared ONNX embedder handle (NULL for FTS5-only mode).
 */
CogCacheHandle* cogcache_open(
    const char* db_path,
    double l3_max_mb,
    bool enable_bg_eviction,
    const CogCacheEmbedderHandle* embedder
);

void cogcache_close(CogCacheHandle* cc);

/** Upsert a canonical L2 thread (exempt from L3 FIFO eviction). Returns 0 on success, -1 on error. */
int32_t cogcache_upsert_l2(
    CogCacheHandle* cc,
    const char* slug,
    const char* title,
    const char* body,
    const char* status,
    const char* priority,
    const char* constraints_json,
    int64_t updated_seq
);

/** Ingest text into L3 (chunked + zlib + FTS5 + optional sqlite-vec int8[768]). Returns chunk count or -1. */
int32_t cogcache_ingest_l3_text(
    CogCacheHandle* cc,
    const char* text,
    const char* ref_name,
    const char* thread_id,
    const char* header,
    bool pinned,
    bool embed_dense
);

/** Run hybrid/bm25/dense L3 search; returns newly allocated JSON array string (free with cogcache_free_string). */
char* cogcache_l3_search_json(
    CogCacheHandle* cc,
    const char* query,
    int32_t top_k,
    const char* mode,
    int32_t snippet_chars
);

/** Read contiguous chunks around `cid`; returns newly allocated JSON object string (free with cogcache_free_string). */
char* cogcache_l3_read_neighbors_json(
    CogCacheHandle* cc,
    int64_t cid,
    int32_t before,
    int32_t after,
    int32_t max_chars
);

/** Build & pin zero-LLM-cost L2 structural outline; returns newly allocated string (free with cogcache_free_string). */
char* cogcache_build_l2_outline(
    CogCacheHandle* cc,
    const char* slug,
    const char* title,
    int32_t max_entries
);

/** Trigger amortized FIFO eviction if above 1.10x cap. Returns evicted row count or -1 on error. */
int32_t cogcache_evict_fifo(CogCacheHandle* cc, int32_t batch_rows);

/** Return JSON stats snapshot (free with cogcache_free_string). */
char* cogcache_stats_json(CogCacheHandle* cc);

/** Serialize the entire :memory: or on-disk DB into a portable byte buffer (free with cogcache_free_bytes). */
int32_t cogcache_serialize(CogCacheHandle* cc, uint8_t** out_buf, size_t* out_len);

/** Restore an ephemeral :memory: store from a snapshot buffer. */
CogCacheHandle* cogcache_deserialize(
    const uint8_t* buf,
    size_t len,
    double l3_max_mb,
    const CogCacheEmbedderHandle* embedder
);

/** Last thread-local error message (caller must NOT free). */
const char* cogcache_last_error(void);

void cogcache_free_string(char* s);
void cogcache_free_bytes(uint8_t* buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* COGCACHE_H */
