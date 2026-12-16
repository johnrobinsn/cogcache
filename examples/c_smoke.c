#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cogcache.h"

int main(void) {
    CogCacheEmbedderHandle* emb = cogcache_embedder_open_onnx(NULL, NULL, NULL, 4);
    assert(emb != NULL);

    CogCacheHandle* cc = cogcache_open(":memory:", 64.0, false, emb);
    assert(cc != NULL);

    assert(cogcache_upsert_l2(
               cc, "net", "Port Policy", "CURRENT FINAL: port=7412",
               "active", "p0", "[\"port=7412\"]", 1) == 0);

    int n = cogcache_ingest_l3_text(
        cc,
        "Keiko takes the express train past Shibuya every morning.\n"
        "The telemetry listener moved to port 7412 after SRE sign-off.",
        "chat-1", "", "[session_1 | 2026-12-15]", false, true);
    assert(n >= 1);

    char* hits = cogcache_l3_search_json(cc, "Japanese metropolis train commute", 3, "hybrid", 200);
    assert(hits != NULL && strstr(hits, "Shibuya") != NULL);
    printf("Hybrid search OK: %s\n", hits);
    cogcache_free_string(hits);

    uint8_t* snap = NULL;
    size_t slen = 0;
    assert(cogcache_serialize(cc, &snap, &slen) == 0 && slen > 0);
    CogCacheHandle* restored = cogcache_deserialize(snap, slen, 64.0, emb);
    assert(restored != NULL);

    char* st = cogcache_stats_json(restored);
    printf("Restored stats: %s\n", st);
    cogcache_free_string(st);

    cogcache_free_bytes(snap, slen);
    cogcache_close(restored);
    cogcache_close(cc);
    cogcache_embedder_close(emb);
    return 0;
}
