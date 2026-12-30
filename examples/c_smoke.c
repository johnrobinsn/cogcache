#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cogcache.h"

int main(void) {
    CogCacheEmbedderHandle* emb = cogcache_embedder_default();
    assert(emb != NULL);

    CogCacheHandle* cc = cogcache_open(":memory:", 64.0, 0.0, false, emb);
    assert(cc != NULL);

    assert(cogcache_set_note(
               cc, "net", "Port Policy", "CURRENT FINAL: port=7412",
               "[\"port=7412\"]", "p0", "active", 1) == 0);

    char* note = cogcache_get_note_json(cc, "net");
    assert(note != NULL && strstr(note, "port=7412") != NULL);
    cogcache_free_string(note);

    char* rendered = cogcache_render_notes(cc, true, 16);
    assert(rendered != NULL && strstr(rendered, "`net`") != NULL);
    cogcache_free_string(rendered);

    int n = cogcache_ingest(
        cc,
        "Keiko takes the express train past Shibuya every morning.\n"
        "The telemetry listener moved to port 7412 after SRE sign-off.",
        "chat-1", "[session_1 | 2026-12-15]", false, true, "");
    assert(n >= 1);

    char* hits = cogcache_search_json(
        cc, "Japanese metropolis train commute", 3, NULL, 0, 0, -1.0, "hybrid", false, false, 200);
    assert(hits != NULL && strstr(hits, "Shibuya") != NULL);
    printf("Hybrid search OK: %s\n", hits);
    cogcache_free_string(hits);

    char* expanded = cogcache_expand_json(cc, 1, 1, 1, 2000);
    assert(expanded != NULL && strstr(expanded, "Shibuya") != NULL);
    cogcache_free_string(expanded);

    CogCacheToolKitHandle* tk = cogcache_toolkit_new(cc, true, 1, 4000);
    assert(tk != NULL);
    assert(cogcache_toolkit_handles_tool(tk, "memory_search"));
    assert(!cogcache_toolkit_handles_tool(tk, "search"));
    char* schemas = cogcache_toolkit_schemas_json(tk, "openai");
    assert(schemas != NULL && strstr(schemas, "\"memory_search\"") != NULL && strstr(schemas, "\"memory_save_note\"") != NULL);
    cogcache_free_string(schemas);
    char* tk_out = cogcache_toolkit_call(tk, "memory_search", "{\"query\":\"Japanese train commute\",\"top_k\":2}");
    assert(tk_out != NULL && strstr(tk_out, "Shibuya") != NULL);
    cogcache_free_string(tk_out);
    cogcache_toolkit_close(tk);

    uint8_t* snap = NULL;
    size_t slen = 0;
    assert(cogcache_serialize(cc, &snap, &slen) == 0 && slen > 0);
    CogCacheHandle* restored = cogcache_deserialize(snap, slen, 64.0, 0.0, emb);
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
