#include "nexus_simple.h"
#include <stdio.h>
#include <string.h>

// The server must already be running. Do not synthesize speed/quality.
int main(int argc, char ** argv) {
    const char * url = argc > 1 ? argv[1] : "http://127.0.0.1:8080";
    const char * model = argc > 2 ? argv[2] : "local-model";
    const char * inputs[] = {
        "hey folks can someone please send me the quarterly report before Friday",
        "just a heads up that we moved the design review to 14:30 on Tuesday",
        "the meeting room is unavailable so we need to meet online instead"
    };
    nexus_generation_t * g = nexus_generation_create(url, model, 2048, 128);
    nexus_rewriting_t * rw = nexus_rewriting_create(g, false);
    if (!rw) {
        nexus_generation_free(g);
        return 2;
    }
    double ms = 0, tokens = 0;
    int rc = 0;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(*inputs); ++i) {
        nexus_rewrite_result_t * r = nexus_rewrite(rw, inputs[i], (uint32_t) strlen(inputs[i]), NEXUS_REWRITE_FORMAL);
        if (!r || !r->tokens_out || r->elapsed_ms <= 0 || !strcmp(r->original_text, r->rewritten_text)) {
            fprintf(stderr, "Request %zu failed, unchanged, incomplete or missing usage\n", i + 1);
            rc = 1;
        } else {
            printf("%zu: %.2f ms, %u completion tokens, %s\n", i + 1, r->elapsed_ms, r->tokens_out, r->rewritten_text);
            ms += r->elapsed_ms;
            tokens += r->tokens_out;
        }
        nexus_rewrite_result_free(r);
        if (rc) break;
    }
    if (!rc) printf("Observed end-to-end: %.2f output tokens/s\n", tokens * 1000 / ms);
    nexus_rewriting_free(rw);
    nexus_generation_free(g);
    return rc;
}
