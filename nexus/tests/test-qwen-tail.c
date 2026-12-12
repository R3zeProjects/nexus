#include "nexus-offload.h"
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s\n", #x); return 1; } } while (0)

// Public GGUF tensor offsets, revision f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c.
// 40 trunk blocks, one optional MTP block, output.weight plus the three output_hc tensors.
// PLE is an input gather (15,360,344,064 bytes), not a repeating GPU block.
static const uint64_t sizes[] = {
    626500608, 641147904, 626500608, 621374720, 626500608, 587084544, 587084544, 621374720,
    587084544, 587084544, 626500608, 585161728, 587084544, 626500608, 587084544, 585161728,
    626500608, 587084544, 587084544, 621374720, 587084544, 587084544, 626500608, 585161728,
    587084544, 626500608, 587084544, 585161728, 626500608, 587084544, 587084544, 621374720,
    587084544, 587084544, 626500608, 621374720, 626500608, 626500608, 626500608, 621374720,
    486792192, 421666816
};

int main(void) {
    for (unsigned budget = 0; budget <= 16384; budget += 256) {
        uint64_t cap = (uint64_t) budget << 20;
        int first = nexus_gpu_suffix(sizes, 40, 41, 0, cap);
        CHECK(first >= 0 && first <= 41);
        uint64_t used = first == 41 ? 0 : sizes[41];
        for (int i = first; i < 40; ++i) used += sizes[i];
        CHECK(used <= cap);
        if (first > 0) CHECK(used + sizes[first == 41 ? 41 : first-1] > cap);
        if (budget == 12288) CHECK(first == 20);
        if (budget == 6144) CHECK(first == 31);
    }
    CHECK(nexus_gpu_suffix(sizes, 40, 41, 39, UINT64_MAX) == 39);
    CHECK(nexus_gpu_suffix(sizes, 40, 41, 0, sizes[41]-1) == 41);
    CHECK(nexus_gpu_suffix(sizes, 40, 41, 0, sizes[41]) == 40);
    CHECK(nexus_gpu_suffix(sizes, 41, 41, 0, sizes[41]+sizes[40]) == 40);
    return 0;
}
