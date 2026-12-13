#pragma once
#include "llama.h"

// Internal ABI shared by the bundled worker and llama library. Fill a single
// text sequence in one call. Returns rows whose sequence set was reused, or
// -1 for invalid input. No context or KV access is performed on this path.
LLAMA_API int32_t llama_nexus_pack_text_v1(
    llama_batch_ext * batch, const llama_token * ids, int32_t count,
    llama_pos position, bool last_output);
