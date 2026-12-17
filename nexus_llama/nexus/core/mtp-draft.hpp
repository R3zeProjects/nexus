#pragma once

#include <llama.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace nx {

// Native Multi-Token Prediction (MTP) drafter (e.g. Qwen4Exp blk.40) using
// zero-copy GPU h_nextn_dev state handoff and exact target verification.
class MtpDrafter {
    using ContextPtr = std::unique_ptr<llama_context, decltype(&llama_free)>;
    using BatchPtr   = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

    ContextPtr ctx_{nullptr, llama_free};
    BatchPtr batch_{nullptr, llama_batch_ext_free};
    llama_context * target_ = nullptr;
    llama_memory_t mem_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    int32_t target_batch_ = 0;
    int32_t mtp_batch_ = 0;
    int32_t n_embd_out_ = 0;
    int32_t n_vocab_ = 0;
    int k_draft_ = 0;
    int last_anchor_row_ = -1;
    bool has_prev_h_ = false;
    bool enabled_ = false;
    size_t synced_len_ = 0;
    size_t pending_base_ = 0;
    std::vector<llama_token> pending_toks_;
    std::vector<float> tmp_h_;
    std::vector<float> prev_h_;

    static llama_token argmax_logits(const float * logits, int32_t n) {
        if (!logits || n < 1) return 0;
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < n; ++i) {
            const float v = logits[i];
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }

    bool eval_mtp_batch(const llama_token * toks, const llama_pos * pos, const int32_t * state_rows, int n, bool need_last_logits) {
        if (n <= 0) return true;
        llama_batch_ext_clear(batch_.get());
        for (int i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch_.get(), 0, toks[i]);
            if (idx < 0) return false;
            if (!llama_batch_ext_set_pos(batch_.get(), idx, &pos[i])) return false;
            if (!llama_batch_ext_set_embd_state_row(batch_.get(), idx, state_rows[i])) return false;
            if (need_last_logits && i + 1 == n) {
                if (!llama_batch_ext_set_output_logits(batch_.get(), idx, true)) return false;
            }
        }
        return llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get()) == 0;
    }

public:
    bool enabled() const noexcept { return enabled_; }
    int k_draft() const noexcept { return enabled_ ? k_draft_ : 0; }
    int anchor_row() const noexcept { return last_anchor_row_; }
    void set_anchor_row(int row) noexcept { last_anchor_row_ = row; }

    bool init(
        llama_model * model,
        llama_context * target_ctx,
        const llama_vocab * vocab,
        int k_draft,
        int n_ctx,
        int n_batch,
        int n_ubatch,
        int threads,
        int threads_batch,
        int experts_active,
        int experts_active_mid,
        bool has_gpu,
        ggml_threadpool_t pool,
        ggml_abort_callback abort_cb,
        void * abort_ud) {
        enabled_ = false;
        if (!model || !target_ctx || !vocab || k_draft <= 0) return false;
        if (llama_model_n_layer_nextn(model) <= 0) return false;

        const int32_t embd_out = llama_model_n_embd_out(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        if (embd_out <= 0 || n_vocab <= 0) return false;

        llama_set_embeddings_nextn(target_ctx, true, false);
        if (!llama_set_embeddings_nextn_dev(target_ctx, true)) return false;

        auto cp = llama_context_default_params();
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_ctx = uint32_t(n_ctx);
        cp.n_batch = uint32_t(std::min(n_batch, 256));
        cp.n_ubatch = uint32_t(std::min(n_ubatch, 128));
        cp.n_threads = threads;
        cp.n_threads_batch = threads_batch;
        cp.n_seq_max = 1;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
        cp.n_rs_seq = 0;
        cp.nexus_top1 = false;
        cp.no_perf = true;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.offload_kqv = cp.op_offload = has_gpu;
        // Draft block only proposes candidates (target verifies 100% losslessly): 4/8 experts runs 2x faster!
        cp.nexus_n_expert_used = (experts_active > 0 && experts_active < 4) ? experts_active : 4;
        cp.nexus_n_expert_used_mid = (experts_active_mid > 0 && experts_active_mid < 4) ? experts_active_mid : 4;

        ctx_.reset(llama_init_from_model(model, cp));
        if (!ctx_) {
            llama_set_embeddings_nextn_dev(target_ctx, false);
            llama_set_embeddings_nextn(target_ctx, false, false);
            return false;
        }
        if (pool) llama_attach_threadpool(ctx_.get(), pool, pool);
        if (abort_cb) llama_set_abort_callback(ctx_.get(), abort_cb, abort_ud);

        llama_set_embeddings_nextn(ctx_.get(), true, false);
        if (!llama_set_embeddings_nextn_dev(ctx_.get(), true) ||
            !llama_set_ctx_state_src(ctx_.get(), target_ctx)) {
            ctx_.reset();
            llama_set_embeddings_nextn_dev(target_ctx, false);
            llama_set_embeddings_nextn(target_ctx, false, false);
            return false;
        }

        batch_.reset(llama_batch_ext_init(ctx_.get()));
        mem_ = llama_get_memory(ctx_.get());
        if (!batch_ || !mem_) {
            ctx_.reset();
            return false;
        }

        target_ = target_ctx;
        vocab_ = vocab;
        target_batch_ = int32_t(llama_n_batch(target_ctx));
        mtp_batch_ = int32_t(llama_n_batch(ctx_.get()));
        n_embd_out_ = embd_out;
        n_vocab_ = n_vocab;
        k_draft_ = k_draft;
        tmp_h_.resize(size_t(embd_out));
        prev_h_.resize(size_t(embd_out));
        last_anchor_row_ = -1;
        has_prev_h_ = false;
        synced_len_ = 0;
        pending_toks_.clear();
        pending_base_ = 0;
        enabled_ = true;
        return true;
    }

    void reset() {
        if (!enabled_) return;
        llama_synchronize(ctx_.get());
        llama_memory_clear(mem_, false);
        last_anchor_row_ = -1;
        has_prev_h_ = false;
        synced_len_ = 0;
        pending_toks_.clear();
        pending_base_ = 0;
    }

    // Call right after target_ctx finishes evaluating `count` prompt tokens starting at `first`.
    bool on_target_prefill_batch(const llama_token * toks, size_t first, size_t count) {
        if (!enabled_ || count == 0) return true;
        if (first == 0) {
            llama_memory_clear(mem_, false);
            has_prev_h_ = false;
            synced_len_ = 0;
            pending_toks_.clear();
            pending_base_ = 0;
        } else if (synced_len_ != first) {
            // Prefix-cache / kv_continue / restored snapshot where MTP KV is not aligned:
            // disable speculation for this turn cleanly instead of using stale MTP KV.
            has_prev_h_ = false;
            last_anchor_row_ = -1;
            synced_len_ = 0;
            pending_toks_.clear();
            pending_base_ = 0;
            return true;
        }
        if (has_prev_h_ && first > 0) {
            if (!llama_set_embeddings_nextn_rows(target_, target_batch_, 1, prev_h_.data())) return false;
            const llama_pos p = llama_pos(first - 1);
            const int32_t sr = target_batch_;
            if (!eval_mtp_batch(&toks[0], &p, &sr, 1, false)) return false;
        }
        if (count > 1) {
            const size_t n_pairs = count - 1;
            std::vector<llama_pos> pos_buf;
            std::vector<int32_t> sr_buf;
            size_t off = 0;
            while (off < n_pairs) {
                const size_t chunk = std::min<size_t>(size_t(mtp_batch_), n_pairs - off);
                pos_buf.resize(chunk);
                sr_buf.resize(chunk);
                for (size_t i = 0; i < chunk; ++i) {
                    pos_buf[i] = llama_pos(first + off + i);
                    sr_buf[i] = int32_t(off + i);
                }
                if (!eval_mtp_batch(&toks[off + 1], pos_buf.data(), sr_buf.data(), int(chunk), false)) {
                    return false;
                }
                off += chunk;
            }
        }
        if (!llama_get_embeddings_nextn_rows(target_, int64_t(count - 1), 1, prev_h_.data())) return false;
        has_prev_h_ = true;
        synced_len_ = first + count;
        last_anchor_row_ = int(count - 1);
        return true;
    }

    // Propose up to `min(k_draft_, max_extra)` draft tokens starting from `anchor` at `base_pos`.
    // `anchor_row` is the row in target_->h_nextn_dev holding h(base_pos - 1).
    // Returns total count `1 + drafted` with `out_ids[0] = anchor`.
    size_t propose(
        llama_token anchor,
        size_t base_pos,
        size_t max_extra,
        std::array<int32_t, 32> & out_ids) {
        out_ids[0] = anchor;
        const size_t K = std::min<size_t>({size_t(k_draft_), max_extra, out_ids.size() - 1});
        if (!enabled_ || K == 0 || base_pos == 0 || last_anchor_row_ < 0 || synced_len_ != base_pos) return 1;

        size_t count = 1;
        int64_t prev_mtp_row = 0;
        // Step 0 (FUSED): commit any accepted tokens from previous verify + anchor in ONE single batch call!
        // Saves a full MTP forward pass + Vulkan/CPU WDDM sync on every single decode step.
        {
            const size_t n_pend = pending_toks_.size();
            const size_t n_step0 = n_pend + 1;
            prev_mtp_row = int64_t(n_pend);
            std::vector<llama_token> tok_buf(n_step0);
            std::vector<llama_pos> pos_buf(n_step0);
            std::vector<int32_t> sr_buf(n_step0);
            for (size_t i = 0; i < n_pend; ++i) {
                tok_buf[i] = pending_toks_[i];
                pos_buf[i] = llama_pos(pending_base_ + i);
                sr_buf[i] = int32_t(i);
            }
            tok_buf[n_pend] = anchor;
            pos_buf[n_pend] = llama_pos(base_pos - 1);
            sr_buf[n_pend] = int32_t(last_anchor_row_);
            pending_toks_.clear();
            if (!eval_mtp_batch(tok_buf.data(), pos_buf.data(), sr_buf.data(), int(n_step0), true)) return 1;
            const llama_token d1 = argmax_logits(llama_get_logits_ith(ctx_.get(), -1), n_vocab_);
            if (llama_vocab_is_eog(vocab_, d1)) return 1;
            out_ids[count++] = d1;
        }
        // Chained steps 1..K-1: copy 1 row (32 KB) from mtp h_nextn_dev[prev_mtp_row] -> target spare row target_batch_
        for (size_t k = 1; k < K; ++k) {
            if (!llama_get_embeddings_nextn_rows(ctx_.get(), prev_mtp_row, 1, tmp_h_.data())) break;
            if (!llama_set_embeddings_nextn_rows(target_, target_batch_, 1, tmp_h_.data())) break;
            const llama_token tok = out_ids[k];
            const llama_pos p = llama_pos(base_pos - 1 + k);
            const int32_t sr = target_batch_;
            if (!eval_mtp_batch(&tok, &p, &sr, 1, true)) break;
            prev_mtp_row = 0;
            const llama_token dk = argmax_logits(llama_get_logits_ith(ctx_.get(), -1), n_vocab_);
            if (llama_vocab_is_eog(vocab_, dk)) break;
            out_ids[count++] = dk;
        }
        return count;
    }

    // Defer KV sync of accepted tokens (base_pos..base_pos+kept-1) into the next propose() step 0!
    bool commit_after_verify(size_t base_pos, const int32_t * cand_ids, size_t kept) {
        if (!enabled_ || synced_len_ != base_pos) return true;
        llama_synchronize(ctx_.get());
        if (!llama_memory_seq_rm(mem_, 0, llama_pos(base_pos), -1)) {
            reset();
            return false;
        }
        pending_base_ = base_pos;
        pending_toks_.assign(cand_ids + 1, cand_ids + 1 + kept);
        synced_len_ = base_pos + 1 + kept;
        last_anchor_row_ = int(kept);
        return true;
    }
};

} // namespace nx
