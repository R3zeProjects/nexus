#include "completion_detail.hpp"
#include "answers.hpp"

#include <new>
#include <utility>

namespace titan::completion::v1 {
static_assert(cpu::max_context==tok::max_context);
namespace {
class Pieces final : public cpu::TokenSinkV1 {
    const tok::Vocabulary& vocab_;
    ByteSinkV1* target_;
public:
    std::optional<tok::Error> failure{};
    Pieces(const tok::Vocabulary& vocab,ByteSinkV1* sink) noexcept : vocab_(vocab),target_(sink) {}
    bool write(Token id) noexcept override {
        auto part=vocab_.piece(static_cast<tok::Id>(id));
        if (!part) {
            failure=part.error();
            return false;
        }
        return part->empty() || (target_ && target_->append(*part));
    }
};
} // namespace

std::expected<void,tok::Error> validate_input(View prompt) noexcept {
    if (prompt.size()>tok::max_input) return std::unexpected(tok::Error::input_limit);
    if (prompt.empty() || prompt.find('\0')!=View::npos) return std::unexpected(tok::Error::invalid_prompt);
    if (!tok::utf8_valid(prompt)) return std::unexpected(tok::Error::invalid_utf8);
    return {};
}

std::expected<void,Failure> detail::check(View prompt,Token steps,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(Error::cancelled);
    if (!steps || steps>cpu::max_steps) return std::unexpected(Error::invalid_request);
    auto checked=validate_input(prompt);
    if (!checked) return std::unexpected(checked.error());
    return {};
}

Result generate(const cpu::wt::Store& store,View prompt,Token steps,Options opts,std::stop_token stop) noexcept {
    const auto checked=detail::check(prompt,steps,stop);
    if (!checked) return std::unexpected(checked.error());
    if (!store.catalog()) return std::unexpected(Error::store_closed);
    auto owner=tok::load(*store.catalog(),stop);
    if (!owner) return std::unexpected(owner.error());
    return detail::complete({store,**owner,opts},prompt,steps,stop);
}

Result detail::complete(Binding binding,View prompt,Token steps,std::stop_token stop) noexcept {
    const auto& [store,vocab,opts,sink,rows,recovery,answers]=binding;
    const auto room=static_cast<tok::Id>(cpu::max_context-steps);
    auto encoded=vocab.prompt(prompt,room,opts.policy,stop);
    if (!encoded) return std::unexpected(encoded.error());

    try {
        std::vector<Token> input(encoded->size());
        for (Count j=0;j<input.size();++j) input[j]=static_cast<Token>((*encoded)[j]);
        if (answers) {
            // Entries are admitted only after successful generation by this
            // immutable owner: equal IDs and limit imply equal context fit.
            if (auto hit=answers->get(input,steps)) {
                if (!cpu::num::environment_ok())
                    return std::unexpected(cpu::Failure{cpu::Error::numeric,{cpu::num::Error::floating_environment}});
                const auto valid=store.verify(stop);
                if (!valid) {
                    if (valid.error().code==cpu::wt::Error::cancelled)
                        return std::unexpected(Error::cancelled);
                    return std::unexpected(cpu::Failure{cpu::Error::numeric,
                        {cpu::num::Error::storage,valid.error()}});
                }
                return std::move(*hit);
            }
        }
        Pieces pieces(vocab,sink);
        const cpu::Options policy{opts.bytes,opts.reduce,static_cast<Token>(vocab.eos()),sink ? &pieces : nullptr};
        auto result=rows ? cpu::detail::resume({store,*rows,recovery},input,steps,policy,stop)
                         : cpu::run(store,input,steps,policy,stop);
        if (pieces.failure) return std::unexpected(*pieces.failure);
        if (!result) return std::unexpected(result.error());
        // The validated vocabulary size is bounded by 262144, well inside int32.
        tok::Ids generated(result->ids.size());
        for (Count j=0;j<generated.size();++j) generated[j]=static_cast<tok::Id>(result->ids[j]);
        auto output=vocab.render(generated,false,stop);
        if (!output) return std::unexpected(output.error());
        if (!tok::utf8_valid(*output)) return std::unexpected(Error::invalid_output_utf8);
        if (stop.stop_requested()) return std::unexpected(Error::cancelled);
        Reply reply{std::move(*output),std::move(result->ids),input.size(),result->kv_bytes,
                    result->workspace_bound_bytes,result->stopped,result->reused_tokens,
                    result->forwarded_tokens,result->checkpoints};
        if (answers) reply.answer_state=answers->put(input,steps,reply);
        return reply;
    } catch (const std::bad_alloc&) { return std::unexpected(Error::allocation_failed); }
      catch (...) { return std::unexpected(Error::internal_error); }
}

View reason(const Failure& failure) noexcept {
    if (const auto* why=std::get_if<tok::Error>(&failure)) return tok::reason(*why);
    if (const auto* why=std::get_if<cpu::Failure>(&failure)) return cpu::reason(*why);
    if (const auto* why=std::get_if<titan::chat::v1::Error>(&failure)) return titan::chat::v1::reason(*why);
    switch (std::get<Error>(failure)) {
    case Error::cancelled: return "cancelled";
    case Error::store_closed: return "store_closed";
    case Error::invalid_request: return "invalid_request";
    case Error::invalid_output_utf8: return "invalid_output_utf8";
    case Error::allocation_failed: return "allocation_failed";
    case Error::internal_error: return "internal_error";
    case Error::busy: return "busy";
    case Error::model_retired: return "model_retired";
    }
    return "internal_error";
}
} // namespace titan::completion::v1
