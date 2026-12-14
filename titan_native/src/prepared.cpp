#include "titan/prepared.hpp"
#include "completion_detail.hpp"
#include "answers.hpp"
#include "delta.hpp"

#include <algorithm>
#include <array>
#include <new>
#include <utility>

namespace titan::completion::v1 {
namespace {
using E=Error;
bool released(const cpu::wt::Store& store) noexcept {
    const auto s=store.stats();
    return !s.live && !s.slots && s.peak<=store.capacity();
}
bool terminal(const Failure& failure) noexcept {
    if (const auto* f=std::get_if<cpu::Failure>(&failure)) {
        if (f->code==cpu::Error::numeric && f->detail.code==cpu::num::Error::storage &&
            f->detail.storage.code==cpu::wt::Error::source) return true;
    }
    return reason(failure)=="internal_error";
}
} // namespace

Prepared::Prepared(cpu::wt::Store store,tok::Owner vocab,Options options) noexcept
    : store_(std::move(store)),vocabulary_(std::move(vocab)),options_(options) {}
Prepared::~Prepared()=default;
Prepared::Memory::~Memory()=default;
void Prepared::Memory::clear() noexcept {
    drop_positions();
    if (answers) answers->clear();
}
void Prepared::Memory::drop_positions() noexcept {
    if (prefix) prefix->discard();
    if (journal) journal->clear();
    if (delta) delta->clear();
}

Open prepare(cpu::wt::Store store,Options options,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    if (!store.catalog()) return std::unexpected(E::store_closed);
    using Buffer=tok::nx::TextBuffer;
    if (options.policy!=Buffer::estimate && options.policy!=Buffer::small)
        return std::unexpected(tok::Error::invalid_policy);
    auto vocab=tok::load(*store.catalog(),stop);
    if (!vocab) return std::unexpected(vocab.error());
    const std::array<Token,1> input{static_cast<Token>((*vocab)->bos())};
    const cpu::Options probe{options.bytes,options.reduce,{}};
    {
        auto checked=cpu::run(store,input,1,probe,stop);
        if (!checked) return std::unexpected(checked.error());
        if (checked->ids.size()!=1 || checked->stopped ||
            checked->logits.size()!=static_cast<Count>((*vocab)->size()) || !released(store))
            return std::unexpected(E::internal_error);
    }
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    try {
        return Owner(new Prepared(std::move(store),std::move(*vocab),options));
    } catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

Open prepare_prefix(cpu::wt::Store store,PrefixMode mode,Options options,std::stop_token stop) noexcept {
    namespace kv=cpu::detail;
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    if ((mode!=PrefixMode::linear && mode!=PrefixMode::blocked) ||
        !options.bytes || options.bytes>cpu::max_budget)
        return std::unexpected(cpu::Failure{cpu::Error::invalid_limits});
    if (options.bytes<=sizeof(kv::Prefix))
        return std::unexpected(cpu::Failure{cpu::Error::budget_exhausted});
    auto reduced=options;
    reduced.bytes-=sizeof(kv::Prefix);
    auto prepared=prepare(std::move(store),reduced,stop);
    if (!prepared) return prepared;
    try {
        const kv::Policy policy{mode==PrefixMode::linear ? kv::linear : kv::blocked};
        (*prepared)->memory_.prefix=std::make_unique<kv::Prefix>(policy);
        (*prepared)->options_=options;
        if (stop.stop_requested()) return std::unexpected(E::cancelled);
        return prepared;
    } catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

Open prepare_checkpoints(cpu::wt::Store store,PrefixMode mode,cpu::Checkpoints config,
                         Options options,std::stop_token stop) noexcept {
    namespace kv=cpu::detail;
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    if (!config.bytes || config.bytes>cpu::max_budget || !config.slots || config.slots>64 ||
        !config.stride || config.stride>262144)
        return std::unexpected(cpu::Failure{cpu::Error::invalid_limits});
    if (config.bytes<sizeof(kv::Journal))
        return std::unexpected(cpu::Failure{cpu::Error::budget_exhausted});
    auto prepared=prepare_prefix(std::move(store),mode,options,stop);
    if (!prepared) return prepared;
    try {
        const kv::ArchivePolicy policy{mode==PrefixMode::linear ? kv::oldest_leaf : kv::scan_leaf};
        (*prepared)->memory_.journal=std::make_unique<kv::Journal>(config,policy);
        if (stop.stop_requested()) return std::unexpected(E::cancelled);
        return prepared;
    } catch (cpu::Failure f) { return std::unexpected(f); }
      catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

Open prepare_delta(cpu::wt::Store store,PrefixMode mode,cpu::Checkpoints config,
                   Options options,std::stop_token stop) noexcept {
    namespace kv=cpu::detail;
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    if (!config.bytes || config.bytes>cpu::max_budget || !config.slots || config.slots>64 ||
        !config.stride || config.stride>262144)
        return std::unexpected(cpu::Failure{cpu::Error::invalid_limits});
    if (config.bytes<sizeof(kv::Delta))
        return std::unexpected(cpu::Failure{cpu::Error::budget_exhausted});
    auto prepared=prepare_prefix(std::move(store),mode,options,stop);
    if (!prepared) return prepared;
    try {
        const kv::ArchivePolicy policy{mode==PrefixMode::linear ? kv::oldest_leaf : kv::scan_leaf};
        (*prepared)->memory_.delta=std::make_unique<kv::Delta>(config,policy);
        if (stop.stop_requested()) return std::unexpected(E::cancelled);
        return prepared;
    } catch (cpu::Failure f) { return std::unexpected(f); }
      catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

Open prepare_answers(cpu::wt::Store store,PrefixMode mode,AnswerOptions config,
                     Options options,std::stop_token stop) noexcept {
    if (stop.stop_requested()) return std::unexpected(E::cancelled);
    try {
        const detail::AnswerPolicy policy{mode==PrefixMode::linear ? detail::compare_block : detail::compare_ids};
        auto answers=std::make_unique<detail::Answers>(config,policy);
        auto prepared=config.delta
            ? prepare_delta(std::move(store),mode,*config.journal,options,stop)
            : config.journal ? prepare_checkpoints(std::move(store),mode,*config.journal,options,stop)
                             : prepare_prefix(std::move(store),mode,options,stop);
        if (!prepared) return prepared;
        (*prepared)->memory_.answers=std::move(answers);
        return prepared;
    } catch (cpu::Failure f) { return std::unexpected(f); }
      catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

std::expected<cpu::Verification,Failure> Prepared::audit_snapshots(std::stop_token stop) noexcept {
    if (!memory_.delta) return std::unexpected(E::invalid_request);
    auto before=Phase::idle;
    if (!phase_.compare_exchange_strong(before,Phase::running,std::memory_order_acquire))
        return std::unexpected(before==Phase::retired ? E::model_retired : E::busy);
    std::expected<cpu::Verification,Failure> result;
    try { result=memory_.delta->audit(stop); }
    catch (cpu::Failure f) { result=std::unexpected(f); }
    catch (...) { result=std::unexpected(E::internal_error); }
    if (!result) memory_.clear();
    const bool retire=!result && terminal(result.error());
    phase_.store(retire ? Phase::retired : Phase::idle,std::memory_order_release);
    return result;
}

std::expected<void,Failure> Prepared::forget() noexcept {
    auto before=Phase::idle;
    if (!phase_.compare_exchange_strong(before,Phase::running,std::memory_order_acquire))
        return std::unexpected(before==Phase::retired ? E::model_retired : E::busy);
    memory_.clear();
    phase_.store(Phase::idle,std::memory_order_release);
    return {};
}

Snapshot Prepared::snapshot() const noexcept {
    PrefixState state;
    if (memory_.prefix) {
        const auto retained=memory_.prefix->retained();
        state={retained.tokens,retained.bytes,sizeof(cpu::detail::Prefix),options_.bytes};
    }
    return {phase_.load(std::memory_order_acquire),static_cast<Count>(vocabulary_->size()),
            std::min<Count>(store_.catalog()->profile().context,cpu::max_context),store_.stats(),state,
            memory_.delta ? memory_.delta->retained() :
                memory_.journal ? memory_.journal->retained() : cpu::CheckpointState{},
            memory_.delta ? sizeof(cpu::detail::Delta) :
                memory_.journal ? sizeof(cpu::detail::Journal) : Count{0},
            memory_.answers ? memory_.answers->retained() : AnswerState{},
            memory_.answers ? sizeof(detail::Answers) : Count{0}};
}

Result Prepared::answer(View text,Token steps,std::stop_token stop) noexcept {
    return respond({text},steps,{},stop);
}

Result Prepared::stream(View text,Token steps,ByteSinkV1& sink,std::stop_token stop) noexcept {
    return respond({text},steps,{&sink},stop);
}

Result Prepared::continue_from(View text,Token steps,Continuation how,std::stop_token stop) noexcept {
    if (!memory_.journal && !memory_.delta && !memory_.answers) return std::unexpected(E::invalid_request);
    return respond({text},steps,how,stop);
}

titan::chat::v1::Plan Prepared::chat_profile() const noexcept {
    namespace chat=titan::chat::v1;
    const auto how=options_.policy==tok::nx::TextBuffer::small ? chat::Lookup::scan : chat::Lookup::ordered;
    return chat::inspect(*store_.catalog(),how);
}

Result Prepared::turn(Turn input,Token steps,Continuation how,std::stop_token stop) noexcept {
    return respond(input,steps,how,stop);
}

Result Prepared::respond(Turn input,Token steps,Continuation how,std::stop_token stop) noexcept {
    namespace chat=titan::chat::v1;
    auto before=Phase::idle;
    if (!phase_.compare_exchange_strong(before,Phase::running,std::memory_order_acquire))
        return std::unexpected(before==Phase::retired ? E::model_retired : E::busy);
    auto text=input.prompt;
    auto valid=detail::check(text,steps,stop);
    chat::Formatted formatted;
    if (valid) {
        if (input.reasoning_effort) valid=std::unexpected(chat::Error::reasoning_effort_requires_qwen4_chat);
        else if (input.chat) {
            formatted=chat::render(chat_profile(),text,input.system.value_or(View{}),stop);
            if (formatted) text=*formatted;
            else valid=std::unexpected(formatted.error());
        } else if (input.system) valid=std::unexpected(chat::Error::system_requires_chat);
    }
    auto* cache=memory_.answers.get();
    if (valid && ((!cache && !how.space.empty()) || (cache && !detail::Answers::valid_space(how.space)) ||
                  (how.restore_only && !memory_.journal && !memory_.delta)))
        valid=std::unexpected(E::invalid_request);
    if (valid && cache && cache->activate(how.space)) memory_.drop_positions();
    if (!how.reuse) memory_.drop_positions();
    const cpu::detail::Recovery recovery{how.reuse ? memory_.journal.get() : nullptr,
                                          how.reuse && how.restore_only,
                                          how.reuse ? memory_.delta.get() : nullptr};
    const detail::Binding binding{store_,*vocabulary_,options_,how.sink,memory_.prefix.get(),recovery,
                                  how.reuse && how.cache ? cache : nullptr};
    Result answer=valid ? detail::complete(binding,text,steps,stop)
                        : Result(std::unexpected(valid.error()));
    if (!released(store_)) answer=std::unexpected(E::internal_error);
    if (answer && cache && stop.stop_requested()) answer=std::unexpected(E::cancelled);
    if (answer && how.reuse) {
        if (memory_.prefix) memory_.prefix->publish();
        if (memory_.journal) memory_.journal->publish();
        if (memory_.delta) memory_.delta->publish();
        if (cache) cache->publish();
    } else if (answer) memory_.drop_positions();
    else memory_.clear();
    const bool retire=!answer && terminal(answer.error());
    phase_.store(retire ? Phase::retired : Phase::idle,std::memory_order_release);
    return answer;
}
} // namespace titan::completion::v1
