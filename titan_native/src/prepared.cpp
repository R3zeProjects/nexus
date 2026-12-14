#include "titan/prepared.hpp"
#include "completion_detail.hpp"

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

Snapshot Prepared::snapshot() const noexcept {
    return {phase_.load(std::memory_order_acquire),static_cast<Count>(vocabulary_->size()),
            std::min<Count>(store_.catalog()->profile().context,cpu::max_context),store_.stats()};
}

Result Prepared::answer(View text,Token steps,std::stop_token stop) noexcept {
    return respond(text,steps,nullptr,stop);
}

Result Prepared::stream(View text,Token steps,ByteSinkV1& sink,std::stop_token stop) noexcept {
    return respond(text,steps,&sink,stop);
}

Result Prepared::respond(View text,Token steps,ByteSinkV1* sink,std::stop_token stop) noexcept {
    auto before=Phase::idle;
    if (!phase_.compare_exchange_strong(before,Phase::running,std::memory_order_acquire))
        return std::unexpected(before==Phase::retired ? E::model_retired : E::busy);
    const auto valid=detail::check(text,steps,stop);
    Result answer=valid ? detail::complete({store_,*vocabulary_,options_,sink},text,steps,stop)
                        : Result(std::unexpected(valid.error()));
    if (!released(store_)) answer=std::unexpected(E::internal_error);
    const bool retire=!answer && terminal(answer.error());
    phase_.store(retire ? Phase::retired : Phase::idle,std::memory_order_release);
    return answer;
}
} // namespace titan::completion::v1
