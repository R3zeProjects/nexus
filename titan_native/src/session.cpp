#include "nexus_next/session.hpp"
#include "nexus_next/flow.hpp"
#include <array>
#include <exception>
#include <new>
#include <utility>

namespace nexus::next::v1::session {
namespace {
constexpr std::array<std::pair<std::string_view,Operation>,4> routes{{
    {"generate",Operation::generate},{"status",Operation::status},
    {"reset",Operation::reset},{"audit_snapshots",Operation::audit}
}};

/// Охрана при выходе по нестандартному исключению, отказе восстановления или потере канала.
struct Lifetime final {
    std::atomic<Phase>& state;
    Phase after{Phase::retired};
    ~Lifetime() {state.store(after,std::memory_order_release);}
    Result done(Result result) noexcept {after=Phase::idle;return result;}
};
}

Operation Scan::find(Name name) noexcept {
    if (name.kind==Kind::absent) return Operation::generate;
    if (name.kind!=Kind::text) return Operation::invalid;
    for (const auto& [key,op]:routes) if (key==name.value) return op;
    return Operation::unknown;
}
Operation ByLength::find(Name name) noexcept {
    if (name.kind==Kind::absent) return Operation::generate;
    if (name.kind!=Kind::text) return Operation::invalid;
    switch (name.value.size()) {
    case 5: if (name.value=="reset") return Operation::reset; break;
    case 6: if (name.value=="status") return Operation::status; break;
    case 8: if (name.value=="generate") return Operation::generate; break;
    case 15: if (name.value=="audit_snapshots") return Operation::audit; break;
    default:break;
    }
    return Operation::unknown;
}

std::expected<int,std::string_view> select_flow(int configured,bool strict,Override requested) noexcept {
    if (requested.form==Form::absent) {
        if (configured>=flow::automatic && configured<=static_cast<int>(flow::capacity_limit)) return configured;
        return std::unexpected("invalid_flow_policy");
    }
    if (!strict) return std::unexpected("flow_requires_strict_cpu");
    if (requested.form==Form::automatic) return flow::automatic;
    if (requested.form==Form::integer && !requested.negative && requested.magnitude<=flow::capacity_limit)
        return static_cast<int>(requested.magnitude);
    return std::unexpected("invalid_flow_policy");
}

Result Coordinator::dispatch(Operation op,PortV1& port) {
    auto before=Phase::idle;
    if (!phase_.compare_exchange_strong(before,Phase::active,std::memory_order_acquire))
        return before==Phase::retired ? Result::retired : Result::busy;
    Lifetime lifetime{phase_};
    const bool reset=op==Operation::reset;
    const bool synced=reset || op==Operation::status;
    // Отказ самого барьера или освобождения не исправляется новым вызовом той же операции.
    if (synced) port.synchronize();
    if (reset) {
        port.drop_slots();
        port.clear_policy();
        port.clear_history();
    }
    auto recover=[&](std::string_view reason) {
        phase_.store(Phase::recovering);
        if (!synced) port.synchronize();
        port.disarm();
        if (!reset) {
            port.drop_slots();
            port.clear_history();
        }
        port.reject(reason);
        return lifetime.done(Result::rejected);
    };
    switch (op) {
    case Operation::generate: case Operation::audit: case Operation::status: case Operation::reset: break;
    case Operation::invalid: return recover("invalid_json_fields");
    default: return recover("unknown_operation");
    }
    try {
        port.run(op);
        port.observe();
        return lifetime.done(Result::success);
    } catch (const std::bad_alloc&) {
        return recover("allocation_failed");
    } catch (InvalidFields) {
        return recover("invalid_json_fields");
    } catch (const std::exception& e) {
        return recover(e.what());
    }
    // Неизвестный отказ, включая потерю транспорта, не преобразовывается во второй ответ.
}
} // namespace nexus::next::v1::session
