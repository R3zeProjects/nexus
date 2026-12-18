#pragma once

#include <atomic>
#include <concepts>
#include <cstdint>
#include <expected>
#include <string_view>

namespace nexus::next::v1::session {
enum class Kind : std::uint8_t {absent, text, other};
struct Name final {Kind kind{Kind::absent}; std::string_view value{};};
enum class Operation : std::uint8_t {generate, audit, status, reset, invalid, unknown};
enum class Phase : std::uint8_t {idle, active, recovering, retired};
enum class Result : std::uint8_t {success, rejected, busy, retired};
struct InvalidFields final {};

using Lookup=Operation (*)(Name) noexcept;
template<class T>
concept RouteV1=requires {
    requires T::version==1;
    requires std::same_as<decltype(&T::find),Lookup>;
};
struct Scan final {
    static constexpr int version=1;
    [[nodiscard]] static Operation find(Name) noexcept;
};
struct ByLength final {
    static constexpr int version=1;
    [[nodiscard]] static Operation find(Name) noexcept;
};

enum class Form : std::uint8_t {absent, automatic, integer, invalid};
struct Override final {
    Form form{Form::absent};
    std::uint64_t magnitude{};
    bool negative{};
};
[[nodiscard]] std::expected<int,std::string_view>
select_flow(int configured,bool strict,Override requested) noexcept;

/// Единственный синхронный владелец, без переносимых наружу ссылок на исключения.
struct PortV1 {
    static constexpr int version=1;
    virtual void synchronize()=0;
    virtual void disarm()=0;
    virtual void drop_slots()=0;
    virtual void clear_policy()=0;
    virtual void clear_history()=0;
    virtual void run(Operation)=0;
    virtual void observe()=0;
    virtual void reject(std::string_view reason)=0;
protected:
    ~PortV1()=default;
};

/// При сбое восстановления остаётся retired. Возврат только через создание нового контекста.
class Coordinator final {
    std::atomic<Phase> phase_{Phase::idle};
    [[nodiscard]] Result dispatch(Operation,PortV1&);
public:
    static constexpr int version=1;
    Coordinator() noexcept=default;
    ~Coordinator()=default;
    Coordinator(const Coordinator&)=delete;
    Coordinator& operator=(const Coordinator&)=delete;
    Coordinator(Coordinator&&)=delete;
    Coordinator& operator=(Coordinator&&)=delete;
    [[nodiscard]] Phase phase() const noexcept {return phase_.load();}
    template<RouteV1 Rule>
    [[nodiscard]] Result process(Name op,PortV1& port) {return dispatch(Rule::find(op),port);}
};
} // namespace nexus::next::v1::session
