#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <streambuf>
#include <string>
#include <string_view>

namespace nexus::next::v1::wire {
inline constexpr std::size_t max_line = 1U << 20;
enum class Frame : std::uint8_t {end, line, oversized};
enum class Reject : std::uint8_t {line_too_large, invalid_json, invalid_id};
enum class Id : std::uint8_t {missing, text, integer, unsigned_integer, invalid};
struct Envelope final {
    bool object{};
    Id id{};
    bool quit{};
};

/// Ошибка доставки не является ошибкой вычисления. Не должна стать командой повтора.
enum class Closed : std::uint8_t {input, output, malformed_output};
[[nodiscard]] std::string_view message(Reject) noexcept;
/// Ровно одна попытка. При отказе невозможно гарантировать, что не ушла часть кадра.
void publish(std::streambuf& target,std::string_view serialized);

using Read = Frame (*)(std::streambuf&,std::string&);
template<class T>
concept ReaderV1 = requires {
    requires T::version==1;
    requires std::same_as<decltype(&T::next),Read>;
};
struct Direct final {
    static constexpr int version=1;
    [[nodiscard]] static Frame next(std::streambuf&,std::string&);
};
struct Staged final {
    static constexpr int version=1;
    [[nodiscard]] static Frame next(std::streambuf&,std::string&);
};

class Parts;
/// Синхронно и по одному запросу; id хранится в разобранном объекте до завершения.
struct PortV1 {
    static constexpr int version=1;
    [[nodiscard]] virtual Envelope decode(std::string_view)=0;
    virtual void reject(Reject)=0;
    virtual void execute(Parts&)=0;
    virtual void delta(std::span<const std::uint8_t>)=0;
    virtual void terminal()=0;
protected:
    ~PortV1()=default;
};
namespace detail {
void drive(std::streambuf&,PortV1&,Read);
}

/// Только на время execute(). Внешний цикл единолично завершает ответ.
class Parts final {
    friend void detail::drive(std::streambuf&,PortV1&,Read);
    PortV1& port_;
    bool alive_{true};
    explicit Parts(PortV1& port) noexcept:port_(port) {}
    void finish();
public:
    ~Parts()=default;
    Parts(const Parts&)=delete;
    Parts& operator=(const Parts&)=delete;
    Parts(Parts&&)=delete;
    Parts& operator=(Parts&&)=delete;
    void append(bool stream, std::string_view bytes);
};

template<ReaderV1 Reader>
void serve(std::streambuf& source,PortV1& port) {detail::drive(source,port,&Reader::next);}
} // namespace nexus::next::v1::wire
