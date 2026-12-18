#pragma once
#include "nexus_next/views.hpp"
#include <unordered_map>
namespace nexus::next::v1 {
struct HashViews final {
    static constexpr int version=1;
    using Table=std::unordered_map<Count,view_detail::Link>;
    static void remove(Table& table,Count key) noexcept { table.erase(key); }
};
static_assert(ViewIndexV1<HashViews>);
}
