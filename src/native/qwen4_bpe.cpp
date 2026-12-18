#include "qwen4_index.hpp"
#include "titan/tokenizer.hpp"

#include <compare>
#include <functional>
#include <queue>

namespace titan::qwen4::v1 {
namespace {
using namespace detail;

struct Node final { Id id,prev,next; };
struct Candidate final {
    Id rank,left,right,a,b,token;
    auto operator<=>(const Candidate&) const=default;
};
struct Encoder final {
    const Index& index;
    Special special;
    std::stop_token stop;
    Ids out;

    void emit(Id id) {
        require(out.size()<max_ids,E::output_limit);
        out.push_back(id);
    }
    void word(View text) {
        // Qwen4 first tries the complete pre-token. Normal dictionary
        // entries may be valid even when unreachable by merge ranks.
        if (const auto direct=index.exact(text);direct!=missing) {
            emit(direct);
            return;
        }
        const auto size=static_cast<Id>(text.size());
        std::vector<Node> nodes;
        nodes.reserve(size);
        for (Id i=0;i<size;++i) {
            nodes.push_back({index.alphabet[static_cast<unsigned char>(text[i])],
                             i==0 ? missing : i-1,i+1==size ? missing : i+1});
        }
        std::priority_queue<Candidate,std::vector<Candidate>,std::greater<>> queue;
        const auto schedule=[&](Id i) {
            if (i==missing || nodes[i].next==missing) return;
            const Id j=nodes[i].next,a=nodes[i].id,b=nodes[j].id;
            if (const auto rule=index.find(a,b)) queue.push({rule->rank,i,j,a,b,rule->token});
        };
        for (Id i=0;i<size;++i) {
            if (i%256==0) poll(stop);
            schedule(i);
        }
        while (!queue.empty()) {
            poll(stop);
            const auto c=queue.top();
            queue.pop();
            auto& a=nodes[c.left];
            auto& b=nodes[c.right];
            if (a.id!=c.a || a.next!=c.right || b.id!=c.b) continue;
            a.id=c.token;
            b.id=missing;
            a.next=b.next;
            if (a.next!=missing) nodes[a.next].prev=c.left;
            schedule(a.prev);
            schedule(c.left);
        }
        for (Id i=0;i!=missing;i=nodes[i].next) emit(nodes[i].id);
    }
    void plain(View text) {
        if (text.empty()) return;
        auto ends=boundaries(text,stop);
        if (!ends) throw ends.error();
        N start=0;
        for (N end:*ends) {
            poll(stop);
            word(text.substr(start,end-start));
            start=end;
        }
    }
    [[nodiscard]] Id marker(View rest) const noexcept {
        const auto first=static_cast<unsigned char>(rest.front());
        for (Id id:index.markers[first])
            if (rest.starts_with(index.entries[id].bytes)) return id;
        return missing;
    }
    Ids run(View text) {
        poll(stop);
        require(text.size()<=max_input,E::input_limit);
        require(tokenizer::v1::utf8_valid(text),E::invalid_utf8);
        require(special==Special::literal || special==Special::all,E::invalid_policy);
        out.reserve(text.size());
        N start=0;
        if (special==Special::all) {
            for (N i=0;i<text.size();) {
                poll(stop);
                const auto id=marker(text.substr(i));
                if (id==missing) {++i;continue;}
                plain(text.substr(start,i-start));
                emit(id);
                i+=index.entries[id].bytes.size();
                start=i;
            }
        }
        plain(text.substr(start));
        poll(stop);
        return std::move(out);
    }
};
} // namespace

Result<Ids> Vocabulary::encode(View text,Special special,std::stop_token stop) const noexcept {
    return checked<Ids>([&]{ return Encoder{*index_,special,stop,{}}.run(text); });
}
Result<std::string> Vocabulary::render(std::span<const Id> ids,bool show,std::stop_token stop) const noexcept {
    return checked<std::string>([&] {
        poll(stop);
        require(ids.size()<=max_ids,E::input_limit);
        std::string bytes;
        for (Id id:ids) {
            poll(stop);
            const auto value=piece(id,show);
            if (!value) throw value.error();
            require(value->size()<=max_output-bytes.size(),E::output_limit);
            if (!value->empty()) bytes.append(*value);
        }
        poll(stop);
        return bytes;
    });
}
} // namespace titan::qwen4::v1
