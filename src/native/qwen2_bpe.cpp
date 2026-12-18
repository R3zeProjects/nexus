#include "qwen2_index.hpp"
#include "titan/tokenizer.hpp"

#include <compare>
#include <functional>
#include <queue>
#include <set>

namespace titan::qwen2::v1 {
namespace {
using namespace detail;
struct Node {
    Id id,prev,next;
};
// A stable left ordinal breaks ties. Store both original IDs: a surviving
// left or right position can represent a different piece by the time we pop.
struct Candidate {
    Id rank,left,right,a,b,token;
    auto operator<=>(const Candidate&) const=default;
};
struct Heap {
    std::priority_queue<Candidate,std::vector<Candidate>,std::greater<>> q;
    void push(Candidate c) { q.push(c); }
    bool empty() const noexcept { return q.empty(); }
    Candidate take() { auto c=q.top();q.pop();return c; }
};
struct Ordered {
    std::multiset<Candidate> q;
    void push(Candidate c) { q.insert(c); }
    bool empty() const noexcept { return q.empty(); }
    Candidate take() { auto c=*q.begin();q.erase(q.begin());return c; }
};
struct Encoder final {
    const Index& index;
    Policy policy;
    std::stop_token stop;
    Ids out;

    void emit(Id id) {
        require(out.size()<max_ids,E::output_limit);
        out.push_back(id);
    }
    template<class Queue> void word(View text) {
        if (text.size()==1) {
            emit(index.alphabet[static_cast<unsigned char>(text.front())]);
            return;
        }
        static_assert(max_input<missing);
        const auto size=static_cast<Id>(text.size());
        std::vector<Node> nodes;
        nodes.reserve(size);
        for (Id i=0;i<size;++i) {
            nodes.push_back({index.alphabet[static_cast<unsigned char>(text[i])],
                             i==0 ? missing : i-1,i+1==size ? missing : i+1});
        }
        Queue q;
        const auto schedule=[&](Id i) {
            if (i==missing || nodes[i].next==missing) return;
            const Id j=nodes[i].next,a=nodes[i].id,b=nodes[j].id;
            if (const auto rule=index.find(a,b)) q.push({rule->rank,i,j,a,b,rule->token});
        };
        for (Id i=0;i<size;++i) {
            if (i%256==0) poll(stop);
            schedule(i);
        }
        while (!q.empty()) {
            poll(stop);
            const auto c=q.take();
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
        const auto ends=boundaries(text,stop);
        if (!ends) throw ends.error();
        N start=0;
        for (auto end:*ends) {
            poll(stop);
            const auto span=text.substr(start,end-start);
            if (policy.method==Method::heap) word<Heap>(span);
            else word<Ordered>(span);
            start=end;
        }
    }
    Id marker(View rest) const noexcept {
        const auto first=static_cast<unsigned char>(rest.front());
        for (Id id:index.markers[first]) {
            const auto& entry=index.entries[id];
            if (entry.role==Role::control && policy.special!=Special::all) continue;
            if (rest.starts_with(entry.bytes)) return id;
        }
        return missing;
    }
    Ids run(View text) {
        poll(stop);
        require(text.size()<=max_input,E::input_limit);
        require(tokenizer::v1::utf8_valid(text),E::invalid_utf8);
        require(policy.special<=Special::all && policy.method<=Method::ordered,E::invalid_policy);
        out.reserve(text.size());
        N start=0;
        if (policy.special!=Special::literal) {
            for (N i=0;i<text.size();) {
                poll(stop);
                const auto id=marker(text.substr(i));
                if (id==missing) { ++i;continue; }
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
Result<Ids> Vocabulary::encode(View text,Policy policy,std::stop_token stop) const noexcept {
    return checked<Ids>([&]{ return Encoder{*index_,policy,stop,{}}.run(text); });
}
Result<std::string> Vocabulary::render(std::span<const Id> ids,bool show,std::stop_token stop) const noexcept {
    return checked<std::string>([&] {
        poll(stop);
        require(ids.size()<=max_ids,E::input_limit);
        std::string text;
        for (Id id:ids) {
            poll(stop);
            const auto bytes=piece(id,show);
            if (!bytes) throw bytes.error();
            require(bytes->size()<=max_output-text.size(),E::output_limit);
            text.append(*bytes);
        }
        return text;
    });
}
} // namespace titan::qwen2::v1
