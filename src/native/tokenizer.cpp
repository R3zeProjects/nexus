#include "tokenizer_detail.hpp"

#include <algorithm>
#include <new>
#include <queue>
#include <stdexcept>
#include <utility>

namespace titan::tokenizer::v1 {
namespace {
using namespace detail;
using E=Error;
constexpr N end=View::npos;

Id ordinary(const Index& index,View key) {
    if (key.size()>256) return -1;
    const auto found=index.names.find(key);
    if (found==index.names.end()) return -1;
    const Id id=found->second;
    return index.entries[static_cast<N>(id)].type==Type::normal ? id : -1;
}

struct Segment final {
    N start,after,prev,next;
    bool live=true;
};
struct Pair final {
    float score;
    N left,right,after;
    bool operator<(const Pair& other) const noexcept {
        return score!=other.score ? score<other.score : left>other.left;
    }
};

/// Segment starts are stable offsets into one immutable, normalized fragment.
class Merges final {
    const Index& index_;
    std::string data_;
    std::vector<Segment> spans_;
    std::priority_queue<Pair> pairs_;

    void propose(N left) {
        if (left==end) return;
        const auto& a=spans_[left];
        if (a.next==end) return;
        const auto& b=spans_[a.next];
        const auto id=ordinary(index_,View(data_).substr(a.start,b.after-a.start));
        if (id>=0) pairs_.push({index_.entries[static_cast<N>(id)].score,left,a.next,b.after});
    }
    void merge(Pair next) {
        auto& a=spans_[next.left];
        auto& b=spans_[next.right];
        // A neighbor may already have expanded or disappeared since insertion.
        if (!a.live || !b.live || a.next!=next.right || b.after!=next.after) return;
        a.after=b.after;
        a.next=b.next;
        b.live=false;
        if (a.next!=end) spans_[a.next].prev=next.left;
        propose(a.prev);
        propose(next.left);
    }
    void append(View bytes,Ids& out) const {
        const Id id=ordinary(index_,bytes);
        if (id>=0) out.push_back(id);
        else for (char c:bytes) out.push_back(index_.bytes[static_cast<unsigned char>(c)]);
        require(out.size()<=max_ids,E::output_limit);
    }
public:
    explicit Merges(const Index& index) : index_(index) {}
    void emit(View raw,Ids& out,std::stop_token stop) {
        if (raw.empty()) return;
        checkpoint(stop);
        if (index_.add.prefix) data_.append(marker);
        for (char c:raw) {
            if (c==' ') data_.append(marker);
            else data_.push_back(c);
        }
        for (N pos=0;pos<data_.size();) {
            const N after=pos+length(data_[pos]);
            const N i=spans_.size();
            spans_.push_back({pos,after,i ? i-1 : end,after<data_.size() ? i+1 : end});
            pos=after;
        }
        for (N i=0;i<spans_.size();++i) {
            if (i%256==0) checkpoint(stop);
            propose(i);
        }
        N steps=0;
        while (!pairs_.empty()) {
            if ((steps++%256)==0) checkpoint(stop);
            const auto pair=pairs_.top();
            pairs_.pop();
            merge(pair);
        }
        for (N i=0;i!=end;i=spans_[i].next) {
            if ((steps++%256)==0) checkpoint(stop);
            const auto& s=spans_[i];
            append(View(data_).substr(s.start,s.after-s.start),out);
        }
    }
};

void validate(View input) {
    require(input.size()<=max_input,E::input_limit);
    require(input.find('\0')==View::npos,E::invalid_prompt);
    require(utf8_valid(input),E::invalid_utf8);
}
Ids split(const Index& index,View input,Flags flags,std::stop_token stop) {
    checkpoint(stop);
    validate(input);
    Ids result;
    const auto ctl=index.control;
    if (flags.add_special && index.add.bos) result.push_back(ctl.bos);
    N start=0;
    if (flags.parse_special) {
        for (N pos=0;pos<input.size();) {
            if (!(pos%256)) checkpoint(stop);
            if (input[pos]!='<') { ++pos; continue; }
            const auto tail=input.substr(pos);
            const Id id=tail.starts_with("<s>") ? ctl.bos :
                        tail.starts_with("</s>") ? ctl.eos :
                        tail.starts_with("<unk>") ? ctl.unknown : -1;
            if (id<0) { ++pos; continue; }
            Merges(index).emit(input.substr(start,pos-start),result,stop);
            result.push_back(id);
            pos+=index.entries[static_cast<N>(id)].name.size();
            start=pos;
        }
    }
    Merges(index).emit(input.substr(start),result,stop);
    if (flags.add_special && index.add.eos) result.push_back(ctl.eos);
    require(result.size()<=max_ids,E::output_limit);
    checkpoint(stop);
    return result;
}

class Adapter final : public nx::VocabularyV1 {
    const Vocabulary& vocabulary_;
    std::stop_token stop_;
    template<class Buffer,class T> static Id copy(const Buffer& data,std::span<T> out) {
        // Both lengths were bounded by the vocabulary before narrowing.
        const Id n=static_cast<Id>(data.size());
        if (out.size()<data.size()) return -n;
        std::copy(data.begin(),data.end(),out.begin());
        return n;
    }
public:
    Adapter(const Vocabulary& vocab,std::stop_token stop) : vocabulary_(vocab),stop_(stop) {}
    Id size() const override {return vocabulary_.size();}
    std::optional<nx::TextTemplate> chat_template() const override { return std::nullopt; }
    Id format(const nx::TextTemplate&,View,View,std::span<char>) const override { return -1; }
    Id tokenize(View text,Flags flags,std::span<Id> out) const override {
        auto ids=vocabulary_.encode(text,flags,stop_);
        if (!ids) throw ids.error();
        return copy(*ids,out);
    }
    Id piece(Id id,std::span<char> out) const override {
        auto bytes=vocabulary_.piece(id);
        if (!bytes) throw bytes.error();
        return copy(*bytes,out);
    }
};
} // namespace

Result<Ids> Vocabulary::encode(View input,Flags flags,std::stop_token stop) const noexcept {
    try { return split(*index_,input,flags,stop); }
    catch (Error e) { return std::unexpected(e); }
    catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
    catch (...) { return std::unexpected(E::internal_error); }
}

Result<Ids> Vocabulary::prompt(View input,Id room,nx::TextBuffer policy,std::stop_token stop) const noexcept {
    try {
        checkpoint(stop);
        require(!input.empty(),E::invalid_prompt);
        validate(input);
        require(room>0 && room<=static_cast<Id>(max_context),E::context_exceeded);
        require(policy==nx::TextBuffer::estimate || policy==nx::TextBuffer::small,E::invalid_policy);
        const Adapter codec(*this,stop);
        const nx::TextV1 session(codec,policy);
        auto ids=session.encode(nx::TextRequest{input,false},room);
        checkpoint(stop);
        return ids;
    } catch (Error e) { return std::unexpected(e); }
      catch (const std::invalid_argument&) { return std::unexpected(E::context_exceeded); }
      catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}

Result<View> Vocabulary::piece(Id id,bool show) const & noexcept {
    if (id<0 || id>=size()) return std::unexpected(E::invalid_id);
    const auto& e=index_->entries[static_cast<N>(id)];
    if (show && (e.type==Type::control || e.type==Type::unknown)) return View(e.name);
    return View(e.decoded);
}

Result<std::string> Vocabulary::render(std::span<const Id> ids,bool show,std::stop_token stop) const noexcept {
    try {
        checkpoint(stop);
        require(ids.size()<=max_context,E::output_limit);
        std::string text;
        const Adapter codec(*this,stop);
        const nx::TextV1 session(codec,nx::TextBuffer::estimate);
        for (const auto id:ids) {
            checkpoint(stop);
            require(id>=0 && id<size(),E::invalid_id);
            if (show) text.append(*piece(id,true));
            else session.append(text,id);
        }
        checkpoint(stop);
        return text;
    } catch (Error e) { return std::unexpected(e); }
      catch (const std::bad_alloc&) { return std::unexpected(E::allocation_failed); }
      catch (...) { return std::unexpected(E::internal_error); }
}
} // namespace titan::tokenizer::v1
