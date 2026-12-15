#include "fixture.hpp"

namespace {
using namespace q4fixture;
using E=Error;
template<class T> void fail(const Result<T>& result,E error) {
    CHECK(!result && result.error()==error);
}

void profile() {
    Fixture f;
    auto model=f.catalog();
    auto result=load(*model);
    CHECK(result);
    model.reset();
    const auto& vocab=**result;
    const auto ids=vocab.controls();
    CHECK(vocab.size()==270 && ids.padding==262 && ids.turn_start==263 && ids.text_eos==264);
    CHECK(ids.think_start==265 && ids.think_end==266 && ids.text_eos!=ids.padding);
    CHECK(ids.text_eos!=f.ple_reset); // This deliberately different PLE setting was not consumed.
    CHECK(vocab.piece(64)=="@" && vocab.piece(258)=="xyz" && vocab.piece(259)=="xyzz");
    CHECK(vocab.piece(ids.padding)=="" && vocab.piece(ids.padding,true)=="<|endoftext|>");
    CHECK(vocab.piece(ids.text_eos,true)=="<|im_end|>");
    CHECK(vocab.piece(ids.think_start,true)=="<think>");
    fail(vocab.piece(269,true),E::invalid_id);
    fail(vocab.piece(270),E::invalid_id);
    for (auto pre:{"qwen2","qwen35","qwen4exp"}) {
        Fixture other; other.pre=pre;
        fail(load(*other.catalog()),E::unsupported_profile);
    }
    Fixture other; other.architecture="qwen2";
    fail(load(*other.catalog()),E::unsupported_profile);
    other.architecture="qwen4exp"; other.model="llama";
    fail(load(*other.catalog()),E::unsupported_profile);
}

void bad_metadata() {
    Fixture f; f.add_bos=true;
    fail(load(*f.catalog()),E::unsupported_profile);
    f.add_bos=false; f.add_eos=true;
    fail(load(*f.catalog()),E::unsupported_profile);
    f.add_eos=false; f.clean=true;
    fail(load(*f.catalog()),E::unsupported_profile);
    f.clean=false; f.missing_clean=true;
    fail(load(*f.catalog()),E::unsupported_profile);
    f.missing_clean=false; f.unknown=true;
    fail(load(*f.catalog()),E::unsupported_profile);
    f.unknown=false; f.eos=f.pad;
    fail(load(*f.catalog()),E::invalid_controls);
    f.eos=264;f.roles[265]=5;
    fail(load(*f.catalog()),E::invalid_controls);
    f.roles[265]=3; f.roles[269]=4;
    fail(load(*f.catalog()),E::invalid_dictionary);
    f.roles[269]=5; f.kind=4;
    fail(load(*f.catalog()),E::invalid_dictionary);
}

void bad_dictionary() {
    Fixture f;const auto model=f.catalog();
    std::stop_source stop;stop.request_stop();
    fail(load(*model,stop.get_token()),E::cancelled);
    fail(load(*model,{},nullptr),E::invalid_policy);
    fail(load(*model,{},std::pmr::null_memory_resource()),E::allocation_failed);
    f.merges.push_back("a b");
    fail(load(*f.catalog()),E::invalid_merges);
    f.merges.back()="<t> z";
    fail(load(*f.catalog()),E::invalid_merges);
    f.merges.back()="ab z";
    fail(load(*f.catalog()),E::invalid_merges);
    f.merges.pop_back();f.add("xyz",1);
    fail(load(*f.catalog()),E::duplicate_piece);
    f.names.back()="字";
    fail(load(*f.catalog()),E::invalid_bytes);
    f.names.back()=std::string(257,'q');
    fail(load(*f.catalog()),E::dictionary_limit);
    f.names.pop_back();f.roles.pop_back();
    f.names[0]="zzz";
    fail(load(*f.catalog()),E::invalid_bytes);
    CHECK(load(*model));
}

void group(int id) {
    switch (id) {
    case 1:profile();break;
    case 2:bad_metadata();break;
    case 3:bad_dictionary();break;
    default:CHECK(false);
    }
}
} // namespace

int main(int argc,char** argv) { return test::run(argc,argv,3,group); }
