#include "fixture.hpp"

#include <memory_resource>

namespace {
using namespace qfixture;
using E=Error;
template<class Change> void reject(Change change,E error) {
    Fixture f;change(f);
    auto result=load(*f.catalog());
    CHECK(!result && result.error()==error && !reason(error).empty());
}
void basics() {
    auto voc=standard();
    CHECK(voc->size()==273 && voc->bos()==266 && voc->eos()==268);
    for (Id i=0;i<256;++i) {
        char c=std::bit_cast<char>(static_cast<unsigned char>(i));
        CHECK(voc->piece(i)==View(&c,1));
    }
    CHECK(voc->piece(256)==View{"bc"} && voc->piece(263)==View{" h"});
    CHECK(voc->piece(266)==View{} && voc->piece(267,true)==View{"<|im_start|>"});
    CHECK(voc->piece(269)==View{"<tool_call>"});
    CHECK(!voc->piece(270) && voc->piece(270).error()==E::invalid_id);
    CHECK(!voc->piece(UINT32_MAX,true) && !voc->piece(273));
}
void schema() {
    reject([](Fixture& f){f.architecture="qwen2moe";},E::unsupported_profile);
    reject([](Fixture& f){f.architecture="qwen4exp";},E::unsupported_profile);
    reject([](Fixture& f){f.architecture="llama";},E::unsupported_profile);
    reject([](Fixture& f){f.model="llama";},E::unsupported_profile);
    reject([](Fixture& f){f.pre="qwen4";},E::unsupported_profile);
    reject([](Fixture& f){f.extra=true;},E::unsupported_profile);
    reject([](Fixture& f){f.add_bos=true;},E::unsupported_profile);
    reject([](Fixture& f){f.wrong_flag=true;},E::invalid_dictionary);
    reject([](Fixture& f){f.types.pop_back();},E::invalid_dictionary);
    reject([](Fixture& f){f.kind=4;},E::invalid_dictionary);
}
void alphabet() {
    reject([](Fixture& f){f.types[0]=6;},E::invalid_dictionary);
    reject([](Fixture& f){f.types[200]=2;},E::invalid_dictionary);
    reject([](Fixture& f){f.types[255]=5;},E::invalid_bytes);
    reject([](Fixture& f){f.names[0]="ab";},E::duplicate_piece);
    reject([](Fixture& f){f.names[16].clear();},E::invalid_dictionary);
    reject([](Fixture& f){f.names[17].push_back('\0');},E::invalid_dictionary);
    reject([](Fixture& f){f.names[18]="\xff";},E::invalid_dictionary);
    reject([](Fixture& f){f.names[19]="本";},E::invalid_bytes);
    reject([](Fixture& f){f.names[20]=" ";},E::invalid_bytes);
}
void controls() {
    reject([](Fixture& f){f.eos=499;},E::invalid_controls);
    reject([](Fixture& f){f.pad=267;},E::invalid_controls);
    reject([](Fixture& f){f.bos=f.eos;},E::invalid_controls);
    reject([](Fixture& f){f.types[268]=4;},E::invalid_controls);
    reject([](Fixture& f){f.names[267]="<|absent|>";},E::invalid_controls);
    reject([](Fixture& f){f.names[269]=f.names[270];},E::duplicate_piece);
    Fixture f;f.types[270]=4;
    auto result=load(*f.catalog());CHECK(result && (*result)->piece(270)==View{"[PAD]"});
}
void pairs() {
    for (V bad:{"","b "," c","b c ","b  c","b\tc","b xy","<t> b","b <t>","bc a","b b"})
        reject([&](Fixture& f){f.merges[0]=bad;},E::invalid_merges);
    reject([](Fixture& f){f.merges[1]=f.merges[0];},E::invalid_merges);
    reject([](Fixture& f){std::swap(f.merges[0],f.merges[3]);},E::invalid_merges);
    reject([](Fixture& f){f.types[256]=4;},E::invalid_merges);
    reject([](Fixture& f){f.add("absent",1);},E::invalid_merges);
    reject([](Fixture& f){f.merges.pop_back();},E::invalid_merges);
}
void limits() {
    reject([](Fixture& f){f.names[255]=std::string(257,'a');},E::dictionary_limit);
    reject([](Fixture& f){f.merges[0]=std::string(258,'z');},E::dictionary_limit);
    reject([](Fixture& f){for (int i=0;i<507;++i) f.add("<x"+std::to_string(i)+">",4);},E::dictionary_limit);
    auto source=Fixture{}.catalog();std::stop_source stop;stop.request_stop();
    auto cancel=load(*source,stop.get_token());
    CHECK(!cancel && cancel.error()==E::cancelled);
    auto bad=load(*source,{},std::pmr::null_memory_resource());
    CHECK(!bad && bad.error()==E::allocation_failed);
    auto null=load(*source,{},nullptr);
    CHECK(!null && null.error()==E::invalid_policy);
    CHECK(load(*source));
}
void group(int id) {
    switch (id) {
    case 1:basics();break;case 2:schema();break;case 3:alphabet();break;
    case 4:controls();break;case 5:pairs();break;case 6:limits();break;
    default:CHECK(false);
    }
}
} // namespace
int main(int argc,char** argv) { return test::run(argc,argv,6,group); }
