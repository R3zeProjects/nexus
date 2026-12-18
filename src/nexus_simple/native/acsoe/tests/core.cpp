#include "acsoe/engine.hpp"
#include "mock.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
namespace fs=std::filesystem;
void check(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void rejects(F f,const char* msg){try{f();}catch(const std::exception&){return;}throw std::runtime_error(msg);}
struct Temp {
    fs::path p;
    Temp():p(fs::temp_directory_path()/("acsoe-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))){if(!fs::create_directory(p))throw std::runtime_error("temp exists");}
    ~Temp(){std::error_code e;fs::remove_all(p,e);}
};
acsoe::Config cfg(){acsoe::Config c;c.context_tokens=1024;c.note_tokens=96;c.answer_tokens=96;return c;}
void archive_roundtrip(){
    Temp t;auto src=t.p/"source.txt";std::string input="a\xD0\x81\xF0\x9F\x98\x80\xE2\x82\xAC\nabc\r\n";acsoe::write_file(src,input);
    {acsoe::Archive a(t.p/"store");check(a.add_file(src,5)==1,"first id");}
    acsoe::Archive a(t.p/"store");std::string joined;for(auto c:a.list()){auto data=a.read(c.id);check(data.size()<=5,"chunk cap");joined+=data;}check(joined==input,"byte-for-byte restoration");
    acsoe::write_file(src,"\xC0\x80");rejects([&]{a.add_file(src,4);},"invalid UTF8 accepted");
    acsoe::write_file(src,"\xF0\x9F\x98");rejects([&]{a.add_file(src,4);},"truncated UTF8 accepted");
    check(a.add_file(t.p/"store/documents/1/1.txt",4)==2,"failed ingest published a document");
    std::cout<<"PASS archive_roundtrip_utf8_atomic_rejection\n";
}
void sequential_and_revisit(){
    Temp t;acsoe::Archive a(t.p/"store");auto s=t.p/"s";acsoe::write_file(s,"ALPHA=17\n"+std::string(4000,'x')+"\nBETA=23\n");a.add_file(s,256);
    MockModel m;m.request_old=true;auto c=cfg();acsoe::Engine e(a,m,c);auto r=e.ask("ALPHA BETA total");
    check(r.answer.find("total=40")!=r.answer.npos,"continuity failed");check(r.all_chunks_reviewed,"coverage false");check(r.stats.reviewed_bytes==r.stats.corpus_bytes,"coverage bytes");check(r.stats.revisits==1,"bounded revisit failed");check(r.stats.peak_reserved_tokens<=c.context_tokens,"budget failed");check(fs::exists(r.journal/"answer.txt"),"journal missing");
    check(r.stats.model_calls==m.calls,"call stats");std::cout<<"PASS sequential_continuity_revisit_budget_journal\n";
}
void adaptive_split_and_limit(){
    Temp t;acsoe::Archive a(t.p/"store");auto s=t.p/"s";acsoe::write_file(s,"ALPHA=17\n"+std::string(3000,'x')+"\nBETA=23\n");a.add_file(s,4096);MockModel m;m.truncate=true;auto c=cfg();acsoe::Engine e(a,m,c);auto r=e.ask("ALPHA BETA total");
    check(r.stats.reviewed_chunks==1,"wrong archive coverage");check(r.stats.model_calls>2,"no adaptive subdivision");check(r.stats.limited_notes>0&&r.stats.answer_hit_limit,"limit reporting failed");check(r.answer.find("total=40")!=r.answer.npos,"split continuity failed");
    c.max_calls=2;acsoe::Engine limited(a,m,c);rejects([&]{auto x=limited.ask("ALPHA BETA total");},"call cap not enforced");check(fs::exists(t.p/"store/runs/2/status.txt"),"failure journal missing");
    std::cout<<"PASS adaptive_split_truncation_call_cap\n";
}
void partial_and_invalid(){
    Temp t;acsoe::Archive a(t.p/"store");auto s=t.p/"s";acsoe::write_file(s,"ALPHA=17\n"+std::string(2000,'x')+"\nBETA=23\n");a.add_file(s,128);MockModel m;auto c=cfg();c.mode=acsoe::Mode::selected;c.selected_chunks=1;acsoe::Engine e(a,m,c);auto r=e.ask("ALPHA");check(!r.all_chunks_reviewed&&r.stats.reviewed_chunks==1,"partial coverage not exposed");
    rejects([&]{auto x=e.ask("");},"empty question accepted");c.note_tokens=c.context_tokens;rejects([&]{acsoe::Engine bad(a,m,c);},"bad config accepted");
    std::cout<<"PASS selected_partial_invalid_config\n";
}
int main(){try{archive_roundtrip();sequential_and_revisit();adaptive_split_and_limit();partial_and_invalid();std::cout<<"4 suites passed\n";return 0;}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
