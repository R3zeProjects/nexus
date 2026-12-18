#include "acsoe/engine.hpp"
#include "../tests/mock.hpp"
#include <iostream>
int main(int argc,char** argv) {
    try {
        if(argc!=2) {std::cerr<<"usage: acsoe_demo EMPTY_OR_NEW_ARCHIVE\n";return 1;}
        acsoe::Archive a(argv[1]);
        if(!a.list().empty())throw std::runtime_error("demo requires empty archive");
        auto source=acsoe::fs::path(argv[1])/"demo_input.txt";
        std::string s="ALPHA=17\n"+std::string(3200,'x')+"\nBETA=23\n";
        acsoe::write_file(source,s); a.add_file(source,256);
        MockModel m; m.request_old=true;
        acsoe::Config c; c.context_tokens=1024;c.note_tokens=96;c.answer_tokens=96;
        acsoe::Engine e(a,m,c);auto r=e.ask("Compute the total of ALPHA and BETA.");
        std::cout<<"DETERMINISTIC MOCK, not a neural model\n"<<r.answer<<"\ncoverage="<<r.stats.reviewed_chunks<<'/'<<r.stats.corpus_chunks<<"; bytes="<<r.stats.reviewed_bytes<<"; peak budget="<<r.stats.peak_reserved_tokens<<"/"<<c.context_tokens<<"; calls="<<r.stats.model_calls<<"; revisits="<<r.stats.revisits<<'\n';
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
