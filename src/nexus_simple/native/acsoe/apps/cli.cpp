#include "acsoe/engine.hpp"
#include "acsoe/llama_http.hpp"
#include <charconv>
#include <iostream>
#include <limits>
#include <stdexcept>

std::size_t number(std::string_view s) {
    std::size_t n{}; const auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);
    if(e!=std::errc{} || p!=s.data()+s.size() || !n) throw std::invalid_argument("expected positive integer");
    return n;
}
int main(int argc,char** argv) {
    try {
        if(argc<3) throw std::invalid_argument("usage: acsoe_cli add ARCHIVE FILE CHUNK_BYTES | ask ARCHIVE PORT CONTEXT QUESTION [all|selected] [NOTE_TOKENS] [ANSWER_TOKENS] | list ARCHIVE | read ARCHIVE DOC PART");
        const std::string_view cmd=argv[1]; acsoe::Archive a(argv[2]);
        if(cmd=="add" && argc==5) { std::cout << "document=" << a.add_file(argv[3],number(argv[4])) << '\n'; return 0; }
        if(cmd=="list" && argc==3) { for(auto c:a.list()) std::cout << acsoe::to_string(c.id) << " bytes=" << c.bytes << '\n'; return 0; }
        if(cmd=="read" && argc==5) { std::cout << a.read({number(argv[3]),number(argv[4])}); return 0; }
        if(cmd=="ask" && argc>=6 && argc<=9) {
            const auto port=number(argv[3]); if(port>65535) throw std::invalid_argument("invalid port");
            acsoe::Config c; c.context_tokens=number(argv[4]);
            if(argc>=7) { std::string_view mode=argv[6]; if(mode=="selected") c.mode=acsoe::Mode::selected; else if(mode!="all") throw std::invalid_argument("invalid mode"); }
            if(argc>=8) c.note_tokens=number(argv[7]); if(argc>=9) c.answer_tokens=number(argv[8]);
            acsoe::LlamaHttp model(static_cast<std::uint16_t>(port)); acsoe::Engine engine(a,model,c);
            const auto r=engine.ask(argv[5]);
            std::cout << r.answer << '\n';
            std::cerr << "coverage=" << r.stats.reviewed_chunks << '/' << r.stats.corpus_chunks << " model_calls=" << r.stats.model_calls << " peak_reserved=" << r.stats.peak_reserved_tokens << '/' << c.context_tokens << " limited_notes=" << r.stats.limited_notes << " answer_hit_limit=" << r.stats.answer_hit_limit << " journal=" << r.journal << '\n'; return 0;
        }
        throw std::invalid_argument("invalid command or argument count");
    } catch(const std::exception& e) {std::cerr << "error: " << e.what() << '\n'; return 1;}
}
