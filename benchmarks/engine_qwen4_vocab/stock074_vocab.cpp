// Out-of-tree reference, linked only to the locally built exact v0.7.4.
#include <llama.h>

#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t limit=65536;
int nibble(char c) {
    return c>='0' && c<='9' ? c-'0' : c>='a' && c<='f' ? c-'a'+10 : -1;
}
void hex(std::string_view bytes) {
    constexpr std::string_view digits="0123456789abcdef";
    for (char c:bytes) {
        const auto v=static_cast<unsigned char>(c);
        std::cout << digits[v>>4] << digits[v&15];
    }
}
std::vector<llama_token> ids(const llama_vocab* vocab,std::string_view input,bool special) {
    std::vector<llama_token> out(input.size()+16);
    const int n=llama_tokenize(vocab,input.data(),static_cast<int>(input.size()),out.data(),
                               static_cast<int>(out.size()),false,special);
    if(n<0) throw std::runtime_error("tokenize");
    out.resize(static_cast<std::size_t>(n));
    return out;
}
std::string render(const llama_vocab* vocab,const std::vector<llama_token>& ids,bool special) {
    std::array<char,1024> storage{};
    std::string text;
    for (auto id:ids) {
        const int n=llama_token_to_piece(vocab,id,storage.data(),static_cast<int>(storage.size()),0,special);
        if (n<0 || static_cast<std::size_t>(n)>storage.size()) throw std::runtime_error("piece");
        text.append(storage.data(),static_cast<std::size_t>(n));
    }
    return text;
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    try {
        llama_log_set(+[](ggml_log_level,const char*,void*){},nullptr);
        llama_backend_init();
        const auto free_model=[](llama_model* p){ llama_model_free(p); };
        auto params=llama_model_default_params();
        params.vocab_only=true;
        params.n_gpu_layers=0;
        const std::unique_ptr<llama_model,decltype(free_model)> model{
            llama_model_load_from_file(argv[1],params),free_model};
        if (!model) throw std::runtime_error("vocab load");
        const auto* vocab=llama_model_get_vocab(model.get());
        if (!vocab || llama_vocab_n_tokens(vocab)!=248320) return 3;
        std::cout << "{\"vocab_size\":248320,\"generation\":false}\n";
        for (std::string line;std::getline(std::cin,line);) {
            if (line.size()<2 || line.size()>2*limit+2 || line[1]!=' ' || line.size()%2!=0
                || (line[0]!='L' && line[0]!='A')) return 5;
            std::string data;
            for (std::size_t i=2;i<line.size();i+=2) {
                const auto high=nibble(line[i]),low=nibble(line[i+1]);
                if (high<0 || low<0) return 5;
                data.push_back(static_cast<char>(static_cast<unsigned char>(high*16+low)));
            }
            const auto tick=std::chrono::steady_clock::now();
            const auto tokens=ids(vocab,data,line[0]=='A');
            const auto shown=render(vocab,tokens,true),hidden=render(vocab,tokens,false);
            const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-tick).count();
            std::cout << "{\"ids\":[";
            for (std::size_t i=0;i<tokens.size();++i) std::cout << (i?",":"") << tokens[i];
            std::cout << "],\"shown\":\"";hex(shown);
            std::cout << "\",\"hidden\":\"";hex(hidden);
            std::cout << "\",\"elapsed_ns\":" << ns << "}\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
