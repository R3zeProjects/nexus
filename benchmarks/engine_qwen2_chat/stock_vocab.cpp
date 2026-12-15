// Out-of-tree tokenizer oracle, link to exact 0.7.4 CPU backend only.
#include <llama.h>
#include <array>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace {
std::string read_input() {
    std::array<char,65537> buf{};
    std::cin.read(buf.data(),static_cast<std::streamsize>(buf.size()));
    const auto n=std::cin.gcount();
    if (n<0 || n>=static_cast<int>(buf.size())) throw std::invalid_argument("stdin size");
    return {buf.data(),static_cast<std::size_t>(n)};
}
std::vector<llama_token> ids(const llama_vocab* vocab,std::string_view input,bool special,bool bos=false) {
    std::vector<llama_token> out(input.size()+16);
    const int n=llama_tokenize(vocab,input.data(),static_cast<int>(input.size()),out.data(),
                               static_cast<int>(out.size()),bos,special);
    if(n<0) throw std::runtime_error("tokenize");
    out.resize(static_cast<std::size_t>(n));
    return out;
}
void emit(const std::vector<llama_token>& out) {
    std::cout << '[';
    for (std::size_t i=0;i<out.size();++i)
        std::cout << (i?",":"") << out[i];
    std::cout << "]\n";
}
}
int main(int argc,char** argv) {
    if (argc<3 || argc>4) return 2;
    const std::string mode(argv[2]);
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
        const auto *vocab=llama_model_get_vocab(model.get());
        if (mode=="eog") {
            std::vector<llama_token> out;
            for (llama_token i=0;i<llama_vocab_n_tokens(vocab);++i)
                if (llama_vocab_is_eog(vocab,i)) out.push_back(i);
            emit(out);
            return 0;
        }
        const auto input=read_input();
        if (mode=="plain" || mode=="markers") {
            emit(ids(vocab,input,mode=="markers"));
            return 0;
        }
        if (mode!="chat" || input.empty() || input.find('\0')!=input.npos) return 2;
        const auto *tmpl=llama_model_chat_template(model.get(),nullptr);
        if (!tmpl) throw std::runtime_error("template missing");
        const llama_chat_message msgs[]{{"system",argc==4?argv[3]:""},{"user",input.c_str()}};
        const std::size_t skip=argc==4 && std::string_view(argv[3]).size()!=0 ? 0U : 1U;
        const auto n=llama_chat_apply_template(tmpl,msgs+skip,2-skip,true,nullptr,0);
        if(n<=0 || n>65536) throw std::runtime_error("template failed");
        std::vector<char> frame(static_cast<std::size_t>(n)+1);
        if(llama_chat_apply_template(tmpl,msgs+skip,2-skip,true,frame.data(),n+1)!=n)
            throw std::runtime_error("template unstable");
        emit(ids(vocab,{frame.data(),static_cast<std::size_t>(n)},true,true));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
