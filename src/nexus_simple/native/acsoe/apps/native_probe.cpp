// Optional experiment. Requires compatible llama.cpp source and an actual GGUF.
#include <llama.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>
namespace {
struct Backend {Backend(){llama_backend_init();}~Backend(){llama_backend_free();}};
using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
using Ctx=std::unique_ptr<llama_context,decltype(&llama_free)>;
struct Batch {llama_batch b;explicit Batch(int n):b(llama_batch_init(n,0,1)){}~Batch(){llama_batch_free(b);}Batch(const Batch&)=delete;};
int positive(std::string_view s){int n=0;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);if(e!=std::errc{}||p!=s.data()+s.size()||n<1)throw std::invalid_argument("positive integer required");return n;}
Ctx context(llama_model* m,int n){auto p=llama_context_default_params();p.n_ctx=n;p.n_batch=n;p.n_ubatch=n;p.n_seq_max=1;Ctx c(llama_init_from_model(m,p),&llama_free);if(!c||llama_n_ctx(c)<static_cast<unsigned>(n)||llama_n_batch(c)<static_cast<unsigned>(n))throw std::runtime_error("context creation or capacity failed");return c;}
void decode(llama_context* c,std::span<const llama_token> all,std::size_t first,std::size_t last,std::size_t page){
    for(auto i=first;i<last;){auto n=std::min(page,last-i);Batch b(static_cast<int>(n));b.b.n_tokens=static_cast<int>(n);
        for(std::size_t j=0;j<n;++j){b.b.token[j]=all[i+j];b.b.pos[j]=static_cast<llama_pos>(i+j);b.b.n_seq_id[j]=1;b.b.seq_id[j][0]=0;b.b.logits[j]=(i+j+1==last);}
        if(llama_decode(c,b.b)!=0)throw std::runtime_error("llama_decode failed; state discarded");i+=n;}
}
std::vector<float> logits(llama_context* c,int n){auto* p=llama_get_logits_ith(c,-1);if(!p)throw std::runtime_error("no logits");return {p,p+n};}
double compare(const std::vector<float>& a,const std::vector<float>& b){if(a.size()!=b.size()||a.empty())throw std::runtime_error("logits shape mismatch");double max=0;for(std::size_t i=0;i<a.size();++i){if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite logits");max=std::max(max,std::abs(double(a[i])-double(b[i])));}return max;}
std::size_t argmax(const std::vector<float>& v){return std::max_element(v.begin(),v.end())-v.begin();}
}
int main(int argc,char** argv){try{
    if(argc!=5)throw std::invalid_argument("usage: acsoe_native_probe MODEL.gguf INPUT.txt PAGE_TOKENS CHECKPOINT.bin (new path)");
    const auto page=positive(argv[3]);if(std::filesystem::exists(argv[4]))throw std::runtime_error("checkpoint path already exists");
    if(std::filesystem::file_size(argv[2])>1024*1024)throw std::runtime_error("probe input capped at 1 MiB");
    std::ifstream in(argv[2],std::ios::binary);if(!in)throw std::runtime_error("cannot read input");std::string text((std::istreambuf_iterator<char>(in)),{});
    Backend backend;auto mp=llama_model_default_params();mp.n_gpu_layers=0;Model model(llama_model_load_from_file(argv[1],mp),&llama_model_free);
    if(!model||llama_model_has_encoder(model.get())||!llama_model_has_decoder(model.get())||llama_model_is_recurrent(model.get())||llama_model_is_hybrid(model.get()))throw std::runtime_error("probe requires a decoder-only transformer");
    auto* vocab=llama_model_get_vocab(model.get());const int nv=llama_vocab_n_tokens(vocab);
    auto required=llama_tokenize(vocab,text.data(),static_cast<int>(text.size()),nullptr,0,true,false);
    if(required>=0||required==std::numeric_limits<int>::min())throw std::runtime_error("tokenization sizing failed");
    std::vector<llama_token> tokens(static_cast<std::size_t>(-required));
    auto n=llama_tokenize(vocab,text.data(),static_cast<int>(text.size()),tokens.data(),static_cast<int>(tokens.size()),true,false);
    if(n<2||n>2048||n>llama_model_n_ctx_train(model.get()))throw std::runtime_error("probe requires 2..2048 tokens within trained context");tokens.resize(n);
    std::vector<float> baseline,chunked,restored;const auto split=tokens.size()/2;
    {auto c=context(model.get(),n);decode(c.get(),tokens,0,tokens.size(),tokens.size());baseline=logits(c.get(),nv);}
    {auto c=context(model.get(),n);decode(c.get(),tokens,0,split,page);if(!llama_state_save_file(c.get(),argv[4],tokens.data(),split))throw std::runtime_error("checkpoint save failed");decode(c.get(),tokens,split,tokens.size(),page);chunked=logits(c.get(),nv);}
    {auto c=context(model.get(),n);std::vector<llama_token> recovered(tokens.size());std::size_t count=0;if(!llama_state_load_file(c.get(),argv[4],recovered.data(),recovered.size(),&count)||count!=split||!std::equal(recovered.begin(),recovered.begin()+count,tokens.begin()))throw std::runtime_error("checkpoint restore mismatch");decode(c.get(),tokens,split,tokens.size(),page);restored=logits(c.get(),nv);}
    const auto d1=compare(baseline,chunked),d2=compare(chunked,restored);std::cout<<"tokens="<<n<<" page="<<page<<" full_vs_chunked_max_abs="<<d1<<" chunked_vs_restored_max_abs="<<d2<<" argmax="<<argmax(baseline)<<','<<argmax(chunked)<<','<<argmax(restored)<<"\n";
    // Preliminary thresholds, not a universal model guarantee.
    return d1<=0.01&&d2<=0.01&&argmax(baseline)==argmax(chunked)&&argmax(chunked)==argmax(restored)?0:2;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
