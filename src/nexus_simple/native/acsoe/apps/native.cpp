#include "acsoe/native.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
namespace fs=std::filesystem;
using namespace acsoe;
namespace {
std::size_t number(std::string_view s){std::size_t n=0;auto [p,e]=std::from_chars(s.data(),s.data()+s.size(),n);if(e!=std::errc{}||p!=s.data()+s.size())throw std::runtime_error("invalid nonnegative number");return n;}
void usage(){std::cout<<"acsoe_native --model MODEL.gguf --work NEW_DIR [--tokens FILE | --text FILE] [--restore CHECKPOINT] [--checkpoint NEW_DIR] [--page N] [--cache N] [--chunk N] [--max-context N] [--allow-extended] [--generate N] [--logits-out NEW_FILE] [--trace-out NEW_FILE]\nToken file: whitespace-separated integer IDs, no BOS inserted. Text: restricted SPM only; for other tokenizers use IDs. Trace/logits: little-endian float32.\n";}
void dump(std::ostream& f,std::span<const float> v){f.write(reinterpret_cast<const char*>(v.data()),static_cast<std::streamsize>(v.size_bytes()));if(!f)throw std::runtime_error("logits write failed");}
}
int main(int argc,char** argv){try{
    std::map<std::string,std::string> opts;bool extrap=false;
    for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"){usage();return 0;}if(a=="--allow-extended"){if(extrap)throw std::runtime_error("duplicate option");extrap=true;continue;}if(a!="--model"&&a!="--work"&&a!="--tokens"&&a!="--text"&&a!="--restore"&&a!="--checkpoint"&&a!="--page"&&a!="--cache"&&a!="--chunk"&&a!="--max-context"&&a!="--generate"&&a!="--logits-out"&&a!="--trace-out")throw std::runtime_error("unknown option: "+a);if(i+1==argc||!opts.emplace(a,argv[++i]).second)throw std::runtime_error("missing/duplicate option: "+a);}
    auto get=[&](const std::string& k,std::string d={}){auto i=opts.find(k);return i==opts.end()?d:i->second;};
    if(!opts.contains("--model")||!opts.contains("--work")||(!opts.contains("--restore")&&!opts.contains("--tokens")&&!opts.contains("--text"))||(opts.contains("--tokens")&&opts.contains("--text"))){usage();return 1;}
    NativeConfig c{number(get("--page","128")),number(get("--cache","8")),number(get("--max-context","0")),extrap};auto chunk=number(get("--chunk","128"));if(!chunk||chunk>1048576)throw std::runtime_error("invalid chunk size");
    auto create_output=[&](const std::string& option){std::ofstream f;if(opts.contains(option)){auto p=get(option);if(fs::exists(p))throw std::runtime_error("output must be new: "+p);f.open(p,std::ios::binary);if(!f)throw std::runtime_error("cannot create output");}return f;};
    NativeSession s(get("--model"),get("--work"),c,get("--restore"));auto i=s.info();auto trace=create_output("--trace-out");
    auto consume=[&](std::span<const Token> batch){if(trace.is_open()){for(auto t:batch){s.append(t);dump(trace,s.logits());}}else s.append(batch);};
    if(opts.contains("--tokens")){std::ifstream f(get("--tokens"));if(!f)throw std::runtime_error("cannot open token file");std::vector<Token> batch;batch.reserve(chunk);std::string a;while(f>>a){auto n=number(a);if(n>=i.vocab)throw std::runtime_error("token out of range");batch.push_back(static_cast<Token>(n));if(batch.size()==chunk){consume(batch);batch.clear();}}if(!f.eof())throw std::runtime_error("token input read error");consume(batch);}
    if(opts.contains("--text")){auto p=get("--text");if(fs::file_size(p)>16*1024*1024)throw std::runtime_error("text mode capped at 16 MiB; use streaming token input");std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("cannot open text file");std::string text((std::istreambuf_iterator<char>(f)),{});auto tokens=s.tokenize_spm(text,s.stats().tokens==0);for(std::size_t first=0;first<tokens.size();first+=chunk)consume(std::span(tokens).subspan(first,std::min(chunk,tokens.size()-first)));}
    auto gen=number(get("--generate","0"));if(gen){auto ids=s.greedy(gen);std::cout<<"generated_ids=";for(auto id:ids)std::cout<<id<<' ';std::cout<<"\ngenerated_pieces=";for(auto id:ids)std::cout<<s.piece(id);std::cout<<'\n';}
    if(opts.contains("--checkpoint"))s.checkpoint(get("--checkpoint"));auto out=create_output("--logits-out");if(out.is_open())dump(out,s.logits());
    if(trace.is_open()){trace.flush();if(!trace)throw std::runtime_error("trace flush failed");}if(out.is_open()){out.flush();if(!out)throw std::runtime_error("output flush failed");}
    auto x=s.stats();std::cout<<"tokens="<<x.tokens<<" layers="<<i.layers<<" vocab="<<i.vocab<<" trained_context="<<i.trained_context<<" kv_bytes="<<x.kv_bytes<<" kv_read_bytes="<<x.kv_read_bytes<<" kv_write_bytes="<<x.kv_write_bytes<<" cache_hits="<<x.cache_hits<<" cache_misses="<<x.cache_misses<<" peak_page_bytes="<<x.peak_page_bytes<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"ACSOE native: "<<e.what()<<'\n';return 1;}}
