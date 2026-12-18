#include "native_detail.hpp"
#include "acsoe/archive.hpp"
#include <list>
#include <queue>
#include <set>
namespace acsoe {
using namespace detail;
namespace {
struct Layer { const Tensor *an{}, *q{}, *k{}, *v{}, *o{}, *fn{}, *gate{}, *up{}, *down{}; };
struct Geometry { NativeInfo info; std::size_t ff{},rope{}; double eps{},base{}; };
Geometry geometry(const Gguf& g){
    require(g.string("general.architecture")=="llama","only dense llama architecture supported");
    require(g.integer("split.count",1)==1&&g.integer("llama.expert_count",0)==0&&g.integer("llama.attention.sliding_window",0)==0,"split/MoE/sliding-window models unsupported");
    require(g.string("llama.rope.scaling.type","none")=="none"&&g.real("llama.rope.scaling.factor",1)==1&&g.real("llama.rope.scale",1)==1,"scaled RoPE unsupported");
    for(auto key:{"llama.attention.scale","llama.attention.logit_softcap","llama.final_logit_softcapping","llama.embedding_scale","llama.residual_scale","llama.logit_scale"})require(!g.meta.contains(key),"unsupported model scaling metadata");
    Geometry a{};auto& i=a.info;i.layers=g.integer("llama.block_count");i.embedding=g.integer("llama.embedding_length");i.heads=g.integer("llama.attention.head_count");i.kv_heads=g.integer("llama.attention.head_count_kv",i.heads);i.trained_context=g.integer("llama.context_length");a.ff=g.integer("llama.feed_forward_length");
    require(i.layers&&i.layers<=512&&i.embedding&&i.embedding<=65536&&i.heads&&i.kv_heads&&i.heads%i.kv_heads==0&&i.embedding%i.heads==0&&i.trained_context&&a.ff&&a.ff<=262144,"unsupported model dimensions");
    i.head_dim=i.embedding/i.heads;require(g.integer("llama.attention.key_length",i.head_dim)==i.head_dim&&g.integer("llama.attention.value_length",i.head_dim)==i.head_dim,"nonstandard head dimensions");a.rope=g.integer("llama.rope.dimension_count",i.head_dim);require(a.rope==i.head_dim&&a.rope%2==0,"only full adjacent-pair RoPE supported");
    a.base=g.real("llama.rope.freq_base",10000);a.eps=g.real("llama.attention.layer_norm_rms_epsilon");require(std::isfinite(a.base)&&a.base>0&&std::isfinite(a.eps)&&a.eps>0,"invalid RoPE/RMSNorm metadata");
    auto t=g.tensors.find("token_embd.weight");require(t!=g.tensors.end(),"missing embeddings");i.vocab=t->second.out;require(i.vocab&&i.vocab<=1000000,"unsupported vocabulary size");return a;
}
std::vector<float> rms(Gguf& g,const Tensor& w,std::span<const float> x,double eps){auto y=g.row(w,0);double ss=0;for(auto v:x)ss+=double(v)*v;auto r=1/std::sqrt(ss/x.size()+eps);for(std::size_t j=0;j<x.size();++j)y[j]=float(y[j]*x[j]*r);finite(y);return y;}
void rope(std::vector<float>& x,std::size_t heads,std::size_t dim,std::size_t pos,double base){for(std::size_t j=0;j<dim;j+=2){auto a=double(pos)*std::pow(base,-double(j)/dim);auto c=std::cos(a),s=std::sin(a);for(std::size_t h=0;h<heads;++h){auto& u=x[h*dim+j];auto& v=x[h*dim+j+1];auto tmp=float(u*c-v*s);v=float(u*s+v*c);u=tmp;}}}
void residual(std::vector<float>& x,std::span<const float> y){require(x.size()==y.size(),"residual mismatch");for(std::size_t j=0;j<x.size();++j)x[j]+=y[j];finite(x);}
std::string layer_name(std::size_t l){return "layer-"+std::to_string(l)+".kv";}
struct WorkDir { fs::path path; bool constructing=true; explicit WorkDir(fs::path p):path(std::move(p)){require(fs::create_directory(path),"work directory must be new (parent must exist)");} ~WorkDir(){if(constructing){std::error_code e;fs::remove_all(path,e);}} };
struct Page {std::size_t layer{},first{};std::vector<float> data;};
class KV {
public:
    KV(const fs::path& dir, std::size_t layers,std::size_t width,NativeConfig c,NativeStats& s):dir_(dir),width_(width),cfg_(c),stats_(s){
        require(c.page_tokens&&c.page_tokens<=1048576&&c.cache_pages<=65536,"invalid page configuration");
        auto bytes=mul(mul(c.page_tokens,width),sizeof(float));require(bytes<=std::size_t(512)*1024*1024&&mul(bytes,c.cache_pages)<=std::size_t(8)*1024*1024*1024ULL,"explicit KV page budget too large");
        files_.reserve(layers);for(std::size_t l=0;l<layers;++l){files_.emplace_back(dir_/layer_name(l),std::ios::binary|std::ios::in|std::ios::out|std::ios::trunc);require(bool(files_.back()),"cannot create KV file");}
    }
    std::uint64_t layer_bytes(std::size_t tokens) const{return mul(mul(tokens,width_),sizeof(float));}
    void append(std::size_t layer,std::size_t pos,std::span<const float> k,std::span<const float> v){auto& f=files_.at(layer);require(k.size()+v.size()==width_,"KV width mismatch");finite(k);finite(v);f.clear();auto off=layer_bytes(pos);require(off<=INT64_MAX,"KV offset overflow");f.seekp(static_cast<std::streamoff>(off));require(bool(f),"KV seekp failed");write(f,k.data(),k.size_bytes());write(f,v.data(),v.size_bytes());flush(f);stats_.kv_write_bytes+=layer_bytes(1);}
    template<class Fn>void visit(std::size_t layer,std::size_t visible,Fn fn){
        auto& f=files_.at(layer);
        for(std::size_t first=0;first<visible;){auto n=std::min(cfg_.page_tokens,visible-first);auto it=std::find_if(cache_.begin(),cache_.end(),[&](const Page& p){return p.layer==layer&&p.first==first;});
            // Full immutable prefix pages are read on every subsequent token.
            // Do not evict them in a sequential scan: LRU thrashes once the
            // history exceeds the global cache budget. Leave the active page uncached.
            if(it!=cache_.end()){require(it->data.size()==mul(n,width_),"invalid cache page");++stats_.cache_hits;fn(std::span<const float>(it->data),n);}
            else {++stats_.cache_misses;bool cacheable=cache_.size()<cfg_.cache_pages&&n==cfg_.page_tokens&&first+n<visible;
                std::vector<float> page(mul(n,width_));seek(f,layer_bytes(first));read(f,page.data(),page.size()*sizeof(float));finite(page);stats_.kv_read_bytes+=layer_bytes(n);
                auto bytes=add(layer_bytes(n),mul(cache_.size(),layer_bytes(cfg_.page_tokens)));stats_.peak_page_bytes=std::max(stats_.peak_page_bytes,bytes);fn(std::span<const float>(page),n);
                if(cacheable)cache_.push_front(Page{layer,first,std::move(page)});
            }first+=n;
        }
    }
    std::uint64_t snapshot(std::size_t l,std::size_t n,const fs::path& dest){flush(files_.at(l));return copy_hash(dir_/layer_name(l),layer_bytes(n),dest);}
    void restore(std::size_t l,std::size_t n,const fs::path& src,std::uint64_t expected){auto& f=files_.at(l);f.close();require(fs::file_size(src)==layer_bytes(n),"KV snapshot size mismatch");require(copy_hash(src,layer_bytes(n),dir_/layer_name(l))==expected,"KV snapshot checksum mismatch");f.open(dir_/layer_name(l),std::ios::binary|std::ios::in|std::ios::out);require(bool(f),"cannot reopen KV snapshot");}
private:
    fs::path dir_;std::size_t width_;NativeConfig cfg_;NativeStats& stats_;std::vector<std::fstream> files_;std::list<Page> cache_;
};
std::vector<float> attend(KV& store,std::size_t layer,std::size_t pos,const Geometry& g,std::span<const float> q){auto& i=g.info;auto d=i.head_dim,kv=i.kv_heads*d;std::vector<double> max(i.heads,-INFINITY),den(i.heads),acc(i.embedding);double scale=1/std::sqrt(double(d));
    store.visit(layer,pos+1,[&](std::span<const float> page,std::size_t n){for(std::size_t r=0;r<n;++r){auto row=page.subspan(r*kv*2,kv*2);for(std::size_t h=0;h<i.heads;++h){auto kh=h/(i.heads/i.kv_heads);auto off=kh*d;double dot=0;for(std::size_t j=0;j<d;++j)dot+=double(q[h*d+j])*row[off+j];double score=dot*scale;require(std::isfinite(score),"nonfinite attention score");double m=std::max(max[h],score),a=std::exp(max[h]-m),b=std::exp(score-m);den[h]=den[h]*a+b;for(std::size_t j=0;j<d;++j)acc[h*d+j]=acc[h*d+j]*a+b*row[kv+off+j];max[h]=m;}}});
    std::vector<float> y(i.embedding);for(std::size_t h=0;h<i.heads;++h)for(std::size_t j=0;j<d;++j)y[h*d+j]=float(acc[h*d+j]/den[h]);finite(y);return y;
}
struct Vocabulary {
    std::vector<std::string> tokens;std::vector<double> scores,types;std::unordered_map<std::string,Token> ids;std::size_t size{};Token bos=1,eos=2;bool spm=false,prefix=true;
    explicit Vocabulary(Gguf& g,std::size_t n):size(n){
        auto b=g.integer("tokenizer.ggml.bos_token_id",1),e=g.integer("tokenizer.ggml.eos_token_id",2);require(b<n&&e<n,"invalid special token IDs");bos=Token(b);eos=Token(e);
        auto t=g.meta.find("tokenizer.ggml.tokens");if(t!=g.meta.end()){tokens=std::move(std::get<std::vector<std::string>>(t->second));require(tokens.size()==n,"tokenizer vocabulary mismatch");}
        auto s=g.meta.find("tokenizer.ggml.scores");if(s!=g.meta.end())scores=std::move(std::get<std::vector<double>>(s->second));auto ty=g.meta.find("tokenizer.ggml.token_type");if(ty!=g.meta.end())types=std::move(std::get<std::vector<double>>(ty->second));
        auto p=g.meta.find("tokenizer.ggml.add_space_prefix");if(p!=g.meta.end())prefix=std::get<bool>(p->second);
        spm=g.string("tokenizer.ggml.model")=="llama"&&g.string("tokenizer.ggml.pre","default")=="default"&&tokens.size()==n&&scores.size()==n&&(types.empty()||types.size()==n);
        if(spm){for(std::size_t j=0;j<n;++j)if(std::isfinite(scores[j])&&(types.empty()||types[j]==1||types[j]==6))ids.try_emplace(tokens[j],Token(j));}
    }
    std::vector<Token> tokenize(std::string_view text,bool with_bos)const{
        require(spm,"text tokenizer unsupported; supply token IDs");utf8_complete_prefix(text,true);std::vector<Token> result;if(with_bos)result.push_back(bos);if(text.empty())return result;
        std::string normalized;if(prefix)normalized="\xe2\x96\x81";for(char c:text){if(c==' ')normalized+="\xe2\x96\x81";else normalized+=c;}
        struct Symbol{std::size_t start,len,prev,next;bool alive=true;};std::vector<Symbol> sym;constexpr auto nil=SIZE_MAX;
        for(std::size_t a=0;a<normalized.size();){auto c=static_cast<unsigned char>(normalized[a]);auto n=std::size_t(c<128?1:c<224?2:c<240?3:4);auto i=sym.size();sym.push_back({a,n,i?i-1:nil,i+1,true});a+=n;}sym.back().next=nil;
        struct Merge{double score;std::size_t l,r,len;bool operator<(const Merge& o)const{return score==o.score?l>o.l:score<o.score;}};std::priority_queue<Merge> queue;
        auto offer=[&](std::size_t l){if(l==nil||!sym[l].alive||sym[l].next==nil)return;auto r=sym[l].next;auto len=sym[l].len+sym[r].len;auto id=ids.find(normalized.substr(sym[l].start,len));if(id!=ids.end())queue.push({scores[id->second],l,r,len});};
        for(std::size_t j=0;j<sym.size();++j)offer(j);
        while(!queue.empty()){auto m=queue.top();queue.pop();auto& l=sym[m.l];auto& r=sym[m.r];if(!l.alive||!r.alive||l.next!=m.r||l.len+r.len!=m.len)continue;l.len=m.len;l.next=r.next;r.alive=false;if(l.next!=nil)sym[l.next].prev=m.l;offer(l.prev);offer(m.l);}
        const char* hex="0123456789ABCDEF";for(auto& x:sym)if(x.alive){auto str=normalized.substr(x.start,x.len);auto it=ids.find(str);if(it!=ids.end())result.push_back(it->second);else for(unsigned char c:str){std::string key="<0x00>";key[3]=hex[c>>4];key[4]=hex[c&15];auto byte=ids.find(key);require(byte!=ids.end(),"tokenizer lacks byte fallback; supply token IDs");result.push_back(byte->second);}}
        return result;
    }
    std::string piece(Token t)const{require(t>=0&&std::size_t(t)<size,"invalid token");if(tokens.empty())return {};auto s=tokens[t];if(types.size()==size&&types[t]==3)return {};if(spm){if(types.size()==size&&types[t]==6&&s.size()==6&&s.starts_with("<0x")&&s.back()=='>'){auto x=[](char c){return c>='0'&&c<='9'?c-'0':c>='A'&&c<='F'?c-'A'+10:-1;};int a=x(s[3]),b=x(s[4]);if(a>=0&&b>=0)return std::string(1,char(a*16+b));}for(std::size_t p=0;(p=s.find("\xe2\x96\x81",p))!=s.npos;++p)s.replace(p,3," ");}return s;}
};
struct Manifest {
    std::uint64_t magic=0x32564b454f534341ULL,version=1,identity{},tokens{},layers{},kv_width{},vocab{},logits_hash{};
};
void write_manifest(std::ostream& f,const Manifest& m){for(auto x:{m.magic,m.version,m.identity,m.tokens,m.layers,m.kv_width,m.vocab,m.logits_hash})write(f,&x,sizeof(x));}
Manifest read_manifest(std::istream& f){Manifest m;for(auto* p:{&m.magic,&m.version,&m.identity,&m.tokens,&m.layers,&m.kv_width,&m.vocab,&m.logits_hash})read(f,p,sizeof(*p));return m;}
}
struct NativeSession::Impl {
    Gguf g;Geometry geo;NativeConfig cfg;Vocabulary vocab;std::vector<Layer> layers;const Tensor *embedding{},*norm{},*output{};NativeStats stats;std::vector<float> last;WorkDir dir;KV kv;
    Impl(const fs::path& model,const fs::path& work,NativeConfig c,const fs::path& restore):g(model),geo(geometry(g)),cfg(c),vocab(g,geo.info.vocab),dir(work),kv(work,geo.info.layers,2*geo.info.kv_heads*geo.info.head_dim,c,stats){
        auto& i=geo.info;if(!cfg.max_context)cfg.max_context=i.trained_context;require(cfg.max_context>0&&cfg.max_context<=std::size_t(INT32_MAX)&&(cfg.max_context<=i.trained_context||cfg.allow_rope_extrapolation),"max context exceeds trained limit (explicit extrapolation required)");
        auto d=i.embedding,k=i.kv_heads*i.head_dim,f=geo.ff;std::set<std::string> known;
        auto get=[&](std::string n,std::size_t a,std::size_t b,int r=2){known.insert(n);return &g.tensor(n,a,b,r);};
        embedding=get("token_embd.weight",d,i.vocab);norm=get("output_norm.weight",d,1,1);output=g.tensors.contains("output.weight")?get("output.weight",d,i.vocab):embedding;
        for(std::size_t l=0;l<i.layers;++l){auto p="blk."+std::to_string(l)+".";layers.push_back({get(p+"attn_norm.weight",d,1,1),get(p+"attn_q.weight",d,d),get(p+"attn_k.weight",d,k),get(p+"attn_v.weight",d,k),get(p+"attn_output.weight",d,d),get(p+"ffn_norm.weight",d,1,1),get(p+"ffn_gate.weight",d,f),get(p+"ffn_up.weight",d,f),get(p+"ffn_down.weight",f,d)});}
        for(const auto& [name,t]:g.tensors)if(!known.contains(name))throw std::runtime_error("unsupported tensor: "+name);
        if(!restore.empty())load(restore);
        dir.constructing=false;
    }
    void append(Token token){auto& i=geo.info;require(token>=0&&std::size_t(token)<i.vocab,"token out of range");require(stats.tokens<cfg.max_context,"context limit reached");auto pos=std::size_t(stats.tokens);auto x=g.row(*embedding,token);
        for(std::size_t l=0;l<layers.size();++l){auto& w=layers[l];auto h=rms(g,*w.an,x,geo.eps);auto q=g.matvec(*w.q,h),k=g.matvec(*w.k,h),v=g.matvec(*w.v,h);rope(q,i.heads,i.head_dim,pos,geo.base);rope(k,i.kv_heads,i.head_dim,pos,geo.base);kv.append(l,pos,k,v);auto a=attend(kv,l,pos,geo,q);residual(x,g.matvec(*w.o,a));h=rms(g,*w.fn,x,geo.eps);auto gate=g.matvec(*w.gate,h),up=g.matvec(*w.up,h);for(std::size_t j=0;j<gate.size();++j){auto z=gate[j];gate[j]=float((double(z)/(1+std::exp(-double(z))))*up[j]);}finite(gate);residual(x,g.matvec(*w.down,gate));}
        auto y=g.matvec(*output,rms(g,*norm,x,geo.eps));auto bytes=mul(kv.layer_bytes(pos+1),layers.size());last=std::move(y);++stats.tokens;stats.kv_bytes=bytes;
    }
    void save(const fs::path& dest){require(!fs::exists(dest),"checkpoint already exists");auto stage=dest;stage+=".partial";WorkDir staging(stage);std::vector<std::uint64_t> hashes;for(std::size_t l=0;l<layers.size();++l)hashes.push_back(kv.snapshot(l,stats.tokens,stage/layer_name(l)));
        {std::ofstream f(stage/"logits.bin",std::ios::binary);require(bool(f),"cannot save logits");write(f,last.data(),last.size()*sizeof(float));flush(f);}
        auto lh=copy_hash(stage/"logits.bin",last.size()*sizeof(float));{std::ofstream f(stage/"manifest.bin",std::ios::binary);require(bool(f),"cannot save manifest");Manifest m;m.identity=g.identity;m.tokens=stats.tokens;m.layers=layers.size();m.kv_width=2*geo.info.kv_heads*geo.info.head_dim;m.vocab=geo.info.vocab;m.logits_hash=lh;write_manifest(f,m);for(auto h:hashes)write(f,&h,sizeof(h));flush(f);}require(!fs::exists(dest),"checkpoint destination appeared");fs::rename(stage,dest);staging.constructing=false;
    }
    void load(const fs::path& source){std::ifstream f(source/"manifest.bin",std::ios::binary);require(bool(f),"missing checkpoint manifest");auto m=read_manifest(f);Manifest ref;require(m.magic==ref.magic&&m.version==ref.version&&m.identity==g.identity&&m.tokens<=cfg.max_context&&m.layers==layers.size()&&m.kv_width==2*geo.info.kv_heads*geo.info.head_dim&&m.vocab==geo.info.vocab,"checkpoint/model/config mismatch");require(fs::file_size(source/"manifest.bin")==64+8*m.layers,"invalid checkpoint manifest size");auto n=m.tokens?m.vocab:0;require(fs::file_size(source/"logits.bin")==n*sizeof(float),"checkpoint logits size mismatch");require(copy_hash(source/"logits.bin",n*sizeof(float))==m.logits_hash,"checkpoint logits checksum mismatch");last.resize(n);std::ifstream lf(source/"logits.bin",std::ios::binary);read(lf,last.data(),last.size()*sizeof(float));finite(last);
        for(std::size_t l=0;l<layers.size();++l){std::uint64_t h;read(f,&h,sizeof(h));kv.restore(l,m.tokens,source/layer_name(l),h);}stats.tokens=m.tokens;stats.kv_bytes=mul(kv.layer_bytes(m.tokens),layers.size());
    }
};
NativeSession::NativeSession(const fs::path& g,const fs::path& work,NativeConfig cfg,const fs::path& restore):p_(std::make_unique<Impl>(g,work,cfg,restore)){}
NativeSession::~NativeSession()=default;
NativeSession::NativeSession(NativeSession&&) noexcept=default;
NativeSession& NativeSession::operator=(NativeSession&&) noexcept=default;
NativeInfo NativeSession::info()const{return p_->geo.info;}
NativeStats NativeSession::stats()const{return p_->stats;}
std::span<const float> NativeSession::logits()const{return p_->last;}
bool NativeSession::is_eos(Token token)const{return token==p_->vocab.eos;}
std::vector<Token> NativeSession::tokenize_spm(std::string_view s,bool bos)const{return p_->vocab.tokenize(s,bos);}
std::string NativeSession::piece(Token t)const{return p_->vocab.piece(t);}
void NativeSession::append(Token t){p_->append(t);}
void NativeSession::append(std::span<const Token> t){require(t.size()<=p_->cfg.max_context-p_->stats.tokens,"context limit reached");for(auto x:t)require(x>=0&&std::size_t(x)<p_->geo.info.vocab,"token out of range");for(auto x:t)append(x);}
std::vector<Token> NativeSession::greedy(std::size_t n){require(!p_->last.empty(),"no prompt or restored logits");std::vector<Token> out;for(std::size_t j=0;j<n&&p_->stats.tokens<p_->cfg.max_context;++j){auto t=Token(std::max_element(p_->last.begin(),p_->last.end())-p_->last.begin());append(t);out.push_back(t);if(is_eos(t))break;}return out;}
void NativeSession::checkpoint(const fs::path& p){p_->save(p);}
}
