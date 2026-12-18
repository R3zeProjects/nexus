#include "native_detail.hpp"
#include <set>
namespace acsoe::detail {
Format format(std::uint32_t t){switch(t){case 0:return {1,4};case 1:case 30:return {1,2};case 2:return {32,18};case 8:return {32,34};case 12:return {256,144};case 14:return {256,210};default:throw std::runtime_error("unsupported GGML tensor type "+std::to_string(t));}}
void unpack(std::uint32_t type,const unsigned char* b,std::span<float> out){
    auto f=format(type);require(out.size()%f.values==0,"invalid quantized row");
    for(std::size_t base=0;base<out.size();base+=f.values,b+=f.bytes){auto y=out.subspan(base,f.values);
        switch(type){
        case 0:y[0]=std::bit_cast<float>(u32(b));break;
        case 1:y[0]=half(u16(b));break;
        case 30:y[0]=std::bit_cast<float>(std::uint32_t(u16(b))<<16);break;
        case 2:{auto d=half(u16(b));for(int i=0;i<16;++i){y[i]=d*(int(b[2+i]&15)-8);y[i+16]=d*(int(b[2+i]>>4)-8);}break;}
        case 8:{auto d=half(u16(b));for(int i=0;i<32;++i)y[i]=d*signed8(b[2+i]);break;}
        case 12:{auto d=half(u16(b)),m=half(u16(b+2));const auto* s=b+4;const auto* q=b+16;
            for(int g=0;g<8;++g){int sc,mi;if(g<4){sc=s[g]&63;mi=s[g+4]&63;}else{sc=(s[g+4]&15)|((s[g-4]>>6)<<4);mi=(s[g+4]>>4)|((s[g]>>6)<<4);}
                for(int j=0;j<32;++j){int code=q[(g/2)*32+j];code=g%2?code>>4:code&15;y[g*32+j]=d*sc*code-m*mi;}}break;}
        case 14:{auto d=half(u16(b+208));for(int block=0;block<2;++block){const auto* l=b+block*64;const auto* h=b+128+block*32;const auto* s=b+192+block*8;
                for(int j=0;j<32;++j)for(int g=0;g<4;++g){int low=l[j+(g%2)*32];low=g>=2?low>>4:low&15;int high=(h[j]>>(2*g))&3;y[block*128+g*32+j]=d*signed8(s[g*2+j/16])*((low|(high<<4))-32);}}break;}
        default:throw std::logic_error("unreachable type");
        }
    }
    finite(out);
}
namespace {
struct Reader{
    std::ifstream& f;std::uint64_t size;
    template<class T>T get(){T x{};read(f,&x,sizeof(x));return x;}
    std::uint64_t pos(){auto p=f.tellg();require(p>=0,"invalid GGUF offset");return static_cast<std::uint64_t>(p);}
    std::string text(){auto n=get<std::uint64_t>();require(n<=16*1024*1024&&n<=size-pos(),"GGUF string too large/truncated");std::string s(static_cast<std::size_t>(n),'\0');read(f,s.data(),s.size());return s;}
    Meta scalar(std::uint32_t t){switch(t){case 0:return std::uint64_t(get<std::uint8_t>());case 1:return double(get<std::int8_t>());case 2:return std::uint64_t(get<std::uint16_t>());case 3:return double(get<std::int16_t>());case 4:return std::uint64_t(get<std::uint32_t>());case 5:return double(get<std::int32_t>());case 6:return double(get<float>());case 7:{auto v=get<std::uint8_t>();require(v<=1,"invalid bool");return bool(v);}case 8:return text();case 10:return get<std::uint64_t>();case 11:return double(get<std::int64_t>());case 12:return get<double>();default:throw std::runtime_error("unsupported GGUF metadata type");}}
    Meta value(std::uint32_t t,bool keep){if(t!=9)return scalar(t);auto sub=get<std::uint32_t>();auto n=get<std::uint64_t>();require(sub!=9&&sub<=12&&n<=10000000&&n<=size-pos(),"invalid GGUF array");
        if(sub==8){std::vector<std::string> a;if(keep)a.reserve(n);for(std::uint64_t i=0;i<n;++i){auto s=text();if(keep)a.push_back(std::move(s));}return a;}
        std::vector<double> a;if(keep)a.reserve(n);for(std::uint64_t i=0;i<n;++i){auto m=scalar(sub);if(keep){if(auto* u=std::get_if<std::uint64_t>(&m))a.push_back(double(*u));else if(auto* d=std::get_if<double>(&m))a.push_back(*d);else a.push_back(std::get<bool>(m)?1:0);}}return a;
    }
};
}
Gguf::Gguf(const fs::path& p):file(p,std::ios::binary){
    static_assert(std::endian::native==std::endian::little&&sizeof(float)==4&&std::numeric_limits<float>::is_iec559);
    require(bool(file),"cannot open GGUF");Reader r{file,fs::file_size(p)};require(r.get<std::uint32_t>()==0x46554747&&r.get<std::uint32_t>()==3,"requires little-endian GGUF v3");
    auto nt=r.get<std::uint64_t>(),nm=r.get<std::uint64_t>();require(nt>0&&nt<=100000&&nm<=100000,"invalid GGUF counts");
    for(std::uint64_t i=0;i<nm;++i){auto k=r.text();auto t=r.get<std::uint32_t>();bool keep=k=="tokenizer.ggml.tokens"||k=="tokenizer.ggml.scores"||k=="tokenizer.ggml.token_type";auto m=r.value(t,keep);require(meta.emplace(std::move(k),std::move(m)).second,"duplicate metadata");}
    auto alignment=integer("general.alignment",32);require(alignment&&alignment<=4096&&(alignment&(alignment-1))==0,"invalid alignment");
    for(std::uint64_t i=0;i<nt;++i){auto name=r.text();auto rank=r.get<std::uint32_t>();require(rank==1||rank==2,"unsupported tensor rank");Tensor t{};t.rank=int(rank);t.in=r.get<std::uint64_t>();t.out=rank==2?r.get<std::uint64_t>():1;t.type=r.get<std::uint32_t>();t.offset=r.get<std::uint64_t>();auto f=format(t.type);require(t.in&&t.out&&t.in<=1000000&&t.out<=1000000&&t.in%f.values==0&&t.offset%alignment==0,"invalid tensor shape/alignment");t.row_bytes=mul(t.in/f.values,f.bytes);require(tensors.emplace(std::move(name),t).second,"duplicate tensor");}
    auto data=add(r.pos(),alignment-1)&~(alignment-1);std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
    for(auto& [name,t]:tensors){t.offset=add(t.offset,data);auto end=add(t.offset,mul(t.row_bytes,t.out));require(end<=r.size,"truncated tensor");ranges.emplace_back(t.offset,end);}
    std::sort(ranges.begin(),ranges.end());for(std::size_t i=1;i<ranges.size();++i)require(ranges[i-1].second<=ranges[i].first,"overlapping tensors");
    identity=copy_hash(p,r.size);
}
std::uint64_t Gguf::integer(const std::string& k,std::uint64_t fallback)const{auto i=meta.find(k);if(i==meta.end()){if(fallback==UINT64_MAX)throw std::runtime_error("missing GGUF key: "+k);return fallback;}if(auto* p=std::get_if<std::uint64_t>(&i->second))return *p;throw std::runtime_error("invalid integer metadata: "+k);}
double Gguf::real(const std::string& k,double fallback)const{auto i=meta.find(k);if(i==meta.end()){if(std::isnan(fallback))throw std::runtime_error("missing GGUF key: "+k);return fallback;}if(auto* p=std::get_if<double>(&i->second))return *p;if(auto* p=std::get_if<std::uint64_t>(&i->second))return double(*p);throw std::runtime_error("invalid real metadata: "+k);}
std::string Gguf::string(const std::string& k,const std::string& fallback)const{auto i=meta.find(k);if(i==meta.end())return fallback;if(auto* p=std::get_if<std::string>(&i->second))return *p;throw std::runtime_error("invalid string metadata: "+k);}
const Tensor& Gguf::tensor(const std::string& k,std::size_t in,std::size_t out,int rank)const{auto i=tensors.find(k);if(i==tensors.end()||i->second.in!=in||i->second.out!=out||i->second.rank!=rank)throw std::runtime_error("missing/wrong shape: "+k);return i->second;}
std::vector<float> Gguf::row(const Tensor& t,std::size_t i){require(i<t.out,"tensor row out of range");std::vector<unsigned char> bytes(t.row_bytes);std::vector<float> out(t.in);seek(file,add(t.offset,mul(i,t.row_bytes)));read(file,bytes.data(),bytes.size());unpack(t.type,bytes.data(),out);return out;}
std::vector<float> Gguf::matvec(const Tensor& t,std::span<const float> x){require(x.size()==t.in,"matvec shape mismatch");std::vector<float> out(t.out),rowbuf(t.in);auto batch=std::min<std::size_t>(64,std::max<std::size_t>(1,(1024*1024)/t.row_bytes));std::vector<unsigned char> raw(mul(batch,t.row_bytes));seek(file,t.offset);
    for(std::size_t first=0;first<t.out;first+=batch){auto n=std::min(batch,t.out-first);read(file,raw.data(),mul(n,t.row_bytes));for(std::size_t j=0;j<n;++j){unpack(t.type,raw.data()+j*t.row_bytes,rowbuf);double sum=0;for(std::size_t i=0;i<x.size();++i)sum+=double(rowbuf[i])*x[i];out[first+j]=float(sum);}}
    finite(out);return out;
}
}
