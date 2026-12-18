#pragma once
#include "acsoe/native.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
namespace acsoe::detail {
namespace fs=std::filesystem;
inline void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
inline std::size_t mul(std::size_t a,std::size_t b){require(!b||a<=SIZE_MAX/b,"size overflow");return a*b;}
inline std::uint64_t add(std::uint64_t a,std::uint64_t b){require(a<=UINT64_MAX-b,"offset overflow");return a+b;}
inline void seek(std::istream& f,std::uint64_t n){require(n<=std::uint64_t(INT64_MAX),"file offset overflow");f.clear();f.seekg(static_cast<std::streamoff>(n));require(bool(f),"seek failed");}
inline void read(std::istream& f,void* p,std::size_t n){require(n<=std::size_t(INT64_MAX),"read size overflow");if(n)require(bool(f.read(static_cast<char*>(p),static_cast<std::streamsize>(n))),"short read");}
inline void write(std::ostream& f,const void* p,std::size_t n){require(n<=std::size_t(INT64_MAX),"write size overflow");if(n)require(bool(f.write(static_cast<const char*>(p),static_cast<std::streamsize>(n))),"write failed");}
inline void flush(std::ostream& f){f.flush();require(bool(f),"flush failed");}
inline std::uint16_t u16(const unsigned char* p){return std::uint16_t(p[0])|(std::uint16_t(p[1])<<8);}
inline std::uint32_t u32(const unsigned char* p){return std::uint32_t(p[0])|(std::uint32_t(p[1])<<8)|(std::uint32_t(p[2])<<16)|(std::uint32_t(p[3])<<24);}
inline float half(std::uint16_t h){const int e=(h>>10)&31,m=h&1023;float f=e==0?std::ldexp(float(m),-24):e==31?(m?NAN:INFINITY):std::ldexp(float(1024+m),e-25);return h&0x8000?-f:f;}
inline int signed8(unsigned char x){return x<128?int(x):int(x)-256;}
inline void finite(std::span<const float> v){for(float x:v)require(std::isfinite(x),"nonfinite tensor/activation");}
inline std::uint64_t hash_bytes(std::uint64_t h,const char* p,std::size_t n){for(std::size_t i=0;i<n;++i){h^=static_cast<unsigned char>(p[i]);h*=1099511628211ULL;}return h;}
constexpr std::uint64_t hash_init=14695981039346656037ULL;
inline std::uint64_t copy_hash(const fs::path& source,std::uint64_t bytes,const fs::path& dest={}){
    std::ifstream in(source,std::ios::binary);require(bool(in),"cannot read hash source");std::ofstream out;
    if(!dest.empty()){out.open(dest,std::ios::binary|std::ios::trunc);require(bool(out),"cannot create copy");}
    std::array<char,65536> buf{};auto h=hash_init;
    while(bytes){auto n=std::size_t(std::min<std::uint64_t>(bytes,buf.size()));read(in,buf.data(),n);h=hash_bytes(h,buf.data(),n);if(!dest.empty())write(out,buf.data(),n);bytes-=n;}
    if(!dest.empty())flush(out);
    return h;
}
struct Tensor {std::size_t in{},out{};std::uint32_t type{};std::uint64_t offset{};std::size_t row_bytes{};int rank{};};
using Meta=std::variant<std::uint64_t,double,std::string,std::vector<std::string>,std::vector<double>,bool>;
struct Gguf {
    explicit Gguf(const fs::path& p);
    std::ifstream file;
    std::map<std::string,Tensor> tensors;
    std::map<std::string,Meta> meta;
    std::uint64_t identity{};
    std::uint64_t integer(const std::string& k,std::uint64_t fallback=UINT64_MAX) const;
    double real(const std::string& k,double fallback=NAN) const;
    std::string string(const std::string& k,const std::string& fallback={}) const;
    const Tensor& tensor(const std::string& k,std::size_t in,std::size_t out,int rank=2) const;
    std::vector<float> row(const Tensor& t,std::size_t i);
    std::vector<float> matvec(const Tensor& t,std::span<const float> x);
};
struct Format {std::size_t values,bytes;};
Format format(std::uint32_t type);
void unpack(std::uint32_t type,const unsigned char* bytes,std::span<float> out);
}
