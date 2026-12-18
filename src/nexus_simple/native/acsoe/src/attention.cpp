#include "acsoe/attention.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace acsoe {
namespace {
std::size_t product(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("KV size overflow");
    return a*b;
}
void read_rows(std::ifstream& in,std::size_t first,std::size_t dim,std::span<float> out) {
    const auto offset=product(product(first,dim),sizeof(float)), bytes=product(out.size(),sizeof(float));
    if(offset>static_cast<std::uintmax_t>(std::numeric_limits<std::streamoff>::max()) || bytes>static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) throw std::overflow_error("KV file offset overflow");
    in.clear();in.seekg(static_cast<std::streamoff>(offset));
    if(!in || !in.read(reinterpret_cast<char*>(out.data()),static_cast<std::streamsize>(bytes))) throw std::runtime_error("KV page read failed");
}
}
FileKvReader::FileKvReader(KvShape s,const std::filesystem::path& keys,const std::filesystem::path& values):shape_(s),keys_(keys,std::ios::binary),values_(values,std::ios::binary) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    if(!s.rows || !s.key_dim || !s.value_dim) throw std::invalid_argument("invalid KV shape");
    if(!keys_ || !values_) throw std::runtime_error("cannot open KV files");
    if(std::filesystem::file_size(keys)!=product(product(s.rows,s.key_dim),sizeof(float)) || std::filesystem::file_size(values)!=product(product(s.rows,s.value_dim),sizeof(float))) throw std::runtime_error("KV file size does not match shape");
}
void FileKvReader::read(std::size_t first,std::size_t count,std::span<float> keys,std::span<float> values) {
    if(first>shape_.rows || count>shape_.rows-first || keys.size()!=product(count,shape_.key_dim) || values.size()!=product(count,shape_.value_dim)) throw std::invalid_argument("invalid KV page");
    if(!count)return;
    read_rows(keys_,first,shape_.key_dim,keys);read_rows(values_,first,shape_.value_dim,values);
}
std::vector<double> paged_attention(KvReader& reader,std::span<const float> q,std::size_t visible,std::size_t page) {
    const auto s=reader.shape();
    if(!visible || visible>s.rows || !page || !s.key_dim || !s.value_dim || q.size()!=s.key_dim) throw std::invalid_argument("invalid attention input");
    for(auto x:q)if(!std::isfinite(x))throw std::invalid_argument("nonfinite query");
    page=std::min(page,visible);
    std::vector<float> keys(product(page,s.key_dim)), values(product(page,s.value_dim));
    std::vector<double> acc(s.value_dim,0.0);
    const double scale=1.0/std::sqrt(static_cast<double>(s.key_dim));
    double max_logit=-std::numeric_limits<double>::infinity(), denom=0.0;
    for(std::size_t first=0;first<visible;) {
        const auto n=std::min(page,visible-first);
        reader.read(first,n,std::span(keys).first(n*s.key_dim),std::span(values).first(n*s.value_dim));
        for(std::size_t r=0;r<n;++r) {
            double dot=0;
            for(std::size_t d=0;d<s.key_dim;++d) {
                const auto k=keys[r*s.key_dim+d];if(!std::isfinite(k))throw std::runtime_error("nonfinite key");
                dot+=static_cast<double>(q[d])*static_cast<double>(k);
            }
            const double score=dot*scale;
            if(!std::isfinite(score))throw std::runtime_error("nonfinite attention score");
            const double next_max=std::max(max_logit,score);
            const double a=std::exp(max_logit-next_max), b=std::exp(score-next_max);
            denom=denom*a+b;
            for(std::size_t d=0;d<s.value_dim;++d) {
                const auto v=values[r*s.value_dim+d];if(!std::isfinite(v))throw std::runtime_error("nonfinite value");
                acc[d]=acc[d]*a+b*static_cast<double>(v);
            }
            max_logit=next_max;
        }
        first+=n;
    }
    for(auto& x:acc)x/=denom;
    return acc;
}
}
