#include "acsoe/attention.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
using namespace acsoe;
void check(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
std::vector<double> dense(KvShape s,const std::vector<float>& k,const std::vector<float>& v,const std::vector<float>& q,std::size_t n){
    std::vector<double> logits(n),out(s.value_dim,0.0);
    for(std::size_t r=0;r<n;++r){for(std::size_t d=0;d<s.key_dim;++d)logits[r]+=double(k[r*s.key_dim+d])*q[d];logits[r]/=std::sqrt(double(s.key_dim));}
    const auto mx=*std::max_element(logits.begin(),logits.end());double sum=0;for(auto& x:logits){x=std::exp(x-mx);sum+=x;}
    for(std::size_t r=0;r<n;++r)for(std::size_t d=0;d<s.value_dim;++d)out[d]+=logits[r]/sum*v[r*s.value_dim+d];
    return out;
}
void write_floats(const std::filesystem::path& p,const std::vector<float>& v){std::ofstream f(p,std::ios::binary);if(!f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float)))throw std::runtime_error("fixture write failed");}
int main(){
    namespace fs=std::filesystem;auto dir=fs::temp_directory_path()/("acsoe-kv-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if(!fs::create_directory(dir))return 1;
    try{
        KvShape s{8193,16,8};std::vector<float> k(s.rows*s.key_dim),v(s.rows*s.value_dim),q(s.key_dim);
        std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-5,5);
        for(auto& x:k)x=dist(rng);for(auto& x:v)x=dist(rng);for(auto& x:q)x=dist(rng);
        write_floats(dir/"k",k);write_floats(dir/"v",v);double maxerr=0;
        for(auto visible:{std::size_t(1),std::size_t(127),s.rows}){
            auto ref=dense(s,k,v,q,visible);
            for(auto page:{std::size_t(1),std::size_t(7),std::size_t(64),std::size_t(1024),s.rows}){
                FileKvReader reader(s,dir/"k",dir/"v");auto actual=paged_attention(reader,q,visible,page);
                for(std::size_t i=0;i<ref.size();++i){auto e=std::abs(ref[i]-actual[i]);maxerr=std::max(maxerr,e);check(e<1e-10,"paged vs dense mismatch");}
            }
        }
        std::cout<<"PASS 15 dense vs paged comparisons, max_abs_error="<<maxerr<<"\n";
        // Stable softmax when raw exp(score) would overflow.
        {
            KvShape extreme{3,1,1};write_floats(dir/"k",{1000,1001,-1000});write_floats(dir/"v",{10,20,999});
            FileKvReader ex(extreme,dir/"k",dir/"v");auto out=paged_attention(ex,std::vector<float>{1},3,1);
            check(std::abs(out[0]-(10+20*std::exp(1.0))/(1+std::exp(1.0)))<1e-12,"unstable softmax");
            auto prefix=paged_attention(ex,std::vector<float>{1},1,1);check(prefix[0]==10,"causal prefix leaked future");
            bool invalid=false;try{auto o=paged_attention(ex,std::vector<float>{std::numeric_limits<float>::infinity()},3,1);(void)o;}catch(const std::exception&){invalid=true;}check(invalid,"nonfinite input accepted");
            // Delete a row from V; reader must reject the shape mismatch.
            write_floats(dir/"v",{1,2});invalid=false;try{FileKvReader broken(extreme,dir/"k",dir/"v");}catch(const std::exception&){invalid=true;}check(invalid,"damaged file accepted");
        }
        fs::remove_all(dir);std::cout<<"PASS extreme logits, causal prefix, invalid input, damaged file\n";return 0;
    }catch(const std::exception& e){std::error_code ec;fs::remove_all(dir,ec);std::cerr<<e.what()<<'\n';return 1;}
}
