// Diagnostic for the exact published metadata prefix. It can never read a tensor.
#include "titan/catalog.hpp"
#include "titan/qwen2.hpp"
#include "titan/qwen4.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>

namespace cc=titan::catalog::v1;
namespace q=titan::qwen4::v1;
struct Header final: cc::SourceV1 {
    static constexpr std::size_t count=11'007'328;
    std::vector<std::byte> bytes=std::vector<std::byte>(count);
    cc::Count read_end=0;
    [[nodiscard]] cc::Count extent() const noexcept override { return 40'877'348'704ULL; }
    [[nodiscard]] cc::Error verify() const noexcept override { return cc::Error::ok; }
    [[nodiscard]] cc::Error read(cc::Count start,std::span<std::byte> dest) noexcept override {
        if (start>bytes.size() || dest.size()>bytes.size()-start) return cc::Error::short_read;
        std::copy_n(bytes.data()+start,dest.size(),dest.data());
        read_end=std::max(read_end,start+dest.size());
        return cc::Error::ok;
    }
};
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
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Header source;
    std::ifstream input(argv[1],std::ios::binary);
    input.read(reinterpret_cast<char*>(source.bytes.data()),static_cast<std::streamsize>(Header::count));
    if (input.gcount()!=static_cast<std::streamsize>(Header::count) || input.peek()!=EOF) return 2;
    auto model=cc::scan(source);
    if (!model || source.read_end!=11'007'308 || (*model)->header().data_offset!=Header::count) return 3;
    auto rejected=titan::qwen2::v1::load(**model);
    if (rejected || rejected.error()!=titan::qwen2::v1::Error::unsupported_profile) return 3;
    const auto voc=q::load(**model);
    if (!voc) {
        std::cerr << q::reason(voc.error()) << '\n';
        return 4;
    }
    const auto control=(*voc)->controls();
    if ((*voc)->size()!=248'320 || control.padding!=248044 || control.turn_start!=248045 ||
        control.text_eos!=248046 || control.think_start!=248068 || control.think_end!=248069) return 4;
    model->reset();
    std::cout << "{\"vocab_size\":" << (*voc)->size() << ",\"read_end\":" << source.read_end
              << ",\"text_eos\":" << control.text_eos << ",\"padding\":" << control.padding
              << ",\"old_qwen2_refuses\":true,\"generation\":false}\n";
    for (std::string line;std::getline(std::cin,line);) {
        if (line.size()<2 || line.size()>2*q::max_input+2 || line[1]!=' ' || line.size()%2!=0
            || (line[0]!='L' && line[0]!='A')) return 5;
        std::string data;
        for (std::size_t i=2;i<line.size();i+=2) {
            const auto high=nibble(line[i]),low=nibble(line[i+1]);
            if (high<0 || low<0) return 5;
            data.push_back(static_cast<char>(static_cast<unsigned char>(high*16+low)));
        }
        const auto tick=std::chrono::steady_clock::now();
        const auto ids=(*voc)->encode(data,line[0]=='A' ? q::Special::all : q::Special::literal);
        if (!ids) return 6;
        const auto shown=(*voc)->render(*ids,true),hidden=(*voc)->render(*ids,false);
        if (!shown || !hidden) return 6;
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-tick).count();
        std::cout << "{\"ids\":[";
        for (std::size_t i=0;i<ids->size();++i) std::cout << (i?",":"") << (*ids)[i];
        std::cout << "],\"shown\":\"";hex(*shown);
        std::cout << "\",\"hidden\":\"";hex(*hidden);
        std::cout << "\",\"elapsed_ns\":" << ns << "}\n";
    }
}
