#pragma once
#include "acsoe/model.hpp"
#include <stdexcept>
struct MockModel final : acsoe::Model {
    std::size_t limit=1024, calls=0;
    bool request_old=false, truncate=false;
    std::vector<acsoe::Token> tokenize(std::string_view s) override {
        std::vector<acsoe::Token> t; for(unsigned char c:s)t.push_back(c); return t;
    }
    acsoe::Generation generate(std::span<const acsoe::Token> t,std::size_t n) override {
        if(t.size()+n>limit)throw std::runtime_error("mock budget violated"); ++calls;
        std::string p; for(auto c:t)p.push_back(static_cast<char>(c));
        const bool alpha=p.find("ALPHA=17")!=p.npos;
        const bool beta=p.find("BETA=23")!=p.npos;
        std::string out;
        if(p.starts_with("ACSOE REVIEW")) {
            if(alpha)out+="ALPHA=17 [1:1]\n";
            if(beta)out+="BETA=23\n";
            if(out.empty())out="No relevant facts.\n";
            if(request_old)out+="NEED: 1:1,999:999\n";
        } else out=alpha&&beta?"ALPHA=17; BETA=23; total=40":"insufficient";
        if(out.size()>n)throw std::runtime_error("mock output too large");
        return {out,truncate};
    }
};
