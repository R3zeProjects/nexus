#include "../src/native_detail.hpp"
#include <iostream>
using namespace acsoe::detail;
void check(float a,float b){if(a!=b)throw std::runtime_error("dequant value mismatch");}
int main(){try{
    std::vector<float> y(32);std::vector<unsigned char> q4(18,0);q4[1]=0x38; // 0.5
    for(int j=0;j<16;++j)q4[2+j]=static_cast<unsigned char>(j|((15-j)<<4));unpack(2,q4.data(),y);for(int j=0;j<16;++j){check(y[j],.5f*(j-8));check(y[16+j],.5f*(7-j));}
    std::vector<unsigned char> q8(34);q8[1]=0x3c;for(int j=0;j<32;++j)q8[j+2]=static_cast<unsigned char>(j-16);unpack(8,q8.data(),y);for(int j=0;j<32;++j)check(y[j],float(j-16));
    std::vector<unsigned char> qk(144,0);qk[1]=0x3c;qk[3]=0x38; // scales 1 and 0.5
    int sc[8]={1,17,33,63,4,20,36,52},mi[8]={63,32,16,1,7,23,39,55};
    for(int g=0;g<4;++g){qk[4+g]=static_cast<unsigned char>(sc[g]|((sc[g+4]>>4)<<6));qk[8+g]=static_cast<unsigned char>(mi[g]|((mi[g+4]>>4)<<6));qk[12+g]=static_cast<unsigned char>((sc[g+4]&15)|((mi[g+4]&15)<<4));}
    for(int g=0;g<4;++g)for(int j=0;j<32;++j)qk[16+g*32+j]=static_cast<unsigned char>(((j+g)&15)|(((15-j+32+g)&15)<<4));y.resize(256);unpack(12,qk.data(),y);for(int g=0;g<8;++g)for(int j=0;j<32;++j)check(y[g*32+j],float(sc[g]*(g%2?((15-j+32+g/2)&15):((j+g/2)&15)))-.5f*mi[g]);
    std::vector<unsigned char> q6(210,0);q6[209]=0x38;
    for(int block=0;block<2;++block)for(int g=0;g<4;++g)for(int j=0;j<32;++j){int code=(block*11+g*13+j*3)&63;auto& lo=q6[block*64+(g%2)*32+j];lo|=static_cast<unsigned char>((code&15)<<(g>=2?4:0));q6[128+block*32+j]|=static_cast<unsigned char>((code>>4)<<(2*g));q6[192+block*8+g*2+j/16]=static_cast<unsigned char>(block*8+g*2+j/16-8);}
    unpack(14,q6.data(),y);for(int b=0;b<2;++b)for(int g=0;g<4;++g)for(int j=0;j<32;++j)check(y[b*128+g*32+j],.5f*(b*8+g*2+j/16-8)*(((b*11+g*13+j*3)&63)-32));
    std::vector<float> z(2);unsigned char f16[]={0,0x3c,0,0xc0};unpack(1,f16,z);check(z[0],1);check(z[1],-2);unsigned char bf[]={0x80,0x3f,0,0xc0};unpack(30,bf,z);check(z[0],1);check(z[1],-2);
    check(half(1),std::ldexp(1.0f,-24));check(half(0x7bff),65504.0f);
    std::cout<<"PASS F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K layouts\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
